import json
import unittest
from pathlib import Path

import numpy as np

from jaan_pomdp.model import Config, ForwardSearch, PreferencePOMDP
from jaan_pomdp.planning import ActionOnlyTail, SessionPolicy, RolloutSearch

DATA = json.loads(
    (Path(__file__).resolve().parents[1] / "data/preferences.json").read_text()
)


def dynamic_program_no_questions(model, belief, remaining):
    value = np.zeros(len(model.configurations))
    rewards = model.expected_rewards(belief)[:, : model.first_question]
    nxt = model.next_config[:, : model.first_question]
    for _ in range(remaining):
        value = (rewards + model.config.gamma * value[nxt]).max(axis=1)
    return value


class RolloutTests(unittest.TestCase):
    def test_analytic_tail_equals_independent_dynamic_program(self):
        for n in (2, 4):
            for gamma in (0, 0.95, 1):
                for cost in (0, 0.25, 5):
                    m = PreferencePOMDP(
                        DATA, Config(n_devices=n, gamma=gamma, switch_cost=cost)
                    )
                    for activity in (-0.5, 0.7):
                        b = m.observe_cues(m.prior(), 0, 2, activity)
                        tail = ActionOnlyTail(m, b)
                        for steps in (0, 1, 2, 8, 32):
                            np.testing.assert_allclose(
                                tail.values(steps)[0],
                                dynamic_program_no_questions(m, b, steps),
                                atol=1e-10,
                            )
                            np.testing.assert_allclose(
                                tail.table(32)[0][steps],
                                dynamic_program_no_questions(m, b, steps),
                                atol=1e-10,
                            )

    def test_tail_handles_nonuniform_device_weights(self):
        m = PreferencePOMDP(DATA, Config())
        m.weights = np.array([0.2, 1, 2, 4])
        b = m.prior()
        for steps in (1, 3, 8):
            np.testing.assert_allclose(
                ActionOnlyTail(m, b).values(steps)[0],
                dynamic_program_no_questions(m, b, steps),
                atol=1e-10,
            )

    def test_tail_action_attains_bellman_value(self):
        m = PreferencePOMDP(DATA, Config())
        b = m.observe_cues(m.prior(), 1, 0, 0.4)
        tail = ActionOnlyTail(m, b)
        for steps in (1, 4, 16):
            values, actions = tail.values(steps)
            achieved = (
                m.expected_rewards(b)[np.arange(16), actions]
                + m.config.gamma
                * tail.values(steps - 1)[0][m.next_config[np.arange(16), actions]]
            )
            np.testing.assert_allclose(values, achieved, atol=1e-10)

    def test_full_depth_equals_exact_belief_search(self):
        m = PreferencePOMDP(DATA, Config(n_devices=2))
        b = m.observe_cues(m.prior(), 1, 2, 0.2)
        for steps in (1, 2, 3, 4):
            np.testing.assert_allclose(
                RolloutSearch(m).values(b, steps, steps)[0],
                ForwardSearch(m).values(b, steps)[0],
                atol=1e-10,
            )

    def test_rollout_value_is_at_least_no_question_value(self):
        m = PreferencePOMDP(DATA, Config())
        b = m.observe_cues(m.prior(), 0, 1, -0.2)
        for depth in (1, 2, 3):
            for remaining in (2, 8, 16):
                self.assertTrue(
                    np.all(
                        RolloutSearch(m).values(b, depth, remaining)[0]
                        >= ActionOnlyTail(m, b).values(remaining)[0] - 1e-10
                    )
                )

    def test_no_question_control_cannot_ask(self):
        m = PreferencePOMDP(DATA, Config())
        policy = SessionPolicy(m, "no_questions_full_session")
        for config in range(16):
            self.assertNotIn(policy.choose(m.prior(), config, 0, 8), m.questions)

    def test_last_step_matches_immediate_optimum(self):
        m = PreferencePOMDP(DATA, Config())
        b = m.prior()
        values, actions = RolloutSearch(m).values(b, 3, 1)
        np.testing.assert_allclose(values, m.expected_rewards(b).max(axis=1))
        self.assertTrue(all(a not in m.questions for a in actions))


if __name__ == "__main__":
    unittest.main()
