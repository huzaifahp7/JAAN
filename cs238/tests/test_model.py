"""Numerical and experimental-design checks for the simulation study."""

import copy
import json
import unittest
from pathlib import Path

import numpy as np

from jaan_pomdp.simulation import make_chain, run_chain
from jaan_pomdp.model import Config, ForwardSearch, Policy, PreferencePOMDP, confusion


ROOT = Path(__file__).resolve().parents[1]
DATA = json.loads((ROOT / "data/preferences.json").read_text())


def brute_value(model, belief, configuration, horizon):
    """Independent scalar Bellman implementation for a small-state cross-check."""
    values = []
    for action in range(len(model.actions)):
        after = model.next_config[configuration, action]
        reward = 0.0
        for i, mass in enumerate(belief):
            cost = sum(
                w
                for w, a, b in zip(
                    model.weights, model.configurations[after], model.theta[i]
                )
                if a != b
            )
            cost += model.config.switch_cost * (after != configuration)
            if action in model.questions:
                cost += model.state_costs[i]
            reward -= mass * cost
        if horizon > 1:
            if action in model.questions:
                for answer in range(model.questions[action].shape[1]):
                    joint = belief * model.questions[action][:, answer]
                    prob = sum(joint)
                    if prob:
                        reward += (
                            model.config.gamma
                            * prob
                            * brute_value(model, joint / prob, after, horizon - 1)[0]
                        )
            else:
                reward += (
                    model.config.gamma
                    * brute_value(model, belief, after, horizon - 1)[0]
                )
        values.append(reward)
    return max(values), int(np.argmax(values))


class ModelTests(unittest.TestCase):
    def setUp(self):
        self.model = PreferencePOMDP(DATA, Config(n_devices=2))

    def test_data_has_complete_binary_grid(self):
        rows = DATA["preferences"]
        self.assertEqual(len(rows), 36)
        self.assertEqual(
            len({(r["user"], r["context"], r["device"]) for r in rows}), 36
        )
        self.assertTrue(all(r["preferred_on_0_1"] in (0, 1) for r in rows))
        self.assertEqual(len(DATA["users"]), 3)
        self.assertEqual(
            [
                DATA["profiles"][0][f"ask_cost_{c}"]
                for c in ("ordinary_work", "intensive_work", "leisure")
            ],
            [1, 5, 1],
        )

    def test_missing_cost_fallback_does_not_modify_measurements(self):
        data = copy.deepcopy(DATA)
        data["profiles"][0]["ask_cost_ordinary_work"] = None
        m = PreferencePOMDP(data, Config(missing_ask_cost=3.5))
        self.assertEqual(m.ask_costs[0, 0], 3.5)
        self.assertIsNone(data["profiles"][0]["ask_cost_ordinary_work"])
        self.assertIn("user_1/ordinary_work", m.assumed_costs)

    def test_updated_context_specific_costs_enter_reward(self):
        m = PreferencePOMDP(DATA, Config())
        self.assertEqual(m.ask_costs[0].tolist(), [1, 5, 1])
        self.assertEqual(m.ask_costs[2].tolist(), [2, 2, 1])
        action = m.actions.index("ask_context")
        theta = np.array([1, 1, 1, 0])
        d = int(theta @ m.bit_weights)
        self.assertEqual(m.actual_reward(theta, 0, 1, d, action), -5)

    def test_action_counts_and_configuration_transitions(self):
        self.assertEqual(len(self.model.actions), 9)
        self.assertEqual(len(PreferencePOMDP(DATA, Config()).actions), 15)
        m = self.model
        for d, bits in enumerate(m.configurations):
            for a, (j, value) in enumerate(m.command_targets[1:], 1):
                expected = bits.copy()
                expected[j] = value
                np.testing.assert_array_equal(
                    m.configurations[m.next_config[d, a]], expected
                )
                self.assertEqual(m.switches[d, a], bits[j] != value)

    def test_confusion_and_prior_are_normalized(self):
        for accuracy in (0.0, 0.5, 0.9, 1.0):
            np.testing.assert_allclose(confusion(3, accuracy).sum(axis=1), 1)
        np.testing.assert_allclose(
            self.model.user_context(self.model.prior()), np.full((3, 3), 1 / 9)
        )

    def test_user_answer_bayes_update(self):
        m = self.model
        updated = m.update(m.prior(), m.actions.index("ask_user"), 1)
        np.testing.assert_allclose(
            m.user_context(updated).sum(axis=1), [0.05, 0.9, 0.05]
        )
        mixture = sum(
            prob * post
            for prob, post in m.branches(m.prior(), m.actions.index("ask_user"))
        )
        np.testing.assert_allclose(mixture, m.prior())

    def test_impossible_evidence_fails_explicitly(self):
        m = PreferencePOMDP(DATA, Config(answer_accuracy=1))
        belief = m.prior(np.array([[1, 0, 0], [0, 0, 0], [0, 0, 0]]))
        with self.assertRaises(ValueError):
            m.update(belief, m.actions.index("ask_user"), 1)

    def test_markov_predict_and_temporal_ablation(self):
        m = self.model
        belief = m.prior(np.array([[1, 0, 0], [0, 0, 0], [0, 0, 0]]))
        np.testing.assert_allclose(
            m.user_context(m.next_session_prior(belief))[0], [0.8, 0.1, 0.1]
        )
        np.testing.assert_allclose(
            m.user_context(m.next_session_prior(belief, no_temporal=True))[0],
            [1 / 3] * 3,
        )

    def test_no_profiles_removes_user_preference_information(self):
        m = PreferencePOMDP(DATA, Config(), no_profiles=True)
        np.testing.assert_allclose(
            m.preference_probabilities[0], m.preference_probabilities[1]
        )
        np.testing.assert_allclose(
            m.preference_probabilities[1], m.preference_probabilities[2]
        )

    def test_synthetic_preference_variation_has_full_support(self):
        m = PreferencePOMDP(DATA, Config(preference_flip=0.1))
        self.assertEqual(len(m.user), 144)
        np.testing.assert_allclose(m.user_context(m.prior()), np.full((3, 3), 1 / 9))

    def test_expected_reward_equals_weighted_ground_truth_reward(self):
        m = self.model
        b = m.observe_cues(m.prior(), 0, 2, -0.2)
        for d in range(4):
            for a in range(9):
                actual = sum(
                    b[i] * m.actual_reward(m.theta[i], m.user[i], m.context[i], d, a)
                    for i in range(len(b))
                )
                self.assertAlmostEqual(m.expected_rewards(b)[d, a], actual)

    def test_forward_search_matches_exhaustive_tree(self):
        m = self.model
        b = m.observe_cues(m.prior(), 0, 2, 0.3)
        solver = ForwardSearch(m)
        for horizon in (1, 2, 3):
            values, actions = solver.values(b, horizon)
            for d in range(4):
                v, a = brute_value(m, b, d, horizon)
                self.assertAlmostEqual(values[d], v, places=10)
                self.assertEqual(actions[d], a)

    def test_horizon_one_equals_context_aware_greedy(self):
        m = self.model
        greedy = Policy(m, "context_aware_greedy")
        planner = ForwardSearch(m)
        for speaker in range(3):
            b = m.observe_cues(m.prior(), speaker, 1, 0.7)
            for d in range(4):
                self.assertEqual(planner.choose(b, d, 1), greedy.choose(b, d, 0, 8))

    def test_clarification_can_have_positive_future_value(self):
        data = copy.deepcopy(DATA)
        for row in data["preferences"]:
            row["preferred_on_0_1"] = int(row["user"] != "user_1")
        for profile in data["profiles"]:
            for context in ("ordinary_work", "intensive_work", "leisure"):
                profile[f"ask_cost_{context}"] = 0.05
        m = PreferencePOMDP(data, Config(answer_accuracy=1))
        b = m.prior(np.array([[0.5, 0, 0], [0.5, 0, 0], [0, 0, 0]]))
        planner = ForwardSearch(m)
        self.assertIn(planner.choose(b, 0, 3), m.questions)
        self.assertEqual(planner.choose(b, 0, 1), 0)

    def test_question_never_optimal_on_last_step_with_positive_cost(self):
        m = self.model
        for action in ForwardSearch(m).values(m.prior(), 1)[1]:
            self.assertNotIn(action, m.questions)

    def test_invalid_configuration_rejected(self):
        for args in (
            {"n_devices": 3},
            {"gamma": 1.1},
            {"activity_sd": 0},
            {"missing_ask_cost": -1},
        ):
            with self.assertRaises(ValueError):
                Config(**args)


class EvaluationTests(unittest.TestCase):
    def test_pairing_reproducibility_and_no_session_state_leak(self):
        m = PreferencePOMDP(DATA, Config(n_devices=2))
        scenario = make_chain(m, 42, 200, 0, 3)
        one, trace_one = run_chain(m, m, scenario, "planner", 0, "test", trace=True)
        run_chain(m, m, scenario, "always_ask", 0, "test")
        two, trace_two = run_chain(
            m, m, make_chain(m, 42, 200, 0, 3), "planner", 0, "test", trace=True
        )
        self.assertEqual(trace_one, trace_two)
        for a, b in zip(one, two):
            for key in a.keys() - {"mean_planning_ms", "max_planning_ms"}:
                self.assertEqual(a[key], b[key])

    def test_validation_and_test_scenarios_are_separate(self):
        m = PreferencePOMDP(DATA, Config())
        a, b = make_chain(m, 42, 100, 0, 3), make_chain(m, 42, 200, 0, 3)
        self.assertNotEqual([s["activity"] for s in a], [s["activity"] for s in b])

    def test_perfect_information_oracle_dominates_sample_returns(self):
        m = PreferencePOMDP(DATA, Config())
        for chain in range(8):
            scenario = make_chain(m, 42, 200, chain, 2)
            oracle, _ = run_chain(m, m, scenario, "oracle", chain, "test")
            for policy in ("planner", "context_aware_greedy", "always_ask"):
                episodes, _ = run_chain(m, m, scenario, policy, chain, "test")
                for a, b in zip(oracle, episodes):
                    self.assertGreaterEqual(
                        a["discounted_reward"] + 1e-10, b["discounted_reward"]
                    )


if __name__ == "__main__":
    unittest.main()
