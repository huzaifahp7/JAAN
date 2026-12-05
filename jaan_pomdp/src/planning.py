"""Bounded belief search with an exact remaining-session, no-question tail.

The tail assumes no future questions. Replanning permits later questions, so this
is a rollout approximation to full-horizon belief planning, not an exact POMDP
solution for the entire session. The no-question control uses the same tail.
"""

import numpy as np

from .model import ForwardSearch, Policy, normalize


class ActionOnlyTail:
    """Exact finite-horizon value when the belief is fixed and no questions occur.

    With additive binary mismatch and uniform switch cost, change each beneficial
    device at most once, in descending per-step mismatch reduction. A change is
    worthwhile only if its remaining discounted benefit exceeds switch cost.
    """

    def __init__(self, model, belief):
        self.model = model
        on = belief @ model.theta
        self.mismatch = (
            (1 - model.configurations) * on + model.configurations * (1 - on)
        ) @ model.weights
        gains = (1 - 2 * model.configurations) * (2 * on - 1) * model.weights
        self.order = np.argsort(-gains, axis=1, kind="stable")
        self.gains = np.take_along_axis(gains, self.order, axis=1)
        self.cache = {}

    def values(self, remaining):
        if remaining < 0:
            raise ValueError("Remaining steps must be nonnegative")
        if remaining in self.cache:
            return self.cache[remaining]
        m, gamma = self.model, self.model.config.gamma

        def geometric(steps):
            return steps if gamma == 1 else (1 - gamma**steps) / (1 - gamma)

        value = -self.mismatch * geometric(remaining)
        for rank in range(min(m.n, remaining)):
            gain = (
                self.gains[:, rank] * geometric(remaining - rank) - m.config.switch_cost
            )
            value += gamma**rank * np.maximum(gain, 0)
        actions = np.zeros(len(m.configurations), dtype=int)
        if remaining:
            worthwhile = (
                self.gains[:, 0] * geometric(remaining) > m.config.switch_cost + 1e-12
            )
            device = self.order[:, 0]
            target = 1 - m.configurations[np.arange(len(device)), device]
            actions[worthwhile] = (1 + 2 * device + target)[worthwhile]
        self.cache[remaining] = value, actions
        return value, actions

    def table(self, maximum):
        """All remaining horizons in one array, including a zero terminal row."""
        m, gamma = self.model, self.model.config.gamma
        times = np.arange(maximum + 1)

        def geometric(steps):
            return steps if gamma == 1 else (1 - gamma**steps) / (1 - gamma)

        value = -geometric(times)[:, None] * self.mismatch[None, :]
        for rank in range(min(m.n, maximum)):
            gains = (
                geometric(np.maximum(times - rank, 0))[:, None]
                * self.gains[None, :, rank]
                - m.config.switch_cost
            )
            value += gamma**rank * np.maximum(gains, 0) * (times > rank)[:, None]
        device = self.order[:, 0]
        target = 1 - m.configurations[np.arange(len(device)), device]
        actions = np.where(
            geometric(times)[:, None] * self.gains[None, :, 0]
            > m.config.switch_cost + 1e-12,
            (1 + 2 * device + target)[None, :],
            0,
        )
        return value, actions


class RolloutSearch(ForwardSearch):
    def __init__(self, model):
        super().__init__(model)
        self.tails = {}
        self.plans = {}

    def clear(self):
        super().clear()
        self.tails.clear()
        self.plans.clear()

    def values(self, belief, depth, remaining):
        if depth < 0 or remaining < 0:
            raise ValueError("Depth and remaining steps must be nonnegative")
        plan_key = belief.tobytes(), depth
        if plan_key not in self.plans or self.plans[plan_key][0] < remaining:
            root_key = belief.tobytes(), remaining
            values, actions = self._rollout(
                belief, root_key, (0,) * len(self.likelihoods), depth, remaining
            )
            self.plans[plan_key] = (remaining, values, actions)
        _, values, actions = self.plans[plan_key]
        return values[remaining], actions[remaining]

    def _rollout(self, root, root_key, counts, depth, remaining):
        key = root_key, counts, depth, remaining
        if key in self.cache:
            return self.cache[key]
        posterior_key = root_key, counts
        if posterior_key not in self.posterior_cache:
            likelihood = np.ones_like(root)
            for i, count in enumerate(counts):
                if count:
                    likelihood *= self.likelihoods[i] ** count
            self.posterior_cache[posterior_key] = normalize(root * likelihood)
        belief = self.posterior_cache[posterior_key]
        m = self.model
        if depth == 0:
            if posterior_key not in self.tails:
                self.tails[posterior_key] = ActionOnlyTail(m, belief)
            result = self.tails[posterior_key].table(remaining)
        else:
            # Vectorize over all remaining times as well as device configurations.
            # Reuse the same plan after physical actions that leave beliefs fixed.
            q = np.broadcast_to(
                m.expected_rewards(belief),
                (remaining, len(m.configurations), len(m.actions)),
            ).copy()
            if remaining:
                future = self._rollout(root, root_key, counts, depth - 1, remaining)[0][
                    :-1
                ]
                q[:, :, : m.first_question] += (
                    m.config.gamma * future[:, m.next_config[:, : m.first_question]]
                )
                for action in m.questions:
                    for answer, probability in enumerate(belief @ m.questions[action]):
                        if probability <= 0:
                            continue
                        updated = list(counts)
                        updated[self.offsets[action] + answer] += 1
                        future = self._rollout(
                            root, root_key, tuple(updated), depth - 1, remaining
                        )[0][:-1]
                        q[:, :, action] += m.config.gamma * probability * future
            actions = np.zeros((remaining + 1, len(m.configurations)), dtype=int)
            values = np.zeros_like(actions, dtype=float)
            if remaining:
                actions[1:] = q.argmax(axis=2)
                values[1:] = np.take_along_axis(q, actions[1:, :, None], axis=2)[
                    :, :, 0
                ]
            result = values, actions
        self.cache[key] = result
        return result

    def choose(self, belief, configuration, depth, remaining):
        return int(self.values(belief, depth, remaining)[1][configuration])


class SessionPolicy(Policy):
    def __init__(self, model, name, threshold=0.8):
        super().__init__(model, name, threshold)
        self.rollout = RolloutSearch(model)
        self.no_question_tails = {}

    def start_session(self):
        super().start_session()
        self.rollout.clear()
        self.no_question_tails.clear()

    def choose(self, belief, configuration, step, total_steps):
        remaining = total_steps - step
        if self.name.startswith("rollout_"):
            depth = int(self.name.split("_")[-1])
            return self.rollout.choose(belief, configuration, depth, remaining)
        if self.name == "no_questions_full_session":
            key = belief.tobytes()
            if key not in self.no_question_tails:
                self.no_question_tails[key] = ActionOnlyTail(self.model, belief)
            return int(self.no_question_tails[key].values(remaining)[1][configuration])
        return super().choose(belief, configuration, step, total_steps)
