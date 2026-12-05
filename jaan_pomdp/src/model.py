"""Finite preference POMDP with exact within-session Bayesian updates.

Hidden state is (user, context, fixed desired configuration). Device state is
observed. Passive cues arrive at session start; only questions reveal further
information within a session. All non-question transitions preserve hidden state.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from itertools import product

import numpy as np

from .data import CONTEXTS, DEVICES, USERS


@dataclass(frozen=True)
class Config:
    n_devices: int = 4
    steps: int = 8
    horizon: int = 3
    gamma: float = 0.95
    speaker_accuracy: float = 0.8
    location_accuracy: float = 0.7
    activity_sd: float = 0.5
    answer_accuracy: float = 0.9
    switch_cost: float = 0.25
    preference_flip: float = 0.0
    ask_cost_scale: float = 1.0
    missing_ask_cost: float = 2.0
    user_one_ask_cost: float | None = None
    same_profiles: bool = False

    def __post_init__(self):
        if self.n_devices not in (2, 4) or self.steps < 1 or self.horizon < 1:
            raise ValueError("Use 2 or 4 devices and positive steps/horizon")
        for field in (
            "gamma",
            "speaker_accuracy",
            "location_accuracy",
            "answer_accuracy",
            "preference_flip",
        ):
            if not 0 <= getattr(self, field) <= 1:
                raise ValueError(f"{field} must be in [0, 1]")
        if (
            self.activity_sd <= 0
            or min(self.switch_cost, self.ask_cost_scale, self.missing_ask_cost) < 0
        ):
            raise ValueError("Noise SD must be positive; costs must be nonnegative")
        if self.user_one_ask_cost is not None and self.user_one_ask_cost < 0:
            raise ValueError("Ask cost must be nonnegative")

    def asdict(self):
        return asdict(self)


def confusion(size: int, accuracy: float) -> np.ndarray:
    matrix = np.full((size, size), (1 - accuracy) / (size - 1))
    np.fill_diagonal(matrix, accuracy)
    return matrix


def normalize(values: np.ndarray) -> np.ndarray:
    total = values.sum()
    if not np.isfinite(total) or total <= 0:
        raise ValueError("Observation has zero probability under the model")
    return values / total


class PreferencePOMDP:
    def __init__(self, data: dict, config: Config, *, no_profiles=False):
        self.config = config
        self.n = config.n_devices
        self.configurations = np.array(list(product((0, 1), repeat=self.n)), dtype=int)
        self.bit_weights = 2 ** np.arange(self.n - 1, -1, -1)
        self.weights = np.array(
            [data["settings"][f"weight_{d}"]["value"] for d in DEVICES[: self.n]], float
        )
        if np.any(~np.isfinite(self.weights)) or np.any(self.weights < 0):
            raise ValueError("Mismatch weights must be finite and nonnegative")
        labels = np.zeros((3, 3, self.n))
        for row in data["preferences"]:
            if row["device"] in DEVICES[: self.n]:
                labels[
                    USERS.index(row["user"]),
                    CONTEXTS.index(row["context"]),
                    DEVICES.index(row["device"]),
                ] = row["preferred_on_0_1"]
        if config.same_profiles:
            labels[:] = labels.mean(axis=0) >= 0.5
        p = (
            labels * (1 - config.preference_flip)
            + (1 - labels) * config.preference_flip
        )
        if no_profiles:
            p[:] = p.mean(axis=0)
        self.preference_probabilities = p
        self.ask_costs = np.full((3, 3), config.missing_ask_cost, dtype=float)
        self.assumed_costs = []
        for profile in data["profiles"]:
            u = USERS.index(profile["user"])
            for c, context in enumerate(CONTEXTS):
                value = profile[f"ask_cost_{context}"]
                if value is None:
                    self.assumed_costs.append(f"{USERS[u]}/{context}")
                elif (
                    type(value) not in (int, float)
                    or not np.isfinite(value)
                    or value < 0
                ):
                    raise ValueError(f"Invalid ask cost for {USERS[u]}/{context}")
                else:
                    self.ask_costs[u, c] = value
        if config.user_one_ask_cost is not None:
            self.ask_costs[0] = config.user_one_ask_cost
        if no_profiles:
            self.ask_costs[:] = self.ask_costs.mean(axis=0)
        self.ask_costs *= config.ask_cost_scale
        self.transition = np.zeros((3, 3, 3))
        for row in data["transitions"]:
            self.transition[
                USERS.index(row["user"]), CONTEXTS.index(row["context"])
            ] = row["probabilities"]
        # Enumerate only supported states. With exact self-reports this is 9 states.
        states, conditional = [], []
        for u, c in product(range(3), repeat=2):
            for theta in self.configurations:
                probability = np.prod(np.where(theta, p[u, c], 1 - p[u, c]))
                if probability > 0:
                    states.append((u, c, *theta))
                    conditional.append(probability)
        states = np.array(states, dtype=int)
        self.user, self.context, self.theta = states[:, 0], states[:, 1], states[:, 2:]
        self.conditional = np.array(conditional)
        self.state_costs = self.ask_costs[self.user, self.context]
        self.speaker = confusion(3, config.speaker_accuracy)[self.user]
        self.location = confusion(3, config.location_accuracy)[self.user]
        self.activity_means = np.array([-1.0, 0.0, 1.0])[self.context]
        # Ties favor wait, then lower-index device commands, then questions.
        self.actions = ["wait"]
        self.command_targets = [(-1, -1)]
        for j, device in enumerate(DEVICES[: self.n]):
            for value in (0, 1):
                self.actions.append(f"set_{device}_{value}")
                self.command_targets.append((j, value))
        self.first_question = len(self.actions)
        self.questions = {}
        for name, truth, size in [
            ("ask_user", self.user, 3),
            ("ask_context", self.context, 3),
        ] + [
            (f"ask_{device}", self.theta[:, j], 2)
            for j, device in enumerate(DEVICES[: self.n])
        ]:
            action = len(self.actions)
            self.actions.append(name)
            self.questions[action] = confusion(size, config.answer_accuracy)[truth]
        # next_config[observed_configuration, action] is deterministic.
        self.next_config = np.tile(
            np.arange(2**self.n)[:, None], (1, len(self.actions))
        )
        self.switches = np.zeros_like(self.next_config, dtype=float)
        for action, (j, value) in enumerate(self.command_targets[1:], start=1):
            nxt = self.configurations.copy()
            nxt[:, j] = value
            self.next_config[:, action] = nxt @ self.bit_weights
            self.switches[:, action] = self.configurations[:, j] != value

    def prior(self, user_context: np.ndarray | None = None) -> np.ndarray:
        uc = np.full((3, 3), 1 / 9) if user_context is None else user_context
        return normalize(uc[self.user, self.context] * self.conditional)

    def user_context(self, belief: np.ndarray) -> np.ndarray:
        uc = np.zeros((3, 3))
        np.add.at(uc, (self.user, self.context), belief)
        return uc

    def next_session_prior(
        self, belief: np.ndarray, *, no_temporal=False
    ) -> np.ndarray:
        uc = self.user_context(belief)
        uc = (
            np.repeat(uc.sum(axis=1)[:, None] / 3, 3, axis=1)
            if no_temporal
            else np.einsum("uc,ucd->ud", uc, self.transition)
        )
        return self.prior(uc)

    def observe_cues(self, belief, speaker, location, activity):
        with np.errstate(divide="ignore"):
            logp = (
                np.log(belief)
                + np.log(self.speaker[:, speaker])
                + np.log(self.location[:, location])
                - 0.5
                * ((activity - self.activity_means) / self.config.activity_sd) ** 2
            )
        maximum = np.max(logp)
        if not np.isfinite(maximum):
            raise ValueError("Impossible passive observation")
        return normalize(np.exp(logp - maximum))

    def update(self, belief, action, answer):
        return normalize(belief * self.questions[action][:, answer])

    def branches(self, belief, action):
        joint = belief[:, None] * self.questions[action]
        for answer, probability in enumerate(joint.sum(axis=0)):
            if probability > 0:
                yield float(probability), joint[:, answer] / probability

    def expected_rewards(self, belief):
        desired_on = belief @ self.theta
        mismatch = (
            (1 - self.configurations) * desired_on
            + self.configurations * (1 - desired_on)
        ) @ self.weights
        rewards = -mismatch[self.next_config] - self.config.switch_cost * self.switches
        rewards[:, self.first_question :] -= belief @ self.state_costs
        return rewards

    def actual_reward(self, theta, user, context, configuration, action):
        after = self.next_config[configuration, action]
        return float(
            -np.sum(self.weights * (self.configurations[after] != theta))
            - self.config.switch_cost * self.switches[configuration, action]
            - (self.ask_costs[user, context] if action in self.questions else 0)
        )


class ForwardSearch:
    """Exact Bellman search to a bounded horizon, zero terminal value.

    Evaluate all 2**D observed configurations together. No sampling of answers,
    reward oracle, learned value function, or true latent state enters search.
    """

    def __init__(self, model: PreferencePOMDP):
        self.model = model
        self.cache = {}
        self.posterior_cache = {}
        self.offsets = {}
        likelihoods = []
        for action, matrix in model.questions.items():
            self.offsets[action] = len(likelihoods)
            likelihoods.extend(matrix.T)
        self.likelihoods = np.array(likelihoods)

    def clear(self):
        self.cache.clear()
        self.posterior_cache.clear()

    def values(self, belief, horizon):
        counts = (0,) * len(self.likelihoods)
        return self._values(belief, belief.tobytes(), counts, horizon)

    def _values(self, root, root_key, counts, horizon):
        # Question likelihoods commute because the latent state is fixed within
        # a session. Canonical answer counts merge identical information states
        # without rounding beliefs or approximating the search tree.
        key = (root_key, counts, horizon)
        if key in self.cache:
            return self.cache[key]
        posterior_key = (root_key, counts)
        if posterior_key not in self.posterior_cache:
            likelihood = np.ones_like(root)
            for i, count in enumerate(counts):
                if count:
                    likelihood *= self.likelihoods[i] ** count
            self.posterior_cache[posterior_key] = normalize(root * likelihood)
        belief = self.posterior_cache[posterior_key]
        model = self.model
        q = model.expected_rewards(belief)
        if horizon > 1:
            future, _ = self._values(root, root_key, counts, horizon - 1)
            q[:, : model.first_question] += (
                model.config.gamma
                * future[model.next_config[:, : model.first_question]]
            )
            for action in model.questions:
                expectation = np.zeros(len(model.configurations))
                for answer, probability in enumerate(belief @ model.questions[action]):
                    if probability <= 0:
                        continue
                    updated_counts = list(counts)
                    updated_counts[self.offsets[action] + answer] += 1
                    expectation += (
                        probability
                        * self._values(
                            root, root_key, tuple(updated_counts), horizon - 1
                        )[0]
                    )
                q[:, action] += model.config.gamma * expectation
        actions = q.argmax(axis=1)
        answer = q[np.arange(len(q)), actions], actions
        self.cache[key] = answer
        return answer

    def choose(self, belief, configuration, horizon):
        return int(self.values(belief, horizon)[1][configuration])


def preference_entropy(model, belief):
    mass = np.bincount(
        model.theta @ model.bit_weights, weights=belief, minlength=2**model.n
    )
    mass = mass[mass > 0]
    return float(-mass @ np.log(mass))


class Policy:
    def __init__(self, model, name, threshold=0.8):
        self.model, self.name, self.threshold = model, name, threshold
        self.search = ForwardSearch(model)
        self.pending_device = None

    def start_session(self):
        self.search.clear()
        self.pending_device = None

    def choose(self, belief, configuration, step, total_steps):
        m = self.model
        if self.name == "planner":
            return self.search.choose(
                belief, configuration, min(m.config.horizon, total_steps - step)
            )
        if self.name == "map_greedy":
            point = np.zeros_like(belief)
            point[np.argmax(belief)] = 1
            return int(m.expected_rewards(point)[configuration].argmax())
        if self.name == "always_ask":
            if self.pending_device is None:
                self.pending_device = (step // 2) % m.n
                return m.first_question + 2 + self.pending_device
            j, self.pending_device = self.pending_device, None
            value = int((belief @ m.theta[:, j]) >= 0.5)
            return 1 + 2 * j + value
        if (
            self.name == "confidence_threshold"
            and step + 1 < total_steps
            and belief.max() < self.threshold
        ):
            # Ask the question with maximal information gain about configuration.
            gains = [
                (
                    preference_entropy(m, belief)
                    - sum(
                        prob * preference_entropy(m, post)
                        for prob, post in m.branches(belief, action)
                    ),
                    action,
                )
                for action in m.questions
            ]
            gain, action = max(gains, key=lambda pair: pair[0])
            if gain > 1e-12:
                return action
        if self.name not in ("context_aware_greedy", "confidence_threshold"):
            raise ValueError(f"Unknown policy {self.name}")
        return int(m.expected_rewards(belief)[configuration].argmax())
