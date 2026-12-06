"""Language observations and paired, independent-session evaluation.

The language model supplies P(context | text) under a uniform context prior.
We combine that distribution with independent simulated identity observations.
No Gaussian activity cue or latent label reaches the language-driven filter.
"""

import json

import numpy as np

from .data import CONTEXTS
from .model import confusion, normalize
from .planning import SessionPolicy
from .simulation import categorical

METRICS = (
    "discounted_reward",
    "mean_mismatch",
    "clarifications",
    "wrong_switches",
    "first_action_differs_from_gold",
)


def context_probabilities(response, floor):
    content = response["choices"][0]["message"]["content"]
    parsed = json.loads(content)
    values = np.array([parsed[name] for name in CONTEXTS], dtype=float)
    if np.any(~np.isfinite(values)) or np.any(values < 0) or values.sum() <= 0:
        raise ValueError("Invalid language probabilities")
    return normalize(np.maximum(values, floor))


def fit_uniform_mixture(rows, probabilities, grid):
    """Choose calibration using validation log loss, never planner returns."""
    validation = [row for row in rows if row["split"] == "validation"]
    scores = []
    for alpha in grid:
        losses = [
            -np.log(
                (1 - alpha) * probabilities[row["id"]][CONTEXTS.index(row["context"])]
                + alpha / 3
            )
            for row in validation
        ]
        scores.append(
            {"uniform_weight": alpha, "negative_log_likelihood": float(np.mean(losses))}
        )
    selected = min(
        scores,
        key=lambda score: (score["negative_log_likelihood"], score["uniform_weight"]),
    )
    return {
        "validation_requests": len(validation),
        "candidates": scores,
        "selected_uniform_weight": selected["uniform_weight"],
    }


def observation_distributions(probabilities, context, alpha, point_confidence):
    gold = np.eye(3)[context]
    point = np.full(3, (1 - point_confidence) / 2)
    point[int(probabilities.argmax())] = point_confidence
    calibrated = (1 - alpha) * probabilities + alpha / 3
    return {
        "gold_context": gold,
        "no_text": np.ones(3) / 3,
        "point_label": point,
        "raw_probabilities": probabilities,
        "calibrated_probabilities": calibrated,
        "calibrated_no_questions": calibrated,
    }


def initial_belief(model, context_distribution, speaker, location):
    # The uniform context prior cancels in the posterior-to-likelihood ratio.
    return normalize(
        model.prior()
        * context_distribution[model.context]
        * model.speaker[:, speaker]
        * model.location[:, location]
    )


def make_language_scenario(
    model, seed, family, user, context, replicate, maximum_steps
):
    rng = np.random.default_rng(
        np.random.SeedSequence([seed, 7201, family, user, replicate])
    )
    theta = model.preference_probabilities[user, context].astype(int)
    speaker = categorical(
        confusion(3, model.config.speaker_accuracy)[user], rng.random()
    )
    location = categorical(
        confusion(3, model.config.location_accuracy)[user], rng.random()
    )
    initial = int(rng.integers(len(model.configurations)))
    uniforms = rng.random((maximum_steps, len(model.questions)))
    answers = {}
    for index, action in enumerate(model.questions):
        truth = user if index == 0 else context if index == 1 else theta[index - 2]
        size = 3 if index < 2 else 2
        likelihood = confusion(size, model.config.answer_accuracy)[truth]
        answers[action] = [categorical(likelihood, draw) for draw in uniforms[:, index]]
    return {
        "user": user,
        "context": context,
        "theta": theta,
        "speaker": speaker,
        "location": location,
        "initial": initial,
        "answers": answers,
    }


def run_language_session(model, scenario, distribution, condition, steps):
    name = (
        "no_questions_full_session"
        if condition == "calibrated_no_questions"
        else "rollout_1"
    )
    policy = SessionPolicy(model, name)
    belief = initial_belief(
        model, distribution, scenario["speaker"], scenario["location"]
    )
    configuration = scenario["initial"]
    discounted_reward, mismatches, questions, wrong_switches = 0.0, 0.0, 0, 0
    first_action = None
    for step in range(steps):
        action = policy.choose(belief, configuration, step, steps)
        if first_action is None:
            first_action = action
        before = configuration
        configuration = int(model.next_config[configuration, action])
        discounted_reward += model.config.gamma**step * model.actual_reward(
            scenario["theta"], scenario["user"], scenario["context"], before, action
        )
        mismatches += float(
            np.mean(model.configurations[configuration] != scenario["theta"])
        )
        if model.switches[before, action]:
            device, setting = model.command_targets[action]
            wrong_switches += int(setting != scenario["theta"][device])
        if action in model.questions:
            questions += 1
            belief = model.update(belief, action, scenario["answers"][action][step])
    return {
        "discounted_reward": discounted_reward,
        "mean_mismatch": mismatches / steps,
        "clarifications": questions,
        "wrong_switches": wrong_switches,
        "first_action": first_action,
    }


def family_interval(values, contexts, seed, draws):
    """Stratified bootstrap of family means, with all variants kept together."""
    values = np.asarray(values, dtype=float)
    contexts = np.asarray(contexts)
    rng = np.random.default_rng(seed)
    estimates = np.zeros(draws)
    for context in np.unique(contexts):
        group = values[contexts == context]
        indices = rng.integers(len(group), size=(draws, len(group)))
        estimates += group[indices].sum(axis=1) / len(values)
    return {
        "mean": float(values.mean()),
        "ci95": np.quantile(estimates, [0.025, 0.975]).tolist(),
        "families": len(values),
    }
