"""Seeded session generation and paired policy evaluation."""

import time
from dataclasses import dataclass

import numpy as np

from .data import CONTEXTS, USERS
from .model import Config, confusion
from .planning import SessionPolicy


@dataclass(frozen=True)
class Condition:
    name: str
    config: Config
    no_profiles: bool = False
    no_temporal: bool = False


def categorical(probabilities, uniform):
    return min(
        int(np.searchsorted(np.cumsum(probabilities), uniform, side="right")),
        len(probabilities) - 1,
    )


def make_chain(model, master_seed, split, chain, sessions):
    """Exogenous outcomes are drawn before any policy acts.

    Each chain is one hidden, fixed user across several daily sessions. Context
    follows that user's Markov matrix. Questions share potential answers at
    each (session, timestep, question) across policies, regardless of action order.
    """
    rng = np.random.default_rng(np.random.SeedSequence([master_seed, split, chain]))
    user, context = int(rng.integers(3)), int(rng.integers(3))
    result = []
    previous = None
    for day in range(sessions):
        if day:
            context = categorical(model.transition[user, context], rng.random())
        preference_uniforms = rng.random(4)
        theta = (
            preference_uniforms[: model.n]
            < model.preference_probabilities[user, context]
        ).astype(int)
        initial = rng.integers(2, size=4)[: model.n]
        speaker = categorical(
            confusion(3, model.config.speaker_accuracy)[user], rng.random()
        )
        location = categorical(
            confusion(3, model.config.location_accuracy)[user], rng.random()
        )
        activity = [-1.0, 0.0, 1.0][context] + model.config.activity_sd * rng.normal()
        uniforms = rng.random((model.config.steps, 6))
        answers = {}
        for action in model.questions:
            idx = action - model.first_question
            truth = user if idx == 0 else context if idx == 1 else theta[idx - 2]
            size = 3 if idx < 2 else 2
            probabilities = confusion(size, model.config.answer_accuracy)[truth]
            answers[action] = [
                categorical(probabilities, value) for value in uniforms[:, idx]
            ]
        result.append(
            {
                "user": user,
                "context": context,
                "theta": theta,
                "initial": int(initial @ model.bit_weights),
                "speaker": speaker,
                "location": location,
                "activity": float(activity),
                "answers": answers,
                "context_switched": previous is not None and previous != context,
            }
        )
        previous = context
    return result


def run_chain(
    world,
    agent,
    scenario,
    name,
    chain,
    condition,
    *,
    threshold=0.8,
    no_temporal=False,
    trace=False,
):
    policy = SessionPolicy(agent, name, threshold)
    prior = agent.prior()
    records, traces = [], []
    for session, truth in enumerate(scenario):
        policy.start_session()
        belief = agent.observe_cues(
            prior, truth["speaker"], truth["location"], truth["activity"]
        )
        configuration = truth["initial"]
        (
            returns,
            mismatches,
            asks,
            switches,
            identity_correct,
            target_correct,
            decision_ms,
        ) = [], [], 0, 0, 0, 0, []
        first_match = (
            0
            if np.array_equal(world.configurations[configuration], truth["theta"])
            else None
        )
        for step in range(world.config.steps):
            start = time.perf_counter_ns()
            if name == "oracle":
                # Static desired settings and nonnegative costs: fix the most
                # valuable remaining mismatch, or wait if horizon cannot repay it.
                mismatch = world.configurations[configuration] != truth["theta"]
                gains = world.weights * mismatch
                j = int(gains.argmax())
                remaining_value = gains[j] * sum(
                    world.config.gamma**k for k in range(world.config.steps - step)
                )
                action = (
                    1 + 2 * j + int(truth["theta"][j])
                    if remaining_value > world.config.switch_cost
                    else 0
                )
            else:
                action = policy.choose(belief, configuration, step, world.config.steps)
            decision_ms.append((time.perf_counter_ns() - start) / 1e6)
            inferred_user = int(agent.user_context(belief).sum(axis=1).argmax())
            before = configuration
            configuration = int(world.next_config[configuration, action])
            reward = world.actual_reward(
                truth["theta"], truth["user"], truth["context"], before, action
            )
            changed = int(world.switches[before, action])
            if changed:
                switches += 1
                identity_correct += int(inferred_user == truth["user"])
                j, value = world.command_targets[action]
                target_correct += int(value == truth["theta"][j])
            is_question = action in world.questions
            answer = truth["answers"][action][step] if is_question else None
            if is_question:
                asks += 1
                belief = agent.update(belief, action, answer)
            mismatch = float(
                np.mean(world.configurations[configuration] != truth["theta"])
            )
            if mismatch == 0 and first_match is None:
                first_match = step + 1
            returns.append(reward)
            mismatches.append(mismatch)
            if trace:
                traces.append(
                    {
                        "condition": condition,
                        "policy": name,
                        "chain": chain,
                        "session": session,
                        "step": step,
                        "true_user": USERS[truth["user"]],
                        "true_context": CONTEXTS[truth["context"]],
                        "theta": truth["theta"].tolist(),
                        "passive_cues": {
                            k: truth[k] for k in ("speaker", "location", "activity")
                        },
                        "action": world.actions[action],
                        "answer": answer,
                        "reward": reward,
                        "devices_before": world.configurations[before].tolist(),
                        "devices_after": world.configurations[configuration].tolist(),
                        "posterior_user_context": agent.user_context(belief).tolist(),
                    }
                )
        records.append(
            {
                "condition": condition,
                "policy": name,
                "chain": chain,
                "session": session,
                "true_user": USERS[truth["user"]],
                "true_context": CONTEXTS[truth["context"]],
                "total_reward": sum(returns),
                "discounted_reward": sum(
                    world.config.gamma**i * r for i, r in enumerate(returns)
                ),
                "mean_mismatch": float(np.mean(mismatches)),
                "final_mismatch": mismatches[-1],
                "clarifications": asks,
                "clarification_rate": asks / world.config.steps,
                "switches": switches,
                "correct_user_switches": identity_correct
                if name != "oracle"
                else switches,
                "correct_preference_switches": target_correct,
                "context_switched": truth["context_switched"],
                "first_two_step_mismatch_after_context_switch": float(
                    np.mean(mismatches[:2])
                )
                if truth["context_switched"]
                else None,
                "steps_to_first_full_match": first_match,
                "never_fully_matched": first_match is None,
                "mean_planning_ms": float(np.mean(decision_ms)),
                "max_planning_ms": max(decision_ms),
            }
        )
        # Only observations reach the filter. Evaluator rewards and latent truth
        # are deliberately excluded from Bayesian updates.
        prior = agent.next_session_prior(belief, no_temporal=no_temporal)
    return records, traces
