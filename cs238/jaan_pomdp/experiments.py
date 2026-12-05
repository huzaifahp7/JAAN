"""Run validation, the condition sweep, and the fixed-size primary comparison."""

import csv
import hashlib
import json
import platform
import time
from dataclasses import replace
from pathlib import Path

import numpy as np

from .data import load_preferences
from .model import Config, PreferencePOMDP
from .planning import SessionPolicy
from .simulation import Condition, make_chain, run_chain
from .statistics import METRICS, confidence_interval, summarize

DEPTHS = (1, 2, 3)
THRESHOLDS = (0.0, 0.5, 0.7, 0.85, 0.95)
SWEEP_SEED = 20261204
PRIMARY_SEED = 20261205
SESSIONS = 3


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2) + "\n")


def write_csv(path, rows):
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def conditions():
    base = Config()
    noisy = replace(
        base,
        speaker_accuracy=0.55,
        location_accuracy=0.45,
        activity_sd=1.0,
        answer_accuracy=0.75,
    )
    sweep = [
        Condition(f"{label}_{steps}", replace(config, steps=steps))
        for label, config in (("default", base), ("high_noise", noisy))
        for steps in (8, 16, 32)
    ]
    return sweep + [
        Condition("no_profiles_8", base, no_profiles=True),
        Condition("no_temporal_8", base, no_temporal=True),
    ]


def create_models(data, condition):
    world = PreferencePOMDP(data, condition.config)
    controller = PreferencePOMDP(
        data, condition.config, no_profiles=condition.no_profiles
    )
    return world, controller


def evaluate_condition(data, condition, policies, chains, seed, split, threshold=0):
    world, controller = create_models(data, condition)
    records = []
    for chain in range(chains):
        scenarios = make_chain(world, seed, split, chain, SESSIONS)
        for policy in policies:
            rows, _ = run_chain(
                world,
                controller,
                scenarios,
                policy,
                chain,
                condition.name,
                threshold=threshold,
                no_temporal=condition.no_temporal,
                policy_factory=SessionPolicy,
            )
            records.extend(rows)
        if chains >= 512 and (chain + 1) % 1024 == 0:
            print(f"  {condition.name}: {chain + 1:,}/{chains:,} chains", flush=True)
    return records


def select_policies(data, validation_chains):
    """Select one global depth and threshold before any test simulation."""
    scores = {f"rollout_{depth}": [] for depth in DEPTHS}
    scores.update({f"threshold_{threshold}": [] for threshold in THRESHOLDS})
    records = []
    for condition in conditions()[:6]:
        world, controller = create_models(data, condition)
        for chain in range(validation_chains):
            scenarios = make_chain(world, SWEEP_SEED, 9001, chain, SESSIONS)
            for candidate in scores:
                is_threshold = candidate.startswith("threshold_")
                policy = "confidence_threshold" if is_threshold else candidate
                threshold = float(candidate.split("_")[1]) if is_threshold else 0
                rows, _ = run_chain(
                    world,
                    controller,
                    scenarios,
                    policy,
                    chain,
                    condition.name,
                    threshold=threshold,
                    policy_factory=SessionPolicy,
                )
                scores[candidate].append(
                    np.mean(
                        [
                            row["discounted_reward"] / condition.config.steps
                            for row in rows
                        ]
                    )
                )
                records.extend({**row, "candidate": candidate} for row in rows)
        print(f"Validation complete: {condition.name}", flush=True)
    means = {name: float(np.mean(values)) for name, values in scores.items()}
    depth = max(DEPTHS, key=lambda value: means[f"rollout_{value}"])
    threshold = max(THRESHOLDS, key=lambda value: means[f"threshold_{value}"])
    return {"depth": depth, "threshold": threshold, "validation_scores": means}, records


def component_comparisons(rows, selected, chains):
    lookup = {
        (row["condition"], row["policy"], row["chain"], row["session"]): row
        for row in rows
    }
    results = {}
    for ablation in ("no_profiles_8", "no_temporal_8"):
        results[ablation] = {}
        for metric in METRICS:
            differences = np.array(
                [
                    np.mean(
                        [
                            lookup["default_8", selected, chain, session][metric]
                            - lookup[ablation, selected, chain, session][metric]
                            for session in range(SESSIONS)
                        ]
                    )
                    for chain in range(chains)
                ]
            )
            results[ablation][metric] = confidence_interval(
                differences, SWEEP_SEED + 123
            )
    return results


def run_experiments(output, full=False):
    output = Path(output)
    if output.exists() and any(output.iterdir()):
        raise ValueError(
            "Choose an empty output directory to preserve previous results"
        )
    output.mkdir(parents=True, exist_ok=True)
    data = load_preferences()
    validation_chains, sweep_chains, primary_chains = (
        (32, 256, 8192) if full else (4, 8, 32)
    )
    source_files = sorted(Path(__file__).parent.glob("*.py"))
    protocol = {
        "mode": "full" if full else "quick",
        "sessions_per_chain": SESSIONS,
        "validation_chains": validation_chains,
        "sweep_chains": sweep_chains,
        "primary_chains": primary_chains,
        "sweep_seed": SWEEP_SEED,
        "primary_seed": PRIMARY_SEED,
        "validation_split": 9001,
        "sweep_split": 9002,
        "primary_split": 9102,
        "primary_metric": "discounted_reward",
        "primary_condition": "default_8",
        "primary_comparator": "no_questions_full_session",
        "bootstrap_draws": 5000,
        "selection": "Maximize mean validation discounted reward per decision across the six noise/length settings. Exact ties favor smaller candidates.",
        "stopping": "Fixed sample counts. No interim effect testing.",
        "conditions": [
            {
                "name": c.name,
                "config": c.config.asdict(),
                "no_profiles": c.no_profiles,
                "no_temporal": c.no_temporal,
            }
            for c in conditions()
        ],
        "source_sha256": {
            p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in source_files
        },
        "numpy_version": np.__version__,
        "python_version": platform.python_version(),
    }
    write_json(output / "protocol.json", protocol)
    started = time.perf_counter()
    selection, validation_rows = select_policies(data, validation_chains)
    write_json(output / "selection.json", selection)
    write_csv(output / "validation.csv", validation_rows)
    selected = f"rollout_{selection['depth']}"
    policies = (
        "context_aware_greedy",
        "planner",
        "confidence_threshold",
        "no_questions_full_session",
        selected,
        "oracle",
    )
    print(
        f"Frozen depth={selection['depth']}, threshold={selection['threshold']}",
        flush=True,
    )
    sweep_rows, sweep_summary = [], {}
    for condition in conditions():
        rows = evaluate_condition(
            data,
            condition,
            policies,
            sweep_chains,
            SWEEP_SEED,
            9002,
            threshold=selection["threshold"],
        )
        sweep_summary[condition.name] = summarize(rows, policies, SWEEP_SEED + 123)
        sweep_rows.extend(rows)
        print(f"Test condition complete: {condition.name}", flush=True)
    write_csv(output / "sweep.csv", sweep_rows)
    write_json(output / "sweep.json", sweep_summary)
    write_json(
        output / "components.json",
        component_comparisons(sweep_rows, selected, sweep_chains),
    )
    primary_policies = ("no_questions_full_session", selected)
    primary_rows = evaluate_condition(
        data, conditions()[0], primary_policies, primary_chains, PRIMARY_SEED, 9102
    )
    write_csv(output / "primary.csv", primary_rows)
    primary_summary = summarize(primary_rows, primary_policies, PRIMARY_SEED + 1123)
    write_json(output / "primary.json", primary_summary)
    write_json(
        output / "completion.json",
        {
            "status": "complete",
            "elapsed_seconds": time.perf_counter() - started,
            "validation_evaluations": len(validation_rows),
            "sweep_evaluations": len(sweep_rows),
            "primary_evaluations": len(primary_rows),
        },
    )
    print(f"Saved experiment to {output}", flush=True)
