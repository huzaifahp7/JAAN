#!/usr/bin/env python3
"""Evaluate cached OpenRouter interpretations. This command makes no API calls."""

# Local imports follow the path setup so the script works from any directory.
# ruff: noqa: E402

import argparse
from collections import defaultdict
import csv
from dataclasses import asdict
from datetime import datetime, timezone
import gzip
import hashlib
import json
from pathlib import Path
import platform
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data import CONTEXTS, load_preferences
from src.language import (
    METRICS,
    context_probabilities,
    family_interval,
    fit_uniform_mixture,
    make_language_scenario,
    observation_distributions,
    run_language_session,
)
from src.model import Config, PreferencePOMDP


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2) + "\n")


def interpretation_metrics(rows, probabilities, alpha):
    summaries = {}
    for clarity in ("all", "explicit", "indirect", "underspecified"):
        subset = [
            row
            for row in rows
            if row["split"] == "test"
            and (clarity == "all" or row["clarity"] == clarity)
        ]
        labels = np.array([CONTEXTS.index(row["context"]) for row in subset])
        raw = np.array([probabilities[row["id"]] for row in subset])
        calibrated = (1 - alpha) * raw + alpha / 3
        confusion = np.zeros((3, 3), dtype=int)
        np.add.at(confusion, (labels, raw.argmax(axis=1)), 1)
        summaries[clarity] = {
            "requests": len(subset),
            "correct": int(np.sum(raw.argmax(axis=1) == labels)),
            "accuracy": float(np.mean(raw.argmax(axis=1) == labels)),
            "confusion_true_rows_predicted_columns": confusion.tolist(),
        }
        for name, values in (("raw", raw), ("calibrated", calibrated)):
            summaries[clarity][name] = {
                "negative_log_likelihood": float(
                    -np.log(values[np.arange(len(labels)), labels]).mean()
                ),
                "brier_score": float(
                    np.mean(np.sum((values - np.eye(3)[labels]) ** 2, axis=1))
                ),
                "mean_max_probability": float(values.max(axis=1).mean()),
            }
    return summaries


def summarize(request_metrics, protocol):
    summaries = {}
    # Inference errors are descriptive subgroups, not randomized treatments.
    for steps in protocol["session_lengths"]:
        summaries[str(steps)] = {}
        for group in (
            "all",
            "explicit",
            "indirect",
            "underspecified",
            "correct",
            "incorrect",
        ):
            rows = [
                row
                for row in request_metrics
                if row["steps"] == steps
                and (
                    group == "all"
                    or row["clarity"] == group
                    or group == "correct"
                    and row["interpretation_correct"]
                    or group == "incorrect"
                    and not row["interpretation_correct"]
                )
            ]
            by_family = defaultdict(list)
            for row in rows:
                by_family[row["condition"], row["family"]].append(row)
            families = sorted({row["family"] for row in rows})
            contexts = [
                by_family["gold_context", family][0]["context"] for family in families
            ]
            means = {
                condition: {
                    metric: np.array(
                        [
                            np.mean(
                                [row[metric] for row in by_family[condition, family]]
                            )
                            for family in families
                        ]
                    )
                    for metric in METRICS
                }
                for condition in protocol["conditions"]
            }

            def estimates(values):
                return family_interval(
                    values, contexts, protocol["seed"], protocol["bootstrap_draws"]
                )

            pairs = [
                (name, "gold_context")
                for name in protocol["conditions"]
                if name != "gold_context"
            ]
            pairs += [
                ("calibrated_probabilities", name)
                for name in (
                    "calibrated_no_questions",
                    "point_label",
                    "raw_probabilities",
                    "no_text",
                )
            ]
            summaries[str(steps)][group] = {
                "requests": len(rows) // len(protocol["conditions"]),
                "families": len(families),
                "weighting": "Equal family weights. Correct/incorrect subgroups average available variants within each family.",
                "conditions": {
                    name: {
                        metric: estimates(values) for metric, values in metrics.items()
                    }
                    for name, metrics in means.items()
                },
                "paired_differences": {
                    f"{a}_minus_{b}": {
                        metric: estimates(means[a][metric] - means[b][metric])
                        for metric in METRICS
                    }
                    for a, b in pairs
                },
            }
    return summaries


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--responses", type=Path, default=ROOT / "results/language")
    parser.add_argument(
        "--output", type=Path, default=ROOT / "results/language/evaluation"
    )
    args = parser.parse_args()
    if args.output.exists():
        raise ValueError("Output already exists. Choose a fresh output directory.")
    snapshot = json.loads((args.responses / "protocol.json").read_text())
    for name, expected in snapshot["input_sha256"].items():
        if hashlib.sha256((ROOT / "data" / name).read_bytes()).hexdigest() != expected:
            raise ValueError(f"Input changed since inference: {name}")
    protocol = snapshot["experiment"]
    rows = [
        json.loads(line)
        for line in (ROOT / "data/language_requests.jsonl").read_text().splitlines()
    ]
    responses = {
        row["id"]: json.loads(
            (args.responses / "responses" / f"{row['id']}.json").read_text()
        )
        for row in rows
    }
    probabilities = {
        key: context_probabilities(value["response"], protocol["probability_floor"])
        for key, value in responses.items()
    }
    calibration = fit_uniform_mixture(
        rows, probabilities, protocol["calibration_uniform_mixture_grid"]
    )
    alpha = calibration["selected_uniform_weight"]
    args.output.mkdir(parents=True)
    write_json(args.output / "calibration.json", calibration)
    write_json(
        args.output / "interpretation.json",
        interpretation_metrics(rows, probabilities, alpha),
    )
    test = [row for row in rows if row["split"] == "test"]
    config = Config(steps=max(protocol["session_lengths"]))
    model = PreferencePOMDP(load_preferences(), config)
    started = time.perf_counter()
    request_metrics, episode_count = [], 0
    with gzip.open(args.output / "episodes.csv.gz", "wt", newline="") as stream:
        writer = None
        for request_index, row in enumerate(test):
            context = CONTEXTS.index(row["context"])
            family = int(row["family"][1:])
            correct = int(probabilities[row["id"]].argmax() == context)
            distributions = observation_distributions(
                probabilities[row["id"]],
                context,
                alpha,
                protocol["point_label_confidence"],
            )
            for steps in protocol["session_lengths"]:
                accumulated = defaultdict(list)
                for user in range(3):
                    for replicate in range(protocol["replicates_per_user"]):
                        scenario = make_language_scenario(
                            model,
                            protocol["seed"],
                            family,
                            user,
                            context,
                            replicate,
                            config.steps,
                        )
                        gold_action = None
                        for condition in protocol["conditions"]:
                            outcome = run_language_session(
                                model,
                                scenario,
                                distributions[condition],
                                condition,
                                steps,
                            )
                            if condition == "gold_context":
                                gold_action = outcome["first_action"]
                            outcome["first_action_differs_from_gold"] = int(
                                outcome["first_action"] != gold_action
                            )
                            record = {
                                "request_id": row["id"],
                                "family": row["family"],
                                "clarity": row["clarity"],
                                "context": row["context"],
                                "interpretation_correct": correct,
                                "steps": steps,
                                "user": f"user_{user + 1}",
                                "replicate": replicate,
                                "condition": condition,
                                **outcome,
                            }
                            if writer is None:
                                writer = csv.DictWriter(stream, fieldnames=list(record))
                                writer.writeheader()
                            writer.writerow(record)
                            accumulated[condition].append(outcome)
                            episode_count += 1
                for condition, outcomes in accumulated.items():
                    request_metrics.append(
                        {
                            "request_id": row["id"],
                            "family": row["family"],
                            "clarity": row["clarity"],
                            "context": row["context"],
                            "interpretation_correct": correct,
                            "steps": steps,
                            "condition": condition,
                            **{
                                metric: float(
                                    np.mean([outcome[metric] for outcome in outcomes])
                                )
                                for metric in METRICS
                            },
                        }
                    )
            if (request_index + 1) % 12 == 0:
                print(
                    f"Evaluated {request_index + 1}/{len(test)} requests, {episode_count} policy sessions",
                    flush=True,
                )
    simulation_seconds = time.perf_counter() - started
    with (args.output / "request_metrics.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(request_metrics[0]))
        writer.writeheader()
        writer.writerows(request_metrics)
    write_json(args.output / "summary.json", summarize(request_metrics, protocol))
    source_paths = sorted((ROOT / "src").glob("*.py")) + [
        Path(__file__),
        ROOT / "scripts/query_language_model.py",
    ]
    write_json(
        args.output / "completion.json",
        {
            "completed_utc": datetime.now(timezone.utc).isoformat(),
            "policy_session_evaluations": episode_count,
            "sessions_per_condition_per_length": len(test)
            * 3
            * protocol["replicates_per_user"],
            "simulation_seconds": simulation_seconds,
            "total_evaluation_seconds": time.perf_counter() - started,
            "config": asdict(config),
            "python": platform.python_version(),
            "numpy": np.__version__,
            "platform": platform.platform(),
            "processor": platform.machine(),
            "source_sha256": {
                str(path.relative_to(ROOT)): hashlib.sha256(
                    path.read_bytes()
                ).hexdigest()
                for path in source_paths
            },
            "response_sha256": {
                f"responses/{row['id']}.json": hashlib.sha256(
                    (args.responses / "responses" / f"{row['id']}.json").read_bytes()
                ).hexdigest()
                for row in rows
            },
        },
    )
    print(
        f"Saved {episode_count} policy-session evaluations. Calibration uniform weight: {alpha}"
    )


if __name__ == "__main__":
    main()
