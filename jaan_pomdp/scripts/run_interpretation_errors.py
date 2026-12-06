#!/usr/bin/env python3
"""Inject controlled context errors into cached language probabilities."""

# ruff: noqa: E402
import argparse
from collections import defaultdict
import csv
import gzip
import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.data import CONTEXTS, load_preferences
from src.language import (
    context_probabilities,
    family_interval,
    make_language_scenario,
    observation_distributions,
    run_language_session,
)
from src.model import Config, PreferencePOMDP

METRICS = ("discounted_reward", "mean_mismatch", "clarifications")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=ROOT / "results/language")
    parser.add_argument("--output", type=Path, default=ROOT / "results/language/errors")
    args = parser.parse_args()
    if args.output.exists():
        raise ValueError("Choose a fresh output directory.")
    base = json.loads((args.results / "protocol.json").read_text())["experiment"]
    protocol = json.loads((ROOT / "data/language_error_protocol.json").read_text())
    alpha = json.loads((args.results / "evaluation/calibration.json").read_text())[
        "selected_uniform_weight"
    ]
    rows = [
        json.loads(line)
        for line in (ROOT / "data/language_requests.jsonl").read_text().splitlines()
    ]
    rows = [
        row
        for row in rows
        if row["split"] == "test" and row["clarity"] != "underspecified"
    ]
    probabilities = {
        row["id"]: context_probabilities(
            json.loads((args.results / "responses" / f"{row['id']}.json").read_text())[
                "response"
            ],
            base["probability_floor"],
        )
        for row in rows
    }
    cached = {}
    with gzip.open(args.results / "evaluation/episodes.csv.gz", "rt") as stream:
        for row in csv.DictReader(stream):
            if (
                row["clarity"] != "underspecified"
                and row["condition"] in protocol["conditions"]
            ):
                key = (
                    row["request_id"],
                    int(row["steps"]),
                    row["user"],
                    int(row["replicate"]),
                    row["condition"],
                )
                cached[key] = {metric: float(row[metric]) for metric in METRICS}
    args.output.mkdir(parents=True)
    (args.output / "protocol.json").write_text(json.dumps(protocol, indent=2) + "\n")
    model = PreferencePOMDP(
        load_preferences(), Config(steps=max(protocol["session_lengths"]))
    )
    request_metrics = []
    started, new_sessions = time.perf_counter(), 0
    with gzip.open(args.output / "episodes.csv.gz", "wt", newline="") as stream:
        writer = None
        for index, row in enumerate(rows):
            family, context = int(row["family"][1:]), CONTEXTS.index(row["context"])
            for steps in protocol["session_lengths"]:
                accumulated = defaultdict(list)
                for user in range(3):
                    for replicate in range(protocol["replicates_per_user"]):
                        rng = np.random.default_rng(
                            np.random.SeedSequence(
                                [
                                    protocol["seed"],
                                    protocol["random_stream"],
                                    family,
                                    user,
                                    replicate,
                                ]
                            )
                        )
                        error_draw, shift = rng.random(), int(rng.integers(1, 3))
                        scenario = make_language_scenario(
                            model,
                            base["seed"],
                            family,
                            user,
                            context,
                            replicate,
                            model.config.steps,
                        )
                        corrupted_outcomes = {}
                        for rate in protocol["error_rates"]:
                            corrupted = error_draw < rate
                            probabilities_used = (
                                np.roll(probabilities[row["id"]], shift)
                                if corrupted
                                else probabilities[row["id"]]
                            )
                            distributions = observation_distributions(
                                probabilities_used,
                                context,
                                alpha,
                                base["point_label_confidence"],
                            )
                            for condition in protocol["conditions"]:
                                if not corrupted:
                                    outcome = cached[
                                        row["id"],
                                        steps,
                                        f"user_{user + 1}",
                                        replicate,
                                        condition,
                                    ]
                                else:
                                    if condition not in corrupted_outcomes:
                                        corrupted_outcomes[condition] = (
                                            run_language_session(
                                                model,
                                                scenario,
                                                distributions[condition],
                                                condition,
                                                steps,
                                            )
                                        )
                                        new_sessions += 1
                                    outcome = corrupted_outcomes[condition]
                                record = {
                                    "request_id": row["id"],
                                    "family": row["family"],
                                    "context": row["context"],
                                    "steps": steps,
                                    "user": f"user_{user + 1}",
                                    "replicate": replicate,
                                    "error_rate": rate,
                                    "error_injected": int(corrupted),
                                    "condition": condition,
                                    **{metric: outcome[metric] for metric in METRICS},
                                }
                                if writer is None:
                                    writer = csv.DictWriter(
                                        stream, fieldnames=list(record)
                                    )
                                    writer.writeheader()
                                writer.writerow(record)
                                accumulated[rate, condition].append(record)
                for (rate, condition), outcomes in accumulated.items():
                    request_metrics.append(
                        {
                            "request_id": row["id"],
                            "family": row["family"],
                            "context": row["context"],
                            "steps": steps,
                            "error_rate": rate,
                            "condition": condition,
                            **{
                                metric: float(
                                    np.mean([outcome[metric] for outcome in outcomes])
                                )
                                for metric in (*METRICS, "error_injected")
                            },
                        }
                    )
            if (index + 1) % 12 == 0:
                print(
                    f"Error test: {index + 1}/{len(rows)} informative requests",
                    flush=True,
                )
    with (args.output / "request_metrics.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(request_metrics[0]))
        writer.writeheader()
        writer.writerows(request_metrics)
    summaries = {}
    for steps in protocol["session_lengths"]:
        summaries[str(steps)] = {}
        for rate in protocol["error_rates"]:
            subset = [
                row
                for row in request_metrics
                if row["steps"] == steps and row["error_rate"] == rate
            ]
            grouped = defaultdict(list)
            for row in subset:
                grouped[row["condition"], row["family"]].append(row)
            families = sorted({row["family"] for row in subset})
            contexts = [
                grouped[protocol["conditions"][0], family][0]["context"]
                for family in families
            ]
            means = {
                condition: {
                    metric: np.array(
                        [
                            np.mean([row[metric] for row in grouped[condition, family]])
                            for family in families
                        ]
                    )
                    for metric in METRICS
                }
                for condition in protocol["conditions"]
            }

            def estimate(values):
                return family_interval(
                    values, contexts, protocol["seed"], protocol["bootstrap_draws"]
                )

            summaries[str(steps)][str(rate)] = {
                "realized_error_rate": float(
                    np.mean([row["error_injected"] for row in subset])
                ),
                "conditions": {
                    condition: {
                        metric: estimate(values) for metric, values in metrics.items()
                    }
                    for condition, metrics in means.items()
                },
                "paired_differences": {
                    f"probabilities_minus_{condition}": {
                        metric: estimate(
                            means["calibrated_probabilities"][metric]
                            - means[condition][metric]
                        )
                        for metric in METRICS
                    }
                    for condition in ("point_label", "calibrated_no_questions")
                },
            }
    (args.output / "summary.json").write_text(json.dumps(summaries, indent=2) + "\n")
    (args.output / "completion.json").write_text(
        json.dumps(
            {
                "policy_session_records": len(rows)
                * len(protocol["session_lengths"])
                * 3
                * protocol["replicates_per_user"]
                * len(protocol["error_rates"])
                * len(protocol["conditions"]),
                "newly_simulated_sessions": new_sessions,
                "wall_seconds": time.perf_counter() - started,
                "source_sha256": hashlib.sha256(
                    Path(__file__).read_bytes()
                ).hexdigest(),
                "base_completion_sha256": hashlib.sha256(
                    (args.results / "evaluation/completion.json").read_bytes()
                ).hexdigest(),
            },
            indent=2,
        )
        + "\n"
    )
    print(
        f"Saved error sensitivity results, with {new_sessions} newly simulated sessions."
    )


if __name__ == "__main__":
    main()
