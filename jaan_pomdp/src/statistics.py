"""Paired uncertainty estimates over independent simulation chains."""

import numpy as np

METRICS = (
    "discounted_reward",
    "total_reward",
    "mean_mismatch",
    "final_mismatch",
    "clarifications",
)


def confidence_interval(values, seed, draws=5000):
    """Resample entire chains in batches to keep memory use small."""
    values = np.asarray(values)
    generator = np.random.default_rng(seed)
    estimates = []
    for start in range(0, draws, 100):
        indices = generator.integers(
            len(values), size=(min(100, draws - start), len(values))
        )
        estimates.extend(values[indices].mean(axis=1))
    return {
        "mean": float(values.mean()),
        "ci95": np.quantile(estimates, [0.025, 0.975]).tolist(),
    }


def summarize(rows, policy_names, seed):
    grouped = {}
    for row in rows:
        grouped.setdefault((row["policy"], row["chain"]), []).append(row)
    chains = sorted({row["chain"] for row in rows})
    means = {
        policy: {
            metric: np.array(
                [
                    np.mean([row[metric] for row in grouped[policy, chain]])
                    for chain in chains
                ]
            )
            for metric in METRICS
        }
        for policy in policy_names
    }
    selected = next(name for name in policy_names if name.startswith("rollout_"))
    return {
        "independent_chains": len(chains),
        "policies": {
            name: {
                metric: confidence_interval(values, seed)
                for metric, values in metrics.items()
            }
            for name, metrics in means.items()
        },
        "paired_rollout_minus_baseline": {
            name: {
                metric: confidence_interval(
                    means[selected][metric] - means[name][metric], seed
                )
                for metric in METRICS
            }
            for name in policy_names
            if name != selected
        },
    }
