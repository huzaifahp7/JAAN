"""Plot the language experiment and write the paper's numerical table."""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SERIES = (
    ("point_label", "Forced label (98%)", "#b05b45", "s"),
    ("calibrated_no_questions", "Probabilities, no questions", "#777e89", "^"),
    ("calibrated_probabilities", "Probabilities + clarification", "#1769aa", "o"),
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=ROOT / "results/language")
    parser.add_argument("--paper", type=Path, default=ROOT / "paper")
    args = parser.parse_args()
    main_results = json.loads((args.results / "evaluation/summary.json").read_text())
    errors = json.loads((args.results / "errors/summary.json").read_text())
    plt.rcParams.update(
        {
            "font.size": 9,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "pdf.fonttype": 42,
        }
    )
    figure, axes = plt.subplots(1, 2, figsize=(7.2, 2.8), layout="constrained")
    groups = ("explicit", "indirect", "underspecified")
    rates = (0, 0.1, 0.25, 0.5)
    for series_index, (condition, label, color, marker) in enumerate(SERIES):
        for axis_index, entries in enumerate(
            (
                [
                    main_results["8"][group]["conditions"][condition]["mean_mismatch"]
                    for group in groups
                ],
                [
                    errors["16"][str(rate)]["conditions"][condition]["mean_mismatch"]
                    for rate in rates
                ],
            )
        ):
            means = np.array([entry["mean"] for entry in entries]) * 100
            bounds = np.array([entry["ci95"] for entry in entries]) * 100
            x = (
                np.arange(3) + (series_index - 1) * 0.07
                if axis_index == 0
                else np.array(rates) * 100
            )
            axes[axis_index].errorbar(
                x,
                means,
                yerr=[means - bounds[:, 0], bounds[:, 1] - means],
                color=color,
                marker=marker,
                label=label,
                capsize=2,
                linewidth=1.2,
            )
    axes[0].set_title("Request ambiguity, 8 decisions", fontsize=10)
    axes[0].set_xticks(range(3), ["Explicit", "Indirect", "Unspecified"])
    axes[0].set_xlabel("Request wording")
    axes[1].set_title("Injected errors, 16 decisions", fontsize=10)
    axes[1].set_xticks([0, 10, 25, 50])
    axes[1].set_xlabel("Nominal wrong-context rate (%)")
    for ax in axes:
        ax.set_ylabel("Device mismatch (%)")
        ax.set_ylim(0, 34)
        ax.grid(axis="y", color="#e5e7eb")
        ax.set_axisbelow(True)
    handles, labels = axes[0].get_legend_handles_labels()
    figure.legend(
        handles, labels, loc="outside lower center", ncol=3, frameon=False, fontsize=8
    )
    for extension in ("pdf", "png"):
        figure.savefig(
            args.paper / "figures" / f"language_experiment.{extension}", dpi=200
        )
    plt.close(figure)
    lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{OpenRouter language inputs: 6,912 paired eight-decision sessions per controller. Gold context reveals activity only. All rows allow clarification except the last.}",
        r"\label{tab:language}",
        r"\begin{tabular}{lrrr}",
        r"\toprule",
        r"Context input & Reward & Mismatch & Questions\\",
        r"\midrule",
    ]
    for condition, label in (
        ("gold_context", "Gold context"),
        ("no_text", "No text"),
        ("point_label", r"Forced label (98\%)"),
        ("calibrated_probabilities", "LLM probabilities"),
        ("calibrated_no_questions", "LLM probabilities, no questions"),
    ):
        values = main_results["8"]["all"]["conditions"][condition]
        lines.append(
            f"{label} & ${values['discounted_reward']['mean']:.3f}$ & {100 * values['mean_mismatch']['mean']:.2f}\\% & {values['clarifications']['mean']:.3f}"
            + r"\\"
        )
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    (args.paper / "language_table.tex").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
