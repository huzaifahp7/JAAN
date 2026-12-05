"""Create the paper's vector figures directly from completed experiment results."""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def load(path):
    return json.loads(path.read_text())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=Path("results/final"))
    parser.add_argument("--output", type=Path, default=Path("paper/figures"))
    args = parser.parse_args()
    assert load(args.results / "completion.json")["status"] == "complete"
    sweep = load(args.results / "sweep.json")
    primary = load(args.results / "primary.json")
    selected = f"rollout_{load(args.results / 'selection.json')['depth']}"
    args.output.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "pdf.fonttype": 42,
            "svg.fonttype": "none",
        }
    )
    fig, axes = plt.subplots(
        1, 2, figsize=(7.2, 2.65), sharey=True, layout="constrained"
    )
    for ax, noise, title in zip(
        axes,
        ("default", "high_noise"),
        ("Default observations", "Noisier observations"),
    ):
        for policy, label, color, marker, style in (
            ("no_questions_full_session", "No questions", "#6b7280", "s", "--"),
            (selected, "Selective clarification", "#1769aa", "o", "-"),
        ):
            results = [
                primary
                if noise == "default" and steps == 8
                else sweep[f"{noise}_{steps}"]
                for steps in (8, 16, 32)
            ]
            entries = [
                result["policies"][policy]["mean_mismatch"] for result in results
            ]
            means = np.array([item["mean"] for item in entries]) * 100
            bounds = np.array([item["ci95"] for item in entries]) * 100
            ax.errorbar(
                [8, 16, 32],
                means,
                yerr=[means - bounds[:, 0], bounds[:, 1] - means],
                label=label,
                color=color,
                marker=marker,
                linestyle=style,
                capsize=3,
            )
        ax.set_title(title, fontsize=11)
        ax.set_xlabel("Decisions per stable session")
        ax.set_xticks([8, 16, 32])
        ax.set_ylim(0, 32)
        ax.grid(axis="y", color="#e5e7eb")
        ax.set_axisbelow(True)
    axes[0].set_ylabel("Device mismatch (%)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncol=2, frameon=False)
    for extension in ("pdf", "png", "svg"):
        fig.savefig(args.output / f"session_length.{extension}", dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    main()
