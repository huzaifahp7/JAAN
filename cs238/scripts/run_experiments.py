"""Run a quick check, or reproduce the paper with --full."""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from jaan_pomdp.experiments import run_experiments


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--full",
        action="store_true",
        help="Use the paper's validation and test sample sizes",
    )
    args = parser.parse_args()
    run_experiments(args.output, full=args.full)


if __name__ == "__main__":
    main()
