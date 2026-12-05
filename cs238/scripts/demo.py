"""Print the planner's decisions in one reproducible three-session example."""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from jaan_pomdp.data import load_preferences
from jaan_pomdp.model import Config, PreferencePOMDP
from jaan_pomdp.planning import SessionPolicy
from jaan_pomdp.simulation import make_chain, run_chain


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--chain", type=int, default=0)
    args = parser.parse_args()
    model = PreferencePOMDP(load_preferences(), Config())
    scenarios = make_chain(model, 20261205, 9102, args.chain, 3)
    rows, traces = run_chain(
        model,
        model,
        scenarios,
        "rollout_1",
        args.chain,
        "demo",
        trace=True,
        policy_factory=SessionPolicy,
    )
    for row in rows:
        print(f"\nSession {row['session'] + 1}")
        for event in traces:
            if event["session"] != row["session"]:
                continue
            answer = (
                f", answer={event['answer']}" if event["answer"] is not None else ""
            )
            print(
                f"  {event['step'] + 1}: {event['action']}{answer} -> {event['devices_after']}"
            )
        print(
            f"  Reward: {row['discounted_reward']:.3f}, mismatch: {row['mean_mismatch']:.1%}"
        )


if __name__ == "__main__":
    main()
