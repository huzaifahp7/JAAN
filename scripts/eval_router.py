"""Measure the router against real phrasings: rules alone vs rules plus model.

The question this answers is not "does the model work" but "does adding it route
JAAN better than rules alone, on things actually said to it". Run it after any
prompt or model change; the number is the only reason to keep a change.

    python scripts/eval_router.py
    JAAN_LLM_MODEL=qwen3:0.6b python scripts/eval_router.py
    python scripts/eval_router.py --log data/logs/interactions.jsonl

Cases come from data/eval/router_cases.json. --log additionally replays a live
interaction log, which has no labels, so it reports only what changed.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.config import LLM_HOST, LLM_MODEL, LLM_TIMEOUT, ROOT  # noqa: E402
from jaan.brain.llm import OllamaBackend  # noqa: E402
from jaan.brain.llm_router import route  # noqa: E402
from jaan.brain.router import route_command  # noqa: E402
from jaan.memory.events import EventLog  # noqa: E402

CASES_PATH = ROOT / "data" / "eval" / "router_cases.json"


def load_cases() -> list[dict]:
    return json.loads(CASES_PATH.read_text(encoding="utf-8"))["cases"]


def evaluate(cases: list[dict], backend) -> None:
    print(f"{'input':50} {'expected':14} {'rules':14} {'+model':14}")
    print("-" * 96)

    rules_ok = model_ok = 0
    fixed: list[str] = []
    broke: list[str] = []
    elapsed = 0.0

    for case in cases:
        text = case["text"]
        want = case["expected_tool"]

        ruled = route_command(text).tool_name

        start = time.perf_counter()
        modelled = route(text, backend).tool_name
        elapsed += time.perf_counter() - start

        r_hit, m_hit = ruled == want, modelled == want
        rules_ok += r_hit
        model_ok += m_hit

        if m_hit and not r_hit:
            fixed.append(text)
        if r_hit and not m_hit:
            broke.append(text)

        flag = "  <-- REGRESSION" if (r_hit and not m_hit) else ""
        mark = "*" if case.get("ambiguous") else " "
        print(
            f"{mark}{text[:49]:49} {str(want):14} "
            f"{('ok ' if r_hit else '   ') + str(ruled):14} "
            f"{('ok ' if m_hit else '   ') + str(modelled):14}{flag}"
        )

    n = len(cases)
    print("-" * 96)
    print(f"rules only    {rules_ok}/{n}  ({rules_ok / n:.0%})")
    print(f"rules + model {model_ok}/{n}  ({model_ok / n:.0%})   {elapsed / n:.2f}s per turn avg")
    print(f"\nfixed by the model ({len(fixed)}):")
    for t in fixed:
        print(f"  + {t}")
    if broke:
        print(f"\nREGRESSIONS ({len(broke)}):")
        for t in broke:
            print(f"  - {t}")
    print("\n* = labelled ambiguous; a miss there is a disagreement, not a bug.")


def replay_log(path: Path, backend) -> None:
    events = EventLog(path).list_events()
    if not events:
        print(f"\nNo events in {path}.")
        return

    print(f"\n=== replaying {len(events)} logged turns from {path} ===")
    changed = 0
    for event in events:
        before = event.route.tool_name
        after = route(event.user_text, backend).tool_name
        if before != after:
            changed += 1
            print(f"  {event.user_text[:46]:48} {str(before):14} -> {after}")
    print(f"{changed}/{len(events)} turns would route differently now.")


def main() -> None:
    backend = OllamaBackend(model=LLM_MODEL, host=LLM_HOST, timeout=LLM_TIMEOUT)
    print(f"backend: {backend.name}\n")

    if not backend.available():
        print(f"Model '{LLM_MODEL}' not available on {backend.host}.")
        print(f"Start the daemon, then:  ollama pull {LLM_MODEL}")
        return

    evaluate(load_cases(), backend)

    if "--log" in sys.argv:
        replay_log(Path(sys.argv[sys.argv.index("--log") + 1]), backend)


if __name__ == "__main__":
    main()
