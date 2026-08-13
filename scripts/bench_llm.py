"""Measure routing latency on whatever board this runs on.

Generation is memory-bandwidth-bound, so it differs a lot between a laptop and a
Pi. Run this on the Pi before deciding how much routing the model does.

    python scripts/bench_llm.py
    JAAN_LLM_MODEL=qwen3:0.6b python scripts/bench_llm.py

BENCH_PROMPTS below are the measurement inputs -- the utterances fed to the model
to time it. They are not fallbacks and nothing degrades to them. They span the
routing space on purpose: latency tracks input and output length, and a set of
only short commands would report a number JAAN never actually sees. Every case
here is one the rules currently miss, so the run doubles as a quality smoke test.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.config import LLM_HOST, LLM_MODEL, LLM_TIMEOUT  # noqa: E402
from jaan.brain.llm import LLMUnavailable, OllamaBackend  # noqa: E402
from jaan.brain.llm_router import ROUTE_SCHEMA, SYSTEM_PROMPT, parse_route  # noqa: E402

BENCH_PROMPTS = [
    # state_write, phrased the way it actually gets typed
    ("lets enter focus mode", "state.set"),
    ("let go back to default mode", "state.set"),
    ("exit focus", "state.set"),
    ("done studying for tonight", "state.set"),
    # state_read
    ("what mode are we in", "state.get"),
    # memory_write, from a statement rather than a "remember that" prefix
    ("the desk lamp is too bright for studying", "memory.add"),
    ("I study best with the lamp dim and the door shut", "memory.add"),
    # memory_read, without the literal word "remember"
    ("what did I say about the lamp earlier", "memory.search"),
    ("how do I usually set up for a study session", "memory.search"),
    # chat, must NOT be forced into a tool
    ("hello, how are you", None),
    # long input: prefill dominates here, which is what scales badly on a Pi
    (
        "so tonight I want to get through the whole thermodynamics chapter, "
        "and last time the room was set up wrong and I could not concentrate, "
        "the lamp was on full and the door was open the entire time",
        "memory.add",
    ),
]


def main() -> None:
    backend = OllamaBackend(model=LLM_MODEL, host=LLM_HOST, timeout=LLM_TIMEOUT)
    print(f"backend: {backend.name}   host: {backend.host}")

    if not backend.available():
        print(f"\nModel '{LLM_MODEL}' not available on {backend.host}.")
        print(f"Start the daemon, then:  ollama pull {LLM_MODEL}")
        return

    print(f"\n{'prompt':46} {'total':>7} {'prefill':>10} {'gen':>10}  routed")
    print("-" * 92)

    totals, correct = [], 0
    for prompt, expected_tool in BENCH_PROMPTS:
        try:
            raw = backend.generate(SYSTEM_PROMPT, prompt, schema=ROUTE_SCHEMA)
        except LLMUnavailable as exc:
            print(f"{prompt[:46]:46} FAILED: {exc}")
            continue

        s = backend.last_stats
        totals.append(s["total_s"])

        route = parse_route(raw)
        got = route.tool_name if route else "<unparseable>"
        hit = got == expected_tool
        correct += hit

        print(
            f"{prompt[:46]:46} {s['total_s']:6.2f}s "
            f"{s['prompt_tok_s']:7.1f} t/s {s['output_tok_s']:7.1f} t/s  "
            f"{'ok ' if hit else '-> '}{got}"
        )

    if totals:
        ordered = sorted(totals)
        print("-" * 92)
        print(f"median {ordered[len(ordered) // 2]:.2f}s   slowest {ordered[-1]:.2f}s")
        print(f"routed as expected: {correct}/{len(BENCH_PROMPTS)}")
        print("\nFirst call includes model load; the rest are warm.")


if __name__ == "__main__":
    main()
