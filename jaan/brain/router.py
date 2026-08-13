"""Routes an incoming request to the right intent, tool, or handler.

v0.1 is deliberately rule-based: no LLM, no embeddings. Every decision here is
deterministic and greppable, so a wrong route can be traced to one branch.
"""
from __future__ import annotations

import re

from jaan.brain.schemas import Intent, RouteResult

# Longest prefix first, otherwise "remember " would swallow "remember that ".
MEMORY_WRITE_PREFIXES = (
    "remember that ",
    "remember ",
    "note that ",
    "save that ",
)

MEMORY_READ_PHRASES = (
    "what do you remember",
    "do you remember",
    "recall",
    "what did i tell you",
)

MODE_WRITE_RE = re.compile(r"\b(?:set|change) mode to ([a-z0-9_\- ]+)")


def normalize(text: str) -> str:
    return text.lower().strip()


def route_command(text: str) -> RouteResult:
    raw = text.strip()
    t = normalize(text)

    # --- memory write -----------------------------------------------------
    for prefix in MEMORY_WRITE_PREFIXES:
        # Bare "remember" / "remember that" with nothing after it. Checked
        # separately because `t` is stripped, so it can never match a prefix
        # that ends in a space.
        if t == prefix.strip():
            return RouteResult(
                intent=Intent.MEMORY_WRITE,
                confidence=0.8,
                needs_clarification=True,
                clarification_question="What should I remember?",
                reasoning="User requested memory write but gave no content.",
            )

        if t.startswith(prefix):
            # Slice `raw`, not `text`: `t` is stripped, so offsets only line up
            # with the stripped original.
            memory_text = raw[len(prefix):].strip()

            return RouteResult(
                intent=Intent.MEMORY_WRITE,
                confidence=0.95,
                tool_name="memory.add",
                args={"text": memory_text},
                reasoning=f"Matched memory-write prefix {prefix!r}.",
            )

    # --- memory read ------------------------------------------------------
    if any(phrase in t for phrase in MEMORY_READ_PHRASES):
        return RouteResult(
            intent=Intent.MEMORY_READ,
            confidence=0.9,
            tool_name="memory.search",
            args={"query": raw},
            reasoning="Matched memory-retrieval phrase.",
        )

    # --- state write: "set mode to focus" ---------------------------------
    mode_match = MODE_WRITE_RE.search(t)
    if mode_match:
        return RouteResult(
            intent=Intent.STATE_WRITE,
            confidence=0.9,
            tool_name="state.set",
            args={"key": "current_mode", "value": mode_match.group(1).strip()},
            reasoning="Matched mode-update command.",
        )

    # --- state write: bare mode phrases -----------------------------------
    if t in {"start focus mode", "focus mode", "start work mode"}:
        return RouteResult(
            intent=Intent.STATE_WRITE,
            confidence=0.75,
            tool_name="state.set",
            args={"key": "current_mode", "value": "focus"},
            reasoning="Mapped bare focus command to current_mode=focus.",
        )

    # --- state read -------------------------------------------------------
    if "what mode" in t or "current mode" in t:
        return RouteResult(
            intent=Intent.STATE_READ,
            confidence=0.9,
            tool_name="state.get",
            args={"key": "current_mode"},
            reasoning="Matched mode-read command.",
        )

    # --- fallback ---------------------------------------------------------
    return RouteResult(
        intent=Intent.CHAT,
        confidence=0.45,
        tool_name=None,
        args={"text": raw},
        reasoning="No rule matched; falling back to chat placeholder.",
    )
