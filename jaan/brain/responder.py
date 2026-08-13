"""Turns routing results and tool output into JAAN's final reply.

`JaanRuntime` is the whole v0.1 loop: route -> act -> respond -> log. It calls
the stores directly; there is no tool-registry indirection yet (see
`jaan/tools/base.py`, still a placeholder) because with four tools it would only
make failures harder to trace.
"""
from __future__ import annotations

from pathlib import Path
from typing import List

from jaan.brain.router import route_command
from jaan.brain.schemas import MemorySource, RouteResult
from jaan.memory.events import EventLog
from jaan.memory.store import MemoryStore
from jaan.state.store import StateStore


class JaanRuntime:
    def __init__(
        self,
        data_dir: str | Path = "data",
        memory_store: MemoryStore | None = None,
        state_store: StateStore | None = None,
        event_log: EventLog | None = None,
    ):
        data_dir = Path(data_dir)
        self.memory = memory_store or MemoryStore(data_dir / "memory" / "memories.jsonl")
        self.state = state_store or StateStore(data_dir / "state.json")
        self.events = event_log or EventLog(data_dir / "logs" / "interactions.jsonl")

    def handle_text(self, text: str) -> str:
        route = route_command(text)

        response, memory_ids = self._act(route)
        self.events.record(text, route, response, memory_ids_used=memory_ids)

        return response

    def _act(self, route: RouteResult) -> tuple[str, List[str]]:
        """Run the routed tool. Returns (response text, memory ids consulted)."""
        if route.needs_clarification:
            return route.clarification_question or "Can you clarify?", []

        if route.tool_name == "memory.add":
            note = self.memory.add_note(
                text=route.args["text"],
                source=MemorySource.USER_EXPLICIT,
            )
            return f"Got it. I'll remember: {note.text}", [note.id]

        if route.tool_name == "memory.search":
            notes = self.memory.search(route.args["query"])
            if not notes:
                return "I do not remember anything clearly related to that yet.", []

            listed = "\n".join(f"- {note.text}" for note in notes)
            return f"Here is what I remember:\n{listed}", [note.id for note in notes]

        if route.tool_name == "state.set":
            key, value = route.args["key"], route.args["value"]
            self.state.set_value(key, value)
            return f"Done. I set {key} to {value}.", []

        if route.tool_name == "state.get":
            key = route.args["key"]
            return f"{key} is currently: {self.state.get_value(key)}", []

        if route.tool_name is not None:
            # A rule named a tool nobody implements. Loud, not silent.
            return f"I routed that to '{route.tool_name}', but that tool is not wired up yet.", []

        return "I heard you. The general chat module is not connected yet.", []
