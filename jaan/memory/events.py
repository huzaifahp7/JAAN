"""Event log: the append-only record of things JAAN did and observed.

One JSON line per turn. This is the trajectory data that feedback/RL will train
on later, so nothing here is ever mutated or deleted in normal operation.
"""
from __future__ import annotations

from pathlib import Path
from typing import List

from jaan.brain.schemas import InteractionLog, RouteResult


class EventLog:
    def __init__(self, path: str | Path = "data/logs/interactions.jsonl"):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def record(
        self,
        user_text: str,
        route: RouteResult,
        response: str,
        memory_ids_used: List[str] | None = None,
    ) -> InteractionLog:
        entry = InteractionLog(
            user_text=user_text,
            route=route,
            response=response,
            memory_ids_used=memory_ids_used or [],
        )

        with self.path.open("a", encoding="utf-8") as f:
            f.write(entry.model_dump_json() + "\n")

        return entry

    def list_events(self) -> List[InteractionLog]:
        if not self.path.exists():
            return []

        entries: List[InteractionLog] = []
        with self.path.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    entries.append(InteractionLog.model_validate_json(line))

        return entries
