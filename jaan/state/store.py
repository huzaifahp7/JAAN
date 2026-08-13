"""Storage for JAAN's current state: a single JSON file, read and rewritten whole.

State is small and always fully loaded, unlike memory (append-only, searched).
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from jaan.brain.schemas import DEFAULT_MODE, MODES, JaanState, utc_now_iso

# Fields that live on JaanState itself; anything else goes to `scratchpad`.
TOP_LEVEL_KEYS = {"current_mode", "user_name", "active_project"}


class UnknownMode(ValueError):
    """Rejected a mode that does not exist. Carries the valid ones."""

    def __init__(self, value: str):
        self.value = value
        super().__init__(f"unknown mode {value!r}; expected one of {', '.join(MODES)}")


class StateStore:
    def __init__(self, path: str | Path = "data/state.json"):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def load(self) -> JaanState:
        if not self.path.exists():
            state = JaanState()
            self.save(state)
            return state

        raw = json.loads(self.path.read_text(encoding="utf-8"))
        state = JaanState.model_validate(raw)

        # Repair rather than refuse. A state file written before the mode list
        # existed, or hand-edited, must not stop JAAN booting -- on a Pi with no
        # screen, refusing to start is the worst possible failure.
        if state.current_mode not in MODES:
            state.current_mode = DEFAULT_MODE
            self.save(state)

        return state

    def save(self, state: JaanState) -> None:
        state.last_updated = utc_now_iso()
        self.path.write_text(
            json.dumps(state.model_dump(), indent=2),
            encoding="utf-8",
        )

    def set_value(self, key: str, value: Any) -> JaanState:
        state = self.load()

        # Strict on write, lenient on read. A bad mode is a routing mistake and
        # must not be persisted; both routers funnel through here.
        if key == "current_mode" and value not in MODES:
            raise UnknownMode(str(value))

        if key in TOP_LEVEL_KEYS:
            setattr(state, key, value)
        else:
            state.scratchpad[key] = value

        self.save(state)
        return state

    def get_value(self, key: str) -> Any:
        state = self.load()

        if key in TOP_LEVEL_KEYS:
            return getattr(state, key)

        return state.scratchpad.get(key)
