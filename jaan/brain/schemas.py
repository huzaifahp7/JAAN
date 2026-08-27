"""Shared data models for brain I/O — requests, routing decisions, and responses."""
from __future__ import annotations
from datetime import datetime, timezone
from enum import Enum
from typing import Any, Dict, List, Optional
from uuid import uuid4

from pydantic import BaseModel, Field


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()

class Intent(str, Enum):
    CHAT = "chat"
    MEMORY_WRITE = "memory_write"
    MEMORY_READ = "memory_read"
    STATE_READ = "state_read"
    STATE_WRITE = "state_write"
    DEVICE_READ = "device_read"
    DEVICE_WRITE = "device_write"
    UNKNOWN = "unknown"


MODES = ("default", "focus", "study")
DEFAULT_MODE = "default"


class RouteResult(BaseModel):
    intent: Intent
    confidence: float = Field(ge=0.0, le=1.0)
    tool_name: Optional[str] = None
    args: Dict[str, Any] = Field(default_factory=dict)
    needs_clarification: bool = False
    clarification_question: Optional[str] = None
    reasoning: Optional[str] = None
    source: str = "rules"


class DeviceKind(str, Enum):
    LED = "led"
    FAN = "fan"


class Device(BaseModel):
    """One controllable thing, and where it currently sits on its own scale.

    Every device is a scalar between min_value and max_value: an LED is 0-1, a
    fan 0-3, a future thermostat 16-30. Keeping them all on one shape means the
    set of current values is already a vector -- which is what the RL state will
    be built from, without reshaping anything later.
    """

    id: str
    name: str
    kind: DeviceKind
    room: str = "study"
    value: int = 0
    min_value: int = 0
    max_value: int = 1
    unit: str = ""

    updated_at: str = Field(default_factory=utc_now_iso)

    def clamped(self, value: int) -> int:
        return max(self.min_value, min(self.max_value, value))

    def in_range(self, value: int) -> bool:
        return self.min_value <= value <= self.max_value

    def describe(self) -> str:
        """How JAAN says the current setting out loud."""
        if self.kind is DeviceKind.LED:
            return f"{self.name} is {'on' if self.value else 'off'}"
        return f"{self.name} is at {self.value} of {self.max_value}"


class MemorySource(str, Enum):
    USER_EXPLICIT = "user_explicit"
    PRE_ACTION_FEEDBACK = "pre_action_feedback"
    POST_ACTION_FEEDBACK = "post_action_feedback"
    SYSTEM_INFERRED = "system_inferred"


class MemoryNote(BaseModel):
    id: str = Field(default_factory=lambda: str(uuid4()))
    text: str
    tags: List[str] = Field(default_factory=list)
    source: MemorySource = MemorySource.USER_EXPLICIT
    confidence: float = Field(default=1.0, ge=0.0, le=1.0)
    created_at: str = Field(default_factory=utc_now_iso)
    updated_at: str = Field(default_factory=utc_now_iso)


class JaanState(BaseModel):
    current_mode: str = "default"
    user_name: str = "Huzaifa"
    active_project: str = "JAAN"
    last_updated: str = Field(default_factory=utc_now_iso)
    scratchpad: Dict[str, Any] = Field(default_factory=dict)


class InteractionLog(BaseModel):
    id: str = Field(default_factory=lambda: str(uuid4()))
    timestamp: str = Field(default_factory=utc_now_iso)
    user_text: str
    route: RouteResult
    response: str
    memory_ids_used: List[str] = Field(default_factory=list)
    feedback: Optional[str] = None