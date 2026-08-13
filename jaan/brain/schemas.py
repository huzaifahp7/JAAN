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
    UNKNOWN = "unknown"


# The only modes that exist. Anything else is a mis-parse, not a new mode:
# without this list, "lets switch modes" wrote current_mode="switch" and
# state.get faithfully reported it back. Add a mode here and both routers, the
# store, and the prompt pick it up.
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
    # Which router decided: "rules", "llm", or "llm_failed". Needed to compare a
    # behavior route against a later hindsight route; defaulted so older logs
    # still validate.
    source: str = "rules"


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