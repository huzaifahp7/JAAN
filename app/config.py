"""Runtime configuration: resolves where JAAN's data lives.

Nothing here is hardcoded to one machine. Paths are built with `pathlib` (so the
separator is right on any OS) and anchored either to an env var, to the repo
itself, or to the platform's user-data directory. The same checkout runs from a
laptop, a Raspberry Pi, or a systemd service without edits.

Resolution order for the data directory:
  1. $JAAN_DATA_DIR              explicit override; wins everywhere
  2. <repo>/data                 dev checkout, when that directory exists
  3. platform user-data dir      installed/deployed, e.g. read-only app dir

Note: this module targets CPython (Pi, laptop, server). A microcontroller like
an ESP32 runs MicroPython, which has neither `pathlib` nor `pydantic`; it talks
to JAAN core over the wire rather than importing it. See docs/architecture.md.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

APP_NAME = "jaan"

# app/config.py -> app/ -> repo root
ROOT = Path(__file__).resolve().parent.parent


def user_data_dir() -> Path:
    """Per-user writable data directory for the current platform."""
    if sys.platform == "darwin":
        return Path.home() / "Library" / "Application Support" / APP_NAME
    if sys.platform == "win32":
        base = os.getenv("LOCALAPPDATA") or Path.home() / "AppData" / "Local"
        return Path(base) / APP_NAME
    # Linux, including Raspberry Pi OS
    base = os.getenv("XDG_DATA_HOME") or Path.home() / ".local" / "share"
    return Path(base) / APP_NAME


def resolve_data_dir() -> Path:
    env = os.getenv("JAAN_DATA_DIR")
    if env:
        return Path(env).expanduser().resolve()

    repo_data = ROOT / "data"
    if repo_data.is_dir():
        return repo_data

    return user_data_dir()


DATA_DIR = resolve_data_dir()

MEMORY_PATH = DATA_DIR / "memory" / "memories.jsonl"
STATE_PATH = DATA_DIR / "state.json"
INTERACTIONS_PATH = DATA_DIR / "logs" / "interactions.jsonl"

# All local. LLM_HOST is a daemon on this machine reading open weights off local
# disk; there is no remote API anywhere in JAAN. Swapping models is LLM_MODEL.
#
#   LLM_BACKEND=stub    rules only, no model needed (default)
#   LLM_BACKEND=ollama  local ollama daemon
LLM_BACKEND = os.getenv("JAAN_LLM_BACKEND", "stub")
LLM_MODEL = os.getenv("JAAN_LLM_MODEL", "qwen3:1.7b")
LLM_HOST = os.getenv("JAAN_LLM_HOST", "http://localhost:11434")
LLM_TIMEOUT = float(os.getenv("JAAN_LLM_TIMEOUT", "60"))

# Local whisper.cpp binary reading local GGML weights. No network, no API.
#   JAAN_STT_BACKEND=stub is for no model and text only (default)
#   JAAN_STT_BACKEND=whispercpp is local whisper-cli
STT_BACKEND = os.getenv("JAAN_STT_BACKEND", "stub")
STT_MODEL = os.getenv("JAAN_STT_MODEL", str(ROOT / "models" / "ggml-base.en.bin"))
STT_BINARY = os.getenv("JAAN_STT_BINARY", "whisper-cli")
STT_THREADS = int(os.getenv("JAAN_STT_THREADS", "4"))
