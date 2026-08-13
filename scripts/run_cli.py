"""Dev script: run JAAN interactively from the terminal.

A thin launcher so `python scripts/run_cli.py` works from a fresh clone without
`pip install -e .` first. The REPL itself lives in app/main.py.
"""
from __future__ import annotations

import sys
from pathlib import Path

# Running a script puts scripts/ on sys.path, not the repo root. Fix that first.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.main import main  # noqa: E402  (import must follow the sys.path fix)

if __name__ == "__main__":
    main()
