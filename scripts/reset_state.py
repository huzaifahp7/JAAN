"""Dev script: wipe JAAN's local state (memory, state, logs) back to a clean slate.

Destructive. Prompts before deleting unless you pass --yes.
    python scripts/reset_state.py
    python scripts/reset_state.py --yes
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.config import INTERACTIONS_PATH, MEMORY_PATH, STATE_PATH  # noqa: E402


def main() -> None:
    targets = [MEMORY_PATH, STATE_PATH, INTERACTIONS_PATH]
    existing = [p for p in targets if p.exists()]

    if not existing:
        print("Nothing to reset; JAAN has no local state yet.")
        return

    print("This will delete:")
    for path in existing:
        print(f"  {path}")

    if "--yes" not in sys.argv:
        if input("Proceed? [y/N] ").strip().lower() not in {"y", "yes"}:
            print("Aborted.")
            return

    for path in existing:
        path.unlink()
        print(f"Deleted {path}")


if __name__ == "__main__":
    main()
