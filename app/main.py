"""Entrypoint for the JAAN application.

v0.1 is a terminal REPL; there is no server yet. Run it with either:
    python -m app.main
    python scripts/run_cli.py
"""
from __future__ import annotations

from app.config import DATA_DIR
from jaan.brain.responder import JaanRuntime


def build_runtime() -> JaanRuntime:
    return JaanRuntime(data_dir=DATA_DIR)


def run_repl(jaan: JaanRuntime) -> None:
    print("JAAN v0.1 is awake.")
    print(f"Data dir: {DATA_DIR}")
    print("Type 'exit' or 'quit' to stop.")

    while True:
        try:
            text = input("\nYou: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nJAAN: Shutting down.")
            break

        if text.lower() in {"exit", "quit"}:
            print("JAAN: Shutting down.")
            break

        if not text:
            continue

        print(f"JAAN: {jaan.handle_text(text)}")


def main() -> None:
    run_repl(build_runtime())


if __name__ == "__main__":
    main()
