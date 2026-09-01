"""Entrypoint for the JAAN application.

v0.1 is a terminal REPL; there is no server yet. Run it with either:
    python -m app.main
    python scripts/run_cli.py
"""
from __future__ import annotations

from app.config import (
    DATA_DIR,
    LLM_BACKEND,
    LLM_HOST,
    LLM_MODEL,
    LLM_TIMEOUT,
    STT_BACKEND,
    STT_BINARY,
    STT_MODEL,
    STT_THREADS,
    TTS_BACKEND,
    TTS_DEVICE,
    TTS_RATE_WPM,
    TTS_VOICE,
    TTS_VOICE_PROMPT,
)
from jaan.audio.stt import make_stt, vocabulary_prompt
from jaan.audio.tts import make_tts
from jaan.audio.wake import WAKE_PHRASE
from jaan.brain.llm import make_backend
from jaan.brain.responder import JaanRuntime
from jaan.brain.schemas import MODES


def build_runtime() -> JaanRuntime:
    backend = make_backend(
        kind=LLM_BACKEND,
        model=LLM_MODEL,
        host=LLM_HOST,
        timeout=LLM_TIMEOUT,
    )
    runtime = JaanRuntime(data_dir=DATA_DIR, backend=backend)

    # Prime the transcriber with the live device vocabulary. Without it, base.en
    # hears "desk led" as "desk lead" and the device id never matches.
    runtime.stt = make_stt(
        kind=STT_BACKEND,
        model=STT_MODEL,
        binary=STT_BINARY,
        threads=STT_THREADS,
        prompt=vocabulary_prompt(
            device_names=[d.name for d in runtime.devices.list_devices()],
            modes=MODES,
            wake_phrase=WAKE_PHRASE,
        ),
    )
    runtime.tts = make_tts(
        kind=TTS_BACKEND,
        voice=TTS_VOICE,
        rate_wpm=TTS_RATE_WPM,
        voice_prompt=TTS_VOICE_PROMPT or None,
        device=TTS_DEVICE,
    )
    return runtime


def run_repl(jaan: JaanRuntime) -> None:
    print("JAAN v0.2 is awake.")
    print(f"Data dir: {DATA_DIR}")
    print(f"Router:   rules -> {jaan.backend.name if jaan.backend else 'rules only'}")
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
