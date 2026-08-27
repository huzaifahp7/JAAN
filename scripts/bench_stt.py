"""Measure speech recognition on the phrases JAAN actually has to hear.

Two numbers matter, and they trade against each other:

  accuracy  did the command survive transcription intact, and did the wake
            phrase register at all
  RTF       real-time factor -- seconds of compute per second of audio. Under
            1.0 is faster than real time. This is the number that decides which
            model fits on a Pi, and it is the one that changes most between a
            laptop and a Pi, because decoding is memory-bandwidth-bound.

Test audio is synthesised with macOS `say`, so the set is reproducible and
needs no microphone. Synthetic speech is cleaner than a real room -- treat these
numbers as an upper bound, and re-run against recorded samples on the Pi.

    python scripts/bench_stt.py
    python scripts/bench_stt.py --models tiny.en base.en small.en
"""
from __future__ import annotations

import shutil
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.config import ROOT
from jaan.audio.stt import (
    STTUnavailable,
    WhisperCppBackend,
    describe_wav,
    vocabulary_prompt,
)
from jaan.audio.wake import WakeGate
from jaan.tools.devices import DeviceRegistry

AUDIO_DIR = ROOT / "data" / "audio_bench"

PHRASES = [
    ("Hey Jaan, turn on the desk led", "turn on the desk led"),
    ("Hey Jaan, turn off the wall led", "turn off the wall led"),
    ("Hey Jaan, set the room fan to 2", "set the room fan to 2"),
    ("Hey Jaan, turn the bathroom fan up", "turn the bathroom fan up"),
    ("Hey Jaan, what's the room like right now", "what's the room like right now"),
    ("Hey Jaan, is the desk led on", "is the desk led on"),
    ("Hey Jaan, let's enter focus mode", "let's enter focus mode"),
    ("Hey Jaan, what mode are we in", "what mode are we in"),
    ("Hey Jaan, I like the room fan low when I study",
     "I like the room fan low when I study"),
    ("Hey Jaan, what did I say about the fan earlier",
     "what did I say about the fan earlier"),
]

# Must NOT wake JAAN. The middle one is the whole reason the phrase is two words.
NEGATIVES = [
    "turn on the desk led",
    "I was talking to Jan about the fan yesterday",
    "the weather today is fine",
]


def synthesize(text: str, path: Path) -> bool:
    """Render text to a 16 kHz mono WAV with macOS `say`."""
    if path.exists():
        return True

    if shutil.which("say") is None:
        return False

    path.parent.mkdir(parents=True, exist_ok=True)
    done = subprocess.run(
        ["say", "-o", str(path), "--data-format=LEI16@16000", "--channels=1", text],
        capture_output=True,
        text=True,
    )
    return done.returncode == 0


def normalize(text: str) -> str:
    keep = "".join(c for c in text.lower() if c.isalnum() or c.isspace())
    return " ".join(keep.split())


def run_model(model_name: str, prompt: str) -> None:
    model_path = ROOT / "models" / f"ggml-{model_name}.bin"
    backend = WhisperCppBackend(model_path, prompt=prompt)

    print(f"\n{'=' * 96}\n{backend.name}\n{'=' * 96}")
    if not backend.available():
        print(f"  missing: {model_path}")
        print(f"  curl -L -o {model_path} https://huggingface.co/ggerganov/"
              f"whisper.cpp/resolve/main/ggml-{model_name}.bin")
        return

    print(f"{'spoken':46} {'RTF':>6} {'wake':>5}  command")
    print("-" * 96)

    exact = woke = 0
    rtfs = []

    for spoken, expected in PHRASES:
        wav = AUDIO_DIR / f"{normalize(spoken).replace(' ', '_')[:60]}.wav"
        if not synthesize(spoken, wav):
            print(f"{spoken[:46]:46}  (could not synthesise; macOS `say` required)")
            continue

        seconds = describe_wav(wav)["seconds"]
        start = time.perf_counter()
        try:
            transcript = backend.transcribe(wav)
        except STTUnavailable as exc:
            print(f"{spoken[:46]:46}  FAILED: {exc}")
            continue
        rtf = (time.perf_counter() - start) / seconds
        rtfs.append(rtf)

        result = WakeGate().admit(transcript)
        woke += result.triggered
        hit = normalize(result.command) == normalize(expected)
        exact += hit

        print(
            f"{spoken[:46]:46} {rtf:5.2f}x {'ok' if result.triggered else 'MISS':>5}  "
            f"{'ok' if hit else '-> ' + result.command}"
        )

    print("-" * 96)
    for text in NEGATIVES:
        wav = AUDIO_DIR / f"neg_{normalize(text).replace(' ', '_')[:56]}.wav"
        if not synthesize(text, wav):
            continue
        transcript = backend.transcribe(wav)
        fired = WakeGate().admit(transcript).triggered
        print(f"{'[must not wake] ' + text[:30]:46} "
              f"{'FALSE ACCEPT' if fired else 'correctly ignored'}")

    if rtfs:
        print("-" * 96)
        print(f"wake detected  {woke}/{len(PHRASES)}")
        print(f"command exact  {exact}/{len(PHRASES)}")
        print(f"RTF median {sorted(rtfs)[len(rtfs) // 2]:.2f}x   worst {max(rtfs):.2f}x"
              "   (<1.0 is faster than real time)")


def main() -> None:
    models = ["tiny.en", "base.en"]
    if "--models" in sys.argv:
        models = sys.argv[sys.argv.index("--models") + 1:]

    registry = DeviceRegistry(ROOT / "data" / "devices.json")
    prompt = vocabulary_prompt(
        device_names=[d.name for d in registry.list_devices()],
        modes=("default", "focus", "study"),
        wake_phrase="Hey Jaan",
    )
    print(f"vocabulary prompt: {prompt}")

    for model in models:
        run_model(model, prompt)


if __name__ == "__main__":
    main()
