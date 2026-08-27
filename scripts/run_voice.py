"""Run recorded audio through the full voice path: transcribe, wake, route, act.

    JAAN_STT_BACKEND=whispercpp JAAN_LLM_BACKEND=ollama \\
      python scripts/run_voice.py data/audio_bench/*.wav

Input is WAV files rather than a live microphone, because the two are the same
thing to everything downstream. A WAV is just a header plus raw 16-bit samples
at 16 kHz mono -- precisely what a microphone produces -- so a recording
exercises the identical path, reproducibly and with no hardware. Live capture
chunks the same samples; it does not change anything below this script.

Utterances without the wake phrase print nothing and are not logged: with an
open microphone, that log would be a recording of the room.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.config import STT_BACKEND  # noqa: E402
from app.main import build_runtime  # noqa: E402
from jaan.audio.stt import AudioFormatError, describe_wav  # noqa: E402


def main() -> None:
    paths = [Path(a) for a in sys.argv[1:] if not a.startswith("-")]
    if not paths:
        print(__doc__)
        return

    jaan = build_runtime()
    print(f"STT: {jaan.stt.name}   wake: {jaan.wake.detector.name}\n")

    if STT_BACKEND in {"stub", "none", "off"}:
        print("JAAN_STT_BACKEND is 'stub' -- no model loaded, so every file\n"
              "returns a placeholder. Set JAAN_STT_BACKEND=whispercpp.\n")

    for path in paths:
        try:
            info = describe_wav(path)
        except Exception as exc:
            print(f"  {path.name}: unreadable ({exc})\n")
            continue

        print(f"  {path.name}  [{info['seconds']:.2f}s]")

        try:
            heard = jaan.stt.transcribe(path)
        except AudioFormatError as exc:
            print(f"  format: {exc}\n")
            continue

        # Re-run through the gate for display. handle_audio does this itself,
        # here we want to show what was heard as well as what JAAN did.
        reply = jaan.handle_audio(path)

        print(f"  heard: {heard!r}")
        print(f"  JAAN:  {reply if reply is not None else '(not addressed to me)'}\n")


if __name__ == "__main__":
    main()
