"""Listen on the microphone and talk to JAAN out loud.

    JAAN_STT_BACKEND=whispercpp JAAN_LLM_BACKEND=ollama python scripts/listen.py

Say "Hey Jaan" followed by a command, or "Hey Jaan" alone and then the command.
Anything without the wake phrase is heard, ignored, and not written down.

macOS will ask for microphone permission the first time. Grant it to the
terminal app, not to python.

    --device N     use a specific input (see --list)
    --list         show input devices and exit
    --show-heard   print ignored transcripts too, for tuning the wake phrase
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.config import STT_BACKEND  # noqa: E402
from app.main import build_runtime  # noqa: E402
from jaan.audio.capture import MicCapture, MicUnavailable, resolve_input  # noqa: E402
from jaan.audio.tts import TTSUnavailable, make_tts, warmup  # noqa: E402


def list_devices() -> None:
    import sounddevice as sd

    for index, dev in enumerate(sd.query_devices()):
        if dev["max_input_channels"] > 0:
            print(f"  {index:2}  {dev['name']}  ({dev['max_input_channels']} ch)")


def input_name(device) -> str:
    import sounddevice as sd

    try:
        return sd.query_devices(device, kind="input")["name"]
    except Exception:
        return "unknown"


WIRELESS_HINTS = ("airpods", "bluetooth", "wireless", "buds", "headset")


def warn_if_wireless(device) -> None:
    name = input_name(device).lower()
    if any(hint in name for hint in WIRELESS_HINTS):
        print("  note: this is a wireless mic. It will drop on sleep, and macOS\n"
              "        downgrades it to a call-quality profile when recording.\n"
              "        Prefer the built-in mic:  --list  then  --device N")


def main() -> None:
    if "--list" in sys.argv:
        list_devices()
        return

    if "--device" in sys.argv:
        device = int(sys.argv[sys.argv.index("--device") + 1])
    else:
        device = resolve_input()
    show_heard = "--show-heard" in sys.argv

    if STT_BACKEND in {"stub", "none", "off"}:
        print("JAAN_STT_BACKEND is 'stub' -- no speech model, so nothing will be\n"
              "understood. Run with JAAN_STT_BACKEND=whispercpp.")
        return

    jaan = build_runtime()
    mic = MicCapture(device=device)

    print(f"STT: {jaan.stt.name}   TTS: {jaan.tts.name}")

    # Load the voice before listening, not on the first reply.
    try:
        elapsed = warmup(jaan.tts)
        if elapsed is not None:
            print(f"Loaded voice in {elapsed:.1f}s")
    except TTSUnavailable as exc:
        print(f"Voice unavailable, continuing silently: {exc}")
        jaan.tts = make_tts("null")
    print(f"Input: {input_name(device)}")
    warn_if_wireless(device)

    print("Measuring the room... stay quiet for a second.")
    try:
        threshold = mic.calibrate()
    except MicUnavailable as exc:
        print(f"\n{exc}")
        print("\nAvailable inputs:")
        list_devices()
        return

    print(f"Speech threshold: {threshold:.0f} RMS")
    print('Listening. Say "Hey Jaan ...".  Ctrl-C to stop.\n')

    try:
        was_open = False
        for wav in mic.utterances():
            # The session may have lapsed while nobody was talking; say so once,
            # before handling whatever was just said.
            if was_open and not jaan.wake.in_session:
                print("  --- conversation ended (silence) ---\n")
                was_open = False

            heard = jaan.stt.transcribe(wav)
            reply = jaan.handle_audio(wav)

            if reply is None:
                if show_heard:
                    print(f"  (ignored) {heard!r}")
                continue

            was_open = jaan.wake.in_session
            print(f"You:  {heard}")
            print(f"JAAN: {reply}")

            if jaan.say(reply):
                # JAAN's own voice was recorded while it played. Drop it, or the
                # next turn transcribes JAAN and -- mid-conversation, where no
                # wake phrase is needed -- acts on what it just said itself.
                dropped = mic.flush()
                if show_heard and dropped:
                    print(f"      [dropped {dropped / 16000:.1f}s of own speech]")

            print(f"      [listening {jaan.wake.seconds_left():.0f}s more]\n")
    except MicUnavailable as exc:
        print(f"\n{exc}")
    except KeyboardInterrupt:
        print("\nStopped listening.")


if __name__ == "__main__":
    main()
