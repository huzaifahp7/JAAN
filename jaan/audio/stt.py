"""Speech-to-text: turns captured audio into text, and nothing more.

STT sits strictly in front of the existing pipeline. A transcript is handed to
the same `handle_text` the keyboard uses, so the router, tools, memory, and logs
do not change and cannot tell the difference. That is the whole design: voice is
an input device, not a second code path to keep in sync.

Same seam as `LLMBackend` and `DeviceBackend` -- swapping models or engines is
one object. `WhisperCppBackend` shells out to a local binary reading local
weights, for the same reasons ollama won the LLM slot: nothing to compile on
ARM, no Python dependency, and no network.
"""
from __future__ import annotations

import shutil
import subprocess
import wave
from pathlib import Path
from typing import Iterable, List, Protocol

# What whisper.cpp requires. Feeding it anything else yields silence or garbage
# rather than an error, which is a miserable thing to debug -- so check first.
REQUIRED_RATE = 16_000
REQUIRED_CHANNELS = 1
REQUIRED_WIDTH = 2  # bytes per sample, i.e. 16-bit


class STTUnavailable(RuntimeError):
    """No transcript could be produced. Callers degrade, never crash."""


class AudioFormatError(ValueError):
    """The audio is not in the one format the engine accepts."""


class STTBackend(Protocol):
    name: str

    def transcribe(self, wav_path: str | Path) -> str:
        """Return the transcript of a 16 kHz mono 16-bit WAV file."""
        ...


def describe_wav(wav_path: str | Path) -> dict:
    """Read the WAV header. Stdlib only; no decoder involved."""
    with wave.open(str(wav_path), "rb") as handle:
        frames = handle.getnframes()
        rate = handle.getframerate()
        return {
            "rate": rate,
            "channels": handle.getnchannels(),
            "width": handle.getsampwidth(),
            "frames": frames,
            "seconds": frames / rate if rate else 0.0,
        }


def check_wav(wav_path: str | Path) -> dict:
    """Validate format up front, with an error that says how to fix it."""
    path = Path(wav_path)
    if not path.exists():
        raise AudioFormatError(f"no such audio file: {path}")

    try:
        info = describe_wav(path)
    except wave.Error as exc:
        raise AudioFormatError(f"{path.name} is not a readable WAV: {exc}") from exc

    problems = []
    if info["rate"] != REQUIRED_RATE:
        problems.append(f"{info['rate']} Hz (need {REQUIRED_RATE})")
    if info["channels"] != REQUIRED_CHANNELS:
        problems.append(f"{info['channels']} channels (need mono)")
    if info["width"] != REQUIRED_WIDTH:
        problems.append(f"{info['width'] * 8}-bit (need 16-bit)")

    if problems:
        raise AudioFormatError(f"{path.name}: " + ", ".join(problems))

    return info


class StubSTT:
    """No model. Returns queued transcripts, then a fixed one.

    Lets the voice path run end to end with nothing installed and no microphone,
    the same way StubBackend does for the LLM.
    """

    name = "stub"
    NO_MODEL_TRANSCRIPT = "(no speech model configured)"

    def __init__(self, transcripts: List[str] | None = None):
        self._transcripts = list(transcripts or [])
        self.calls: List[str] = []

    def transcribe(self, wav_path: str | Path) -> str:
        self.calls.append(str(wav_path))
        if self._transcripts:
            return self._transcripts.pop(0)
        return self.NO_MODEL_TRANSCRIPT


class WhisperCppBackend:
    """Local whisper.cpp binary over subprocess. No network, no Python deps."""

    def __init__(
        self,
        model_path: str | Path,
        binary: str = "whisper-cli",
        threads: int = 4,
        language: str = "en",
        timeout: float = 120.0,
        prompt: str = "",
    ):
        self.model_path = Path(model_path)
        self.binary = binary
        self.threads = threads
        self.language = language
        self.timeout = timeout
        # Domain vocabulary, primed into the decoder. Measured effect on
        # base.en: "Hey Jaan, turn on the desk led" transcribed as "Hey Jan,
        # turn on the desk lead" unprompted, and correctly with the prompt.
        # Both errors would have broken routing -- one the wake word, one the
        # device id.
        self.prompt = prompt
        self.last_stats: dict = {}

    @property
    def name(self) -> str:
        return f"whisper.cpp:{self.model_path.stem}"

    def available(self) -> bool:
        return shutil.which(self.binary) is not None and self.model_path.exists()

    def transcribe(self, wav_path: str | Path) -> str:
        info = check_wav(wav_path)

        if shutil.which(self.binary) is None:
            raise STTUnavailable(f"{self.binary} not on PATH")
        if not self.model_path.exists():
            raise STTUnavailable(f"model not found: {self.model_path}")

        command = [
            self.binary,
            "-m", str(self.model_path),
            "-f", str(wav_path),
            "-t", str(self.threads),
            "-l", self.language,
            "-nt",          # no timestamps; we want the words only
            "--no-prints",  # keep the model banner off stdout
        ]

        if self.prompt:
            command += ["--prompt", self.prompt]

        try:
            done = subprocess.run(
                command,
                capture_output=True,
                text=True,
                timeout=self.timeout,
                check=False,
            )
        except subprocess.TimeoutExpired as exc:
            raise STTUnavailable(f"{self.name}: timed out after {self.timeout}s") from exc
        except OSError as exc:
            raise STTUnavailable(f"{self.name}: could not run {self.binary} ({exc})") from exc

        if done.returncode != 0:
            detail = (done.stderr or "").strip().splitlines()
            raise STTUnavailable(
                f"{self.name}: exit {done.returncode} "
                f"({detail[-1] if detail else 'no stderr'})"
            )

        self.last_stats = {"audio_seconds": info["seconds"]}
        return clean_transcript(done.stdout)


def make_stt(
    kind: str = "stub",
    model: str | Path = "",
    binary: str = "whisper-cli",
    threads: int = 4,
    prompt: str = "",
) -> STTBackend:
    """Build an STT backend by name. The only place engine choice is resolved."""
    kind = (kind or "stub").lower()

    if kind in {"none", "off", "stub"}:
        return StubSTT()

    if kind in {"whispercpp", "whisper.cpp", "whisper"}:
        return WhisperCppBackend(model, binary=binary, threads=threads, prompt=prompt)

    raise ValueError(f"unknown STT backend {kind!r}; expected 'stub' or 'whispercpp'")


def vocabulary_prompt(
    device_names: Iterable[str] = (),
    modes: Iterable[str] = (),
    wake_phrase: str = "",
) -> str:
    """Words JAAN expects to hear, primed into the decoder.

    Built from the live registry for the same reason the router's DEVICES block
    is: rename a device and both the model that routes it and the model that
    hears it are corrected together, with no second list to forget.
    """
    parts = []
    if wake_phrase:
        parts.append(f"{wake_phrase}.")
    if device_names:
        parts.append("Devices: " + ", ".join(device_names) + ".")
    if modes:
        parts.append("Modes: " + ", ".join(modes) + ".")
    return " ".join(parts)


def clean_transcript(raw: str) -> str:
    """Join whisper's line-per-segment output into one line.

    Bracketed markers like [BLANK_AUDIO] and [MUSIC] are annotations, not words,
    and would otherwise be routed as if the user had said them.
    """
    lines = []
    for line in raw.splitlines():
        line = line.strip()
        if not line or (line.startswith("[") and line.endswith("]")):
            continue
        lines.append(line)

    return " ".join(lines).strip()
