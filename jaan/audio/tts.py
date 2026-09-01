"""Text to speech: JAAN's replies, out loud.

Same seam as `LLMBackend` and `STTBackend`. TTS sits strictly behind the
responder: a reply is produced exactly as it always was, and speaking it is a
separate, optional step. Nothing upstream knows whether anyone is listening.

Backends, cheapest first:

    NullTTS        silent. Text only, the default.
    SayTTS         macOS `say`. No install, no model, instant. Mac only.
    ChatterboxTTS  Resemble AI chatterbox-nano, 110M params, MIT. Local
                   weights, but drags the whole PyTorch stack in with it.

The split matters on a Raspberry Pi. `SayTTS` does not exist there and
`ChatterboxTTS` needs torch on four cores, so the Pi will likely want Piper
(ONNX, tens of MB, built for exactly this). That is another class behind the
same protocol, which is the point of having one.
"""
from __future__ import annotations

import contextlib
import logging
import os
import shutil
import subprocess
import sys
import tempfile
import wave
from pathlib import Path
from typing import Optional, Protocol

os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
os.environ.setdefault("TQDM_DISABLE", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")


@contextlib.contextmanager
def _quiet():
    """Silence a library that narrates its work to a terminal JAAN owns.

    chatterbox prints "S3 Token -> Mel Inference...", diffusers warns about its
    own deprecations, and perth announces a checkpoint -- none of it addressed to
    the person talking to JAAN. Only stdout, stderr and warnings are muted;
    exceptions propagate untouched, so a real failure still surfaces.
    """
    import warnings
    noisy = [logging.getLogger(name) for name in ("chatterbox", "diffusers", "transformers")]
    previous = [logger.level for logger in noisy]
    for logger in noisy:
        logger.setLevel(logging.ERROR)

    try:
        with open(os.devnull, "w") as devnull:
            with contextlib.redirect_stdout(devnull), contextlib.redirect_stderr(devnull):
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    yield
    finally:
        for logger, level in zip(noisy, previous):
            logger.setLevel(level)


class TTSUnavailable(RuntimeError):
    """Speech could not be produced. Callers fall back to text, never crash."""


class TTSBackend(Protocol):
    name: str

    def synthesize(self, text: str, path: str | Path) -> Path:
        """Render `text` to a WAV file and return its path."""
        ...

    def speak(self, text: str) -> None:
        """Render and play. Blocks until finished."""
        ...


def play_wav(path: str | Path) -> None:
    """Play a WAV through the default output device.

    Reads the rate from the file rather than assuming one: engines disagree
    (macOS `say` gives 22.05 kHz, chatterbox 24 kHz), and playing at the wrong
    rate is the classic chipmunk bug.

    Uses a raw byte stream so no array library is needed -- the samples go out
    exactly as they came off disk.
    """
    import sounddevice as sd

    with wave.open(str(path), "rb") as handle:
        rate = handle.getframerate()
        channels = handle.getnchannels()
        width = handle.getsampwidth()
        frames = handle.readframes(handle.getnframes())

    if width != 2:
        raise TTSUnavailable(f"{Path(path).name}: expected 16-bit audio, got {width * 8}-bit")

    stream = sd.RawOutputStream(samplerate=rate, channels=channels, dtype="int16")
    stream.start()
    try:
        # Write in blocks so a long reply does not need one giant buffer.
        block = 4096 * channels * width
        for offset in range(0, len(frames), block):
            stream.write(frames[offset:offset + block])
    finally:
        stream.stop()
        stream.close()


def for_speech(text: str) -> str:
    """Rewrite a reply meant for a terminal into one meant for an ear.

    JAAN formats lists as "- desk led is on" over several lines, which reads
    well and speaks badly: an engine either says "dash" or runs the items
    together. Commas give the same structure in sound that a line break gives on
    screen.
    """
    lines = [line.strip().lstrip("-*•").strip() for line in text.splitlines()]
    lines = [line for line in lines if line]
    if not lines:
        return ""

    head, *rest = lines
    if not rest:
        return head

    # "Right now:" + three items -> "Right now: a, b, and c."
    head = head.rstrip(":")
    if len(rest) == 1:
        return f"{head}: {rest[0]}."
    return f"{head}: " + ", ".join(rest[:-1]) + f", and {rest[-1]}."


class NullTTS:
    """Says nothing. The default, so voice output is opt-in."""

    name = "null"

    def synthesize(self, text: str, path: str | Path) -> Path:
        raise TTSUnavailable("no speech backend configured")

    def speak(self, text: str) -> None:
        return None


class SayTTS:
    """macOS `say`. Zero install, zero model, effectively zero latency.

    Not a neural voice and not portable, but it makes the plumbing real today
    and gives every other backend something to be measured against.
    """

    def __init__(self, voice: str = "", rate_wpm: int = 0):
        self.voice = voice
        self.rate_wpm = rate_wpm

    @property
    def name(self) -> str:
        return f"say:{self.voice}" if self.voice else "say"

    def available(self) -> bool:
        return shutil.which("say") is not None

    def _flags(self) -> list[str]:
        flags = []
        if self.voice:
            flags += ["-v", self.voice]
        if self.rate_wpm:
            flags += ["-r", str(self.rate_wpm)]
        return flags

    def synthesize(self, text: str, path: str | Path) -> Path:
        if shutil.which("say") is None:
            raise TTSUnavailable("`say` is macOS only and is not on PATH")

        done = subprocess.run(
            ["say", "-o", str(path), "--data-format=LEI16@22050", "--channels=1",
             *self._flags(), text],
            capture_output=True, text=True,
        )
        if done.returncode != 0:
            raise TTSUnavailable(f"say failed: {done.stderr.strip()}")
        return Path(path)

    def speak(self, text: str) -> None:
        if shutil.which("say") is None:
            raise TTSUnavailable("`say` is macOS only and is not on PATH")
        subprocess.run(["say", *self._flags(), text], capture_output=True)


class ChatterboxTTS:
    """Resemble AI chatterbox-nano. 110M params, MIT, local weights.

    Loaded lazily and held: importing torch and building the model costs seconds,
    so it must happen once at startup rather than per reply.
    """

    def __init__(
        self,
        device: str = "auto",
        voice_prompt: Optional[str | Path] = None,
        exaggeration: float = 0.5,
    ):
        self.device = device
        # A >=10s reference clip to clone. None uses the built-in voice.
        self.voice_prompt = str(voice_prompt) if voice_prompt else None
        self.exaggeration = exaggeration
        self._model = None
        self.last_stats: dict = {}

    @property
    def name(self) -> str:
        return f"chatterbox-nano:{self._resolve_device()}"

    def _resolve_device(self) -> str:
        if self.device != "auto":
            return self.device
        try:
            import torch
        except ImportError:
            return "cpu"
        if torch.cuda.is_available():
            return "cuda"
        # Apple GPU. Falls back to cpu if an op is unimplemented for mps.
        if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
            return "mps"
        return "cpu"

    def available(self) -> bool:
        try:
            import chatterbox  # noqa: F401
        except ImportError:
            return False
        return True

    def load(self):
        """Build the model once. Safe to call repeatedly."""
        if self._model is not None:
            return self._model

        try:
            with _quiet():
                from chatterbox.tts_turbo import ChatterboxTurboTTS
        except ImportError as exc:
            raise TTSUnavailable(
                "chatterbox-tts is not installed. Note that the PyPI release has "
                "no Nano support; install from git. See pyproject.toml."
            ) from exc

        try:
            with _quiet():
                self._model = ChatterboxTurboTTS.from_pretrained(
                    device=self._resolve_device(), nano=True
                )
        except TypeError as exc:
            if "nano" in str(exc):
                raise TTSUnavailable(
                    "this chatterbox build has no Nano support (PyPI 0.1.7 is "
                    "Turbo-only). Install from git; see pyproject.toml."
                ) from exc
            raise TTSUnavailable(f"could not load chatterbox-nano: {exc}") from exc
        except Exception as exc:
            raise TTSUnavailable(f"could not load chatterbox-nano: {exc}") from exc

        return self._model

    def synthesize(self, text: str, path: str | Path) -> Path:
        import torch
        import torchaudio

        model = self.load()

        # Nano ignores exaggeration, cfg_weight and min_p, and logs a warning on
        # every call if they are passed. Not passing them is the fix; muting the
        # warning would only hide that the knob does nothing.
        kwargs = {}
        if self.voice_prompt:
            kwargs["audio_prompt_path"] = self.voice_prompt

        try:
            with _quiet():
                wav = model.generate(text, **kwargs)
        except Exception as exc:
            raise TTSUnavailable(f"chatterbox generation failed: {exc}") from exc

        if not torch.is_tensor(wav):
            wav = torch.as_tensor(wav)
        if wav.dim() == 1:
            wav = wav.unsqueeze(0)

        # convert float32 -> 16 bit pcm from torch audio
        pcm = (wav.detach().cpu().clamp(-1.0, 1.0) * 32767.0).to(torch.int16)
        with _quiet():
            torchaudio.save(
                str(path), pcm, model.sr, encoding="PCM_S", bits_per_sample=16
            )
        self.last_stats = {"sample_rate": model.sr, "seconds": wav.shape[-1] / model.sr}
        return Path(path)

    def speak(self, text: str) -> None:
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as handle:
            path = Path(handle.name)
        try:
            self.synthesize(text, path)
            play_wav(path)
        finally:
            path.unlink(missing_ok=True)


def warmup(backend: TTSBackend) -> Optional[float]:
    """Load a backend's model now, and return how long it took.

    Without this the first reply pays the load: JAAN answers "Yes?", then goes
    silent for twelve seconds while torch and the weights come up -- and the
    conversation window is ticking down the whole time. Backends with nothing
    to load return None immediately.
    """
    load = getattr(backend, "load", None)
    if load is None:
        return None

    import time

    start = time.perf_counter()
    load()
    return time.perf_counter() - start


def make_tts(
    kind: str = "null",
    voice: str = "",
    rate_wpm: int = 0,
    voice_prompt: Optional[str] = None,
    device: str = "auto",
) -> TTSBackend:
    """Build a TTS backend by name. The only place engine choice is resolved."""
    kind = (kind or "null").lower()

    if kind in {"none", "off", "null", "stub"}:
        return NullTTS()
    if kind == "say":
        return SayTTS(voice=voice, rate_wpm=rate_wpm)
    if kind in {"chatterbox", "chatterbox-nano", "nano"}:
        return ChatterboxTTS(device=device, voice_prompt=voice_prompt)

    raise ValueError(
        f"unknown TTS backend {kind!r}; expected 'null', 'say' or 'chatterbox'"
    )
