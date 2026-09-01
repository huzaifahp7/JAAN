"""Microphone capture: turn an open mic into discrete utterances.

The job here is deciding *when someone is speaking*, so that the expensive model
runs on a two-second utterance instead of on silence forever. This is the cheap
stage of the cascade -- arithmetic on raw samples, no model involved.

Speech detection is loudness against a measured noise floor. The floor is
sampled at startup rather than hardcoded, because "loud" is meaningless in the
abstract: a quiet room, a laptop fan, and a cafe differ by more than any fixed
threshold could survive. Recalibrate when the room changes.

This is not a wake word and does not try to be. It cannot tell speech from a
door slam -- only sound from silence. The wake phrase decides whether what was
said was meant for JAAN; this only decides that *something* was said.

Output is 16 kHz mono 16-bit WAV, the one format whisper.cpp accepts, so the
recorded path and the live path are byte-identical downstream.
"""
from __future__ import annotations

import math
import struct
import tempfile
import time
import wave
from pathlib import Path
from typing import Iterator, Optional

RATE = 16_000
FRAME_MS = 30           # samples are examined in blocks this long
SILENCE_MS = 700        # quiet for this long ends an utterance
MIN_SPEECH_MS = 300     # shorter than this is a click or a cough, not speech
MAX_SPEECH_MS = 15_000  # hard stop, so one noise cannot record forever
PREROLL_FRAMES = 5      # keep this much audio from *before* the trigger

# Absolute floor, for a room quiet enough that noise-relative thresholding would
# trigger on nothing at all.
MIN_THRESHOLD = 120.0
NOISE_MULTIPLIER = 3.5

# An input device can vanish mid-stream: Bluetooth earbuds disconnect, a laptop
# sleeps, a USB mic is unplugged. CoreAudio surfaces this as err=-50, and the
# stream stays open but dead. Reopening usually works, because by then the OS
# has fallen back to another input.
REOPEN_ATTEMPTS = 5
REOPEN_DELAY_S = 1.5


class MicUnavailable(RuntimeError):
    """No usable input device, after retrying."""


# Inputs to prefer when none is given, best first. Matched as substrings, and by
# name rather than index on purpose: indices renumber whenever a device connects
# or disconnects, so "device 2" silently becomes a different microphone once the
# AirPods drop off. Wireless inputs are deliberately not on this list -- they
# vanish on sleep, and macOS switches them to a call-quality profile when
# recording, losing exactly the bandwidth speech recognition needs.
PREFERRED_INPUTS = (
    "MacBook Pro Microphone",  # built-in; always present, never sleeps away
    "USB",                     # generic USB mic, the likely Raspberry Pi input
)


def resolve_input(preferred=PREFERRED_INPUTS) -> Optional[int]:
    """Index of the first preferred input that exists, or None for the default."""
    import sounddevice as sd

    try:
        devices = sd.query_devices()
    except Exception:
        return None

    for wanted in preferred:
        for index, device in enumerate(devices):
            if device["max_input_channels"] > 0 and wanted.lower() in device["name"].lower():
                return index

    return None


def frame_rms(data: bytes) -> float:
    """Loudness of one frame of 16-bit mono samples.

    Pure stdlib: `audioop` would have done this, but it was removed in Python
    3.13. At 30 ms frames this runs about 33 times a second, which is nothing.
    """
    count = len(data) // 2
    if count == 0:
        return 0.0

    samples = struct.unpack(f"<{count}h", data[: count * 2])
    return math.sqrt(sum(s * s for s in samples) / count)


def write_wav(path: Path, frames: bytes, rate: int = RATE) -> Path:
    with wave.open(str(path), "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(rate)
        handle.writeframes(frames)
    return path


class MicCapture:
    """Yields one WAV path per detected utterance, forever."""

    def __init__(
        self,
        rate: int = RATE,
        frame_ms: int = FRAME_MS,
        silence_ms: int = SILENCE_MS,
        min_speech_ms: int = MIN_SPEECH_MS,
        max_speech_ms: int = MAX_SPEECH_MS,
        device: Optional[int | str] = None,
        out_dir: Optional[Path] = None,
    ):
        self.rate = rate
        self.frame_samples = int(rate * frame_ms / 1000)
        self.silence_frames = max(1, silence_ms // frame_ms)
        self.min_speech_frames = max(1, min_speech_ms // frame_ms)
        self.max_speech_frames = max(1, max_speech_ms // frame_ms)
        self.device = device
        self.out_dir = Path(out_dir or tempfile.gettempdir())
        self.threshold = MIN_THRESHOLD
        self._counter = 0
        # The live stream, exposed so a caller can discard what was captured
        # while JAAN itself was talking. See flush().
        self._active_stream = None

    def _stream(self):
        import sounddevice as sd  # imported late: text-only JAAN needs no audio stack

        return sd.RawInputStream(
            samplerate=self.rate,
            blocksize=self.frame_samples,
            device=self.device,
            channels=1,
            dtype="int16",
        )

    def calibrate(self, seconds: float = 1.0) -> float:
        """Measure the room's noise floor and set the speech threshold from it."""
        frames = int(seconds * 1000 / (self.frame_samples * 1000 / self.rate))
        levels = []

        stream = self._open_with_retry()
        try:
            for _ in range(max(1, frames)):
                data, _ = stream.read(self.frame_samples)
                levels.append(frame_rms(bytes(data)))
        finally:
            self._active_stream = None
            try:
                stream.close()
            except Exception:
                pass

        floor = sum(levels) / len(levels)
        self.threshold = max(MIN_THRESHOLD, floor * NOISE_MULTIPLIER)
        return self.threshold

    def flush(self) -> int:
        """Discard whatever the microphone buffered, and return how much.

        Needed the moment JAAN can speak. The input stream keeps recording while
        a reply is played, so without this JAAN hears its own voice, transcribes
        it, and -- inside an open conversation, where no wake phrase is required
        -- acts on it. Half duplex on purpose: JAAN listens, or it talks.
        """
        stream = self._active_stream
        if stream is None:
            return 0

        dropped = 0
        try:
            while stream.read_available > 0:
                count = min(stream.read_available, self.frame_samples)
                stream.read(count)
                dropped += count
        except Exception:
            return dropped

        return dropped

    def _open_with_retry(self):
        """Open the input, tolerating a device that has just disappeared."""
        import sounddevice as sd

        last = None
        for attempt in range(REOPEN_ATTEMPTS):
            try:
                stream = self._stream()
                stream.start()
                self._active_stream = stream
                return stream
            except sd.PortAudioError as exc:
                last = exc
                # The device list is cached; refresh it so a device that
                # appeared or vanished is actually seen.
                try:
                    sd._terminate()
                    sd._initialize()
                except Exception:
                    pass
                time.sleep(REOPEN_DELAY_S * (attempt + 1))

        raise MicUnavailable(
            f"no usable input after {REOPEN_ATTEMPTS} attempts ({last}). "
            "If this followed sleep or a Bluetooth disconnect, the device is "
            "gone; pass --device to pick a wired or built-in input."
        )

    def utterances(self) -> Iterator[Path]:
        """Listen, and yield a WAV file each time someone stops speaking."""
        import sounddevice as sd

        preroll: list[bytes] = []
        collected: list[bytes] = []
        speaking = False
        quiet_run = 0

        stream = self._open_with_retry()
        try:
            while True:
                try:
                    data, _ = stream.read(self.frame_samples)
                except sd.PortAudioError:
                    # Device died mid-stream. Drop the half-captured utterance
                    # rather than transcribing an audible glitch as a command.
                    try:
                        stream.close()
                    except Exception:
                        pass
                    stream = self._open_with_retry()
                    preroll, collected, speaking, quiet_run = [], [], False, 0
                    continue

                data = bytes(data)
                loud = frame_rms(data) > self.threshold

                if not speaking:
                    # Hold a little audio back, so the first consonant of the
                    # first word is not clipped off by the trigger itself.
                    preroll.append(data)
                    if len(preroll) > PREROLL_FRAMES:
                        preroll.pop(0)

                    if loud:
                        speaking = True
                        collected = preroll + [data]
                        preroll = []
                        quiet_run = 0
                    continue

                collected.append(data)
                quiet_run = 0 if loud else quiet_run + 1

                done = (
                    quiet_run >= self.silence_frames
                    or len(collected) >= self.max_speech_frames
                )
                if not done:
                    continue

                speaking = False
                spoken_frames = len(collected) - quiet_run
                if spoken_frames >= self.min_speech_frames:
                    self._counter += 1
                    path = self.out_dir / f"jaan_utterance_{self._counter}.wav"
                    yield write_wav(path, b"".join(collected), self.rate)

                collected = []
        finally:
            self._active_stream = None
            try:
                stream.close()
            except Exception:
                pass
