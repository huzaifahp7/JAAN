"""Wake phrase: deciding whether an utterance was addressed to JAAN at all.

Three stages of increasing cost, following the architecture Apple describes for
"Hey Siri". Only the last one exists here yet.

    1  always-on acoustic detector   tiny, scores every audio frame     NOT BUILT
    2  full transcription            expensive, runs when 1 fires       whisper.cpp
    3  phrase match + gating         trivial, decides whether to act    this file

`TranscriptWakePhrase` is stage 3. It is genuinely load-bearing -- it is what
decides whether JAAN acts on what it heard -- but it is not a wake word in the
usual sense, because reaching it means the expensive model already ran. On a Pi,
transcribing continuously to find out whether you were spoken to is backwards.
The acoustic stage (openWakeWord, custom-trained) drops in behind the same
protocol later and nothing above it changes.

Why "hey jaan" and not "jaan": every Siri localisation adds a word to the name
-- "Hey Siri", "Dis Siri", "Siri 야" -- because a single short syllable has too
little phonetic content to separate from ordinary speech. "Jaan" alone collides
with John, Jan, yawn, and gone. With devices wired up, a false accept means the
lights actually move.
"""
from __future__ import annotations

import re
import time
from dataclasses import dataclass
from typing import List, Optional, Protocol, Sequence

WAKE_PHRASE = "hey jaan"

# Transcriber renderings of the name that should still count. Measured, not
# guessed: base.en renders "Hey Jaan" as "Hey Jan" unprompted. Kept tight --
# every extra spelling is another word that wakes JAAN by accident.
NAME_VARIANTS = ("jaan", "jan", "john", "jahn")
PREFIX_WORDS = ("hey", "ok", "okay", "hi")

# How long a conversation stays open after the last thing said. The window is
# rolling, not fixed: every exchange pushes it out again, so the wake phrase is
# said once per conversation rather than once per sentence. Silence closes it.
SESSION_SECONDS = 30.0

_TOKEN_RE = re.compile(r"[a-z0-9']+")


@dataclass
class WakeResult:
    triggered: bool
    command: str
    matched: Optional[str] = None
    armed: bool = False  # woken, but nothing said yet -- expect a follow-up


class WakePhraseDetector(Protocol):
    name: str

    def detect(self, text: str) -> WakeResult:
        ...


class TranscriptWakePhrase:
    """Find the wake phrase in an already-transcribed utterance."""

    name = "transcript"

    def __init__(
        self,
        names: Sequence[str] = NAME_VARIANTS,
        prefixes: Sequence[str] = PREFIX_WORDS,
        require_prefix: bool = True,
    ):
        self.names = {n.lower() for n in names}
        self.prefixes = {p.lower() for p in prefixes}
        # require_prefix=False accepts a bare name. Much easier to trigger, and
        # much easier to trigger by accident.
        self.require_prefix = require_prefix

    def detect(self, text: str) -> WakeResult:
        tokens = _TOKEN_RE.findall(text.lower())

        span = self._find(tokens)
        if span is None:
            return WakeResult(triggered=False, command="")

        start, end = span
        command = " ".join(tokens[:start] + tokens[end:]).strip()

        return WakeResult(
            triggered=True,
            command=command,
            matched=" ".join(tokens[start:end]),
            armed=not command,
        )

    def _find(self, tokens: List[str]) -> Optional[tuple[int, int]]:
        """Locate the phrase, returning the token span it occupies."""
        for i, token in enumerate(tokens):
            if token not in self.names:
                continue

            if i > 0 and tokens[i - 1] in self.prefixes:
                return (i - 1, i + 1)

            if not self.require_prefix:
                return (i, i + 1)

        return None


class WakeGate:
    """Holds a conversation open between utterances.

    The wake phrase is said once to start talking, not once per sentence. Every
    exchange pushes the window out again, so a back-and-forth continues
    naturally; the conversation ends by itself after `session_seconds` of
    silence.

    The window is what keeps this safe. Without it an open microphone would take
    everything said in the room, indefinitely, as instructions -- so it closes on
    silence rather than staying open until told otherwise.
    """

    def __init__(
        self,
        detector: WakePhraseDetector | None = None,
        session_seconds: float = SESSION_SECONDS,
        always_on: bool = False,
    ):
        self.detector = detector or TranscriptWakePhrase()
        self.session_seconds = session_seconds
        # always_on skips the phrase entirely: correct when typing, wrong when a
        # microphone is open in a room with other people in it.
        self.always_on = always_on
        self._open_until = 0.0

    @property
    def in_session(self) -> bool:
        return time.monotonic() < self._open_until

    def extend(self) -> None:
        """Restart the silence timer. Called on every accepted utterance."""
        self._open_until = time.monotonic() + self.session_seconds

    def close(self) -> None:
        self._open_until = 0.0

    def seconds_left(self) -> float:
        return max(0.0, self._open_until - time.monotonic())

    def admit(self, text: str) -> WakeResult:
        """Decide whether this utterance is for JAAN, and what the command is."""
        text = text.strip()
        if not text:
            return WakeResult(triggered=False, command="")

        if self.always_on:
            return WakeResult(triggered=True, command=text)

        result = self.detector.detect(text)

        if result.triggered:
            # The phrase mid-conversation is harmless: it just extends it.
            self.extend()
            return result

        if self.in_session:
            self.extend()
            return WakeResult(triggered=True, command=text)

        return WakeResult(triggered=False, command="")
