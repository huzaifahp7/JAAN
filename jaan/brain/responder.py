"""Turns routing results and tool output into JAAN's final reply.

`JaanRuntime` is the whole v0.1 loop: route -> act -> respond -> log. It calls
the stores directly; there is no tool-registry indirection yet (see
`jaan/tools/base.py`, still a placeholder) because with four tools it would only
make failures harder to trace.
"""
from __future__ import annotations

from pathlib import Path
from typing import List, Optional

from jaan.audio.stt import AudioFormatError, STTBackend, STTUnavailable
from jaan.audio.tts import NullTTS, TTSBackend, TTSUnavailable, for_speech
from jaan.audio.wake import WakeGate
from jaan.brain.chat import chat_reply
from jaan.brain.llm import LLMBackend
from jaan.brain.llm_router import route as route_text
from jaan.brain.schemas import MODES, MemorySource, RouteResult
from jaan.memory.events import EventLog
from jaan.memory.store import MemoryStore
from jaan.state.store import StateStore, UnknownMode
from jaan.tools.devices import DeviceRegistry, UnknownDevice, ValueOutOfRange


class JaanRuntime:
    def __init__(
        self,
        data_dir: str | Path = "data",
        memory_store: MemoryStore | None = None,
        state_store: StateStore | None = None,
        event_log: EventLog | None = None,
        backend: LLMBackend | None = None,
        devices: DeviceRegistry | None = None,
        stt: STTBackend | None = None,
        wake: WakeGate | None = None,
        tts: TTSBackend | None = None,
    ):
        data_dir = Path(data_dir)
        self.memory = memory_store or MemoryStore(data_dir / "memory" / "memories.jsonl")
        self.state = state_store or StateStore(data_dir / "state.json")
        self.events = event_log or EventLog(data_dir / "logs" / "interactions.jsonl")
        self.devices = devices or DeviceRegistry(data_dir / "devices.json")
        self.backend = backend
        self.stt = stt
        self.wake = wake or WakeGate()
        self.tts = tts or NullTTS()

    def handle_audio(self, wav_path) -> Optional[str]:
        """Transcribe, decide whether it was for JAAN, then hand off to text.

        Returns None when the wake phrase was absent. JAAN heard it and stays
        silent. Nothing about the text path changes: by the time `handle_text`
        runs, a spoken turn and a typed turn are indistinguishable.
        """
        if self.stt is None:
            return None

        try:
            transcript = self.stt.transcribe(wav_path)
        except (STTUnavailable, AudioFormatError):
            return None

        if not transcript:
            return None
        
        result = self.wake.admit(transcript)
        if not result.triggered:
            return None

        if result.armed:
            return "Yes?"

        return self.handle_text(result.command)

    def say(self, text: str) -> bool:
        """Speak a reply. False if it could not be spoken; never raises.

        The text is already decided and already returned by the time this runs.
        Losing the voice must degrade JAAN to a silent assistant, not a broken
        one.
        """
        spoken = for_speech(text)
        if not spoken:
            return False

        try:
            self.tts.speak(spoken)
            return True
        except TTSUnavailable:
            return False

    def observe(self) -> dict:
        """Everything JAAN can currently see: the RL state, before there is RL.

        Mode plus every device value. Kept in one place so the state definition
        does not get re-invented per experiment later.
        """
        return {"mode": self.state.get_value("current_mode"), **self.devices.observe()}

    def handle_text(self, text: str) -> str:
        route = route_text(text, self.backend, self.devices.list_devices())

        response, memory_ids = self._act(text, route)
        self.events.record(text, route, response, memory_ids_used=memory_ids)

        return response

    def _act(self, text: str, route: RouteResult) -> tuple[str, List[str]]:
        """Run the routed tool. Returns (response text, memory ids consulted)."""
        if route.needs_clarification:
            return route.clarification_question or "Can you clarify?", []

        if route.tool_name == "memory.add":
            note = self.memory.add_note(
                text=route.args["text"],
                source=MemorySource.USER_EXPLICIT,
            )
            return f"Got it. I'll remember: {note.text}", [note.id]

        if route.tool_name == "memory.search":
            notes = self.memory.search(route.args["query"])
            if not notes:
                return "I do not remember anything clearly related to that yet.", []

            listed = "\n".join(f"- {note.text}" for note in notes)
            return f"Here is what I remember:\n{listed}", [note.id for note in notes]

        if route.tool_name == "state.set":
            key, value = route.args["key"], route.args["value"]
            try:
                self.state.set_value(key, value)
            except UnknownMode:
                # The router misread a sentence as a mode name. Say so instead of
                # inventing a mode, and name the real ones so the next turn works.
                return (
                    f"There is no mode called '{value}'. "
                    f"I have: {', '.join(MODES)}.",
                    [],
                )
            return f"Done. I set {key} to {value}.", []

        if route.tool_name == "state.get":
            key = route.args["key"]
            return f"{key} is currently: {self.state.get_value(key)}", []

        if route.tool_name == "device.set":
            try:
                device = self.devices.set_value(
                    str(route.args["device"]), int(route.args["value"])
                )
            except UnknownDevice as exc:
                return f"I have no {exc.name}. I have: {', '.join(exc.known)}.", []
            except ValueOutOfRange as exc:
                return (
                    f"{exc.device.name} only goes "
                    f"{exc.device.min_value} to {exc.device.max_value}.",
                    [],
                )
            except (KeyError, TypeError, ValueError):
                return "I could not tell which device or what setting.", []

            return f"Done. {device.describe().capitalize()}.", []

        if route.tool_name == "device.get":
            wanted = route.args.get("device")
            if not wanted:
                listed = "\n".join(f"- {d.describe()}" for d in self.devices.list_devices())
                return f"Right now:\n{listed}", []

            try:
                return f"{self.devices.find(str(wanted)).describe().capitalize()}.", []
            except UnknownDevice as exc:
                return f"I have no {exc.name}. I have: {', '.join(exc.known)}.", []

        if route.tool_name is not None:
            # A rule named a tool nobody implements. Loud, not silent.
            return f"I routed that to '{route.tool_name}', but that tool is not wired up yet.", []

        # The original text, not route.args: the LLM path returns args {} for
        # chat, so args would be empty exactly when the model is available.
        reply = chat_reply(
            text,
            self.backend,
            mode=self.state.get_value("current_mode"),
        )
        return reply or "I heard you. The general chat module is not connected yet.", []
