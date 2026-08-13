"""Pluggable LLM backends. Swapping the model must never touch routing logic.

Everything above this file talks to `LLMBackend`, so a model change is one env
var and an `ollama pull`. Requests use stdlib `urllib` on purpose: no extra
dependency to build on ARM, and one less thing to break on a Pi.

Local only. `OllamaBackend` speaks to a daemon on 127.0.0.1 reading open weights
off local disk -- loopback IPC, not a web service. No vendor, no key, nothing
leaves the board. A remote API backend would satisfy the same Protocol, which is
exactly why there isn't one.

Backends:
    StubBackend    no model. Deterministic canned replies, for offline tests.
    OllamaBackend  local ollama daemon (mac and Raspberry Pi alike).
"""
from __future__ import annotations

import json
import urllib.error
import urllib.request
from typing import Any, Dict, List, Protocol


class LLMUnavailable(RuntimeError):
    """Backend could not produce a response. Callers fall back, never crash."""


class LLMBackend(Protocol):
    name: str

    def generate(
        self,
        system: str,
        user: str,
        schema: Dict[str, Any] | None = None,
        max_tokens: int | None = None,
    ) -> str:
        """Return raw model text. If `schema` is given, it should be JSON matching it."""
        ...


class StubBackend:
    """No model behind it. Returns queued replies, then a fixed fallback.

    Exists so the whole LLM path is testable with nothing installed, and so a
    Pi with no daemon degrades to rules instead of erroring.
    """

    name = "stub"

    def __init__(self, replies: List[str] | None = None):
        self._replies = list(replies or [])
        self.calls: List[Dict[str, str]] = []

    NO_MODEL_REPLY = "I heard you. The general chat module is not connected yet."

    def generate(
        self,
        system: str,
        user: str,
        schema: Dict[str, Any] | None = None,
        max_tokens: int | None = None,
    ) -> str:
        self.calls.append({"system": system, "user": user})

        if self._replies:
            return self._replies.pop(0)

        # No schema means a free-text call (chat). Answer in kind, so stub mode
        # stays coherent end to end instead of leaking JSON into a reply.
        if schema is None:
            return self.NO_MODEL_REPLY

        return json.dumps(
            {
                "intent": "chat",
                "confidence": 0.3,
                "tool_name": None,
                "args": {},
                "reasoning": "stub backend: no model configured",
            }
        )


class OllamaBackend:
    """Local ollama daemon over HTTP.

    Same code path on a laptop and a Pi; only the model name changes. Uses
    ollama's structured-output support (`format` = JSON schema) rather than
    hoping a small model emits clean JSON on its own.
    """

    def __init__(
        self,
        model: str = "qwen3:1.7b",
        host: str = "http://localhost:11434",
        timeout: float = 60.0,
        temperature: float = 0.0,
        keep_alive: str | int = -1,
        think: bool | None = False,
    ):
        self.model = model
        self.host = host.rstrip("/")
        self.timeout = timeout
        self.temperature = temperature
        # Qwen3 and friends reason before answering. Measured on an M2 Pro,
        # routing "exit focus" produced ~4000 characters of hidden reasoning for
        # a 41-token answer: 11.3s with thinking, 0.8s without. Those tokens are
        # regenerated every call and can never be prompt-cached, so on a Pi they
        # are the difference between usable and minutes per turn. Routing is
        # classification against a fixed schema; it does not need deliberation.
        # None omits the flag entirely, for models that reject it.
        self.think = think
        # -1 pins the model in RAM. Otherwise ollama evicts after ~5 min idle and
        # the next turn pays a full re-read from disk. This is the one place
        # storage speed shows up; keeping it resident removes it entirely.
        self.keep_alive = keep_alive
        # Timing from the last call, so latency can be measured on the actual
        # board instead of guessed at. See scripts/bench_llm.py.
        self.last_stats: Dict[str, Any] = {}

    @property
    def name(self) -> str:
        return f"ollama:{self.model}"

    def generate(
        self,
        system: str,
        user: str,
        schema: Dict[str, Any] | None = None,
        max_tokens: int | None = None,
    ) -> str:
        options: Dict[str, Any] = {"temperature": self.temperature}
        if max_tokens is not None:
            # Hard cap on output. Generation is the slow half on a Pi, so a
            # runaway reply is the main way a turn becomes unusably long.
            options["num_predict"] = max_tokens

        payload: Dict[str, Any] = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            "stream": False,
            "keep_alive": self.keep_alive,
            "options": options,
        }

        if schema is not None:
            payload["format"] = schema

        if self.think is not None:
            payload["think"] = self.think

        try:
            body = self._post(payload)
        except LLMUnavailable:
            # Models with no thinking support reject the flag. Retry without it
            # so swapping models never needs a code change.
            if "think" not in payload:
                raise
            payload.pop("think")
            body = self._post(payload)

        # ollama reports durations in nanoseconds.
        ns = 1_000_000_000
        prompt_n = body.get("prompt_eval_count", 0)
        prompt_ns = body.get("prompt_eval_duration", 0)
        out_n = body.get("eval_count", 0)
        out_ns = body.get("eval_duration", 0)
        self.last_stats = {
            "total_s": body.get("total_duration", 0) / ns,
            "load_s": body.get("load_duration", 0) / ns,
            "prompt_tokens": prompt_n,
            "output_tokens": out_n,
            "prompt_tok_s": prompt_n / (prompt_ns / ns) if prompt_ns else 0.0,
            "output_tok_s": out_n / (out_ns / ns) if out_ns else 0.0,
        }

        return body.get("message", {}).get("content", "")

    def _post(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        request = urllib.request.Request(
            f"{self.host}/api/chat",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )

        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as response:
                return json.loads(response.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            raise LLMUnavailable(f"{self.name}: HTTP {exc.code} {exc.reason}") from exc
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            raise LLMUnavailable(f"{self.name}: cannot reach {self.host} ({exc})") from exc
        except json.JSONDecodeError as exc:
            raise LLMUnavailable(f"{self.name}: non-JSON response body") from exc

    def available(self) -> bool:
        """True if the daemon answers and has this model pulled."""
        try:
            with urllib.request.urlopen(f"{self.host}/api/tags", timeout=5) as response:
                tags = json.loads(response.read().decode("utf-8"))
        except Exception:
            return False

        return any(m.get("name") == self.model for m in tags.get("models", []))


def make_backend(
    kind: str = "stub",
    model: str = "qwen3:1.7b",
    host: str = "http://localhost:11434",
    timeout: float = 60.0,
) -> LLMBackend:
    """Build a backend by name. The only place backend choice is resolved."""
    kind = (kind or "stub").lower()

    if kind in {"none", "off", "stub"}:
        return StubBackend()

    if kind == "ollama":
        return OllamaBackend(model=model, host=host, timeout=timeout)

    raise ValueError(f"unknown LLM backend {kind!r}; expected 'stub' or 'ollama'")
