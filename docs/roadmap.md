<!-- What's planned for JAAN next, and in what order. -->

# JAAN Roadmap

## 2026-08-10 — v0.1 rule-based brainstem (done)

`text input to route intent to read/write memory/state → return response → save trajectory`.
Deterministic router, JSONL memory, JSON state, trajectory log, CLI. No STT, no LLM, no device.

## 2026-08-12 — v0.2 LLM routing (done)

Local open weights (qwen3:1.7b via ollama, no API anywhere). Rules run first; the model
only sees what they miss. On real logged phrasings: 48% → 86% routed correctly, 0.31s/turn,
no regressions. Thinking is disabled — it cost 12x latency for worse accuracy.

## Next

- **v0.3 feedback** (`jaan/rl/feedback.py`) — post-action correction → salience detection → update/add memory.
- **v0.4 simulated devices** (`jaan/tools/devices.py`) — device registry with no hardware behind it.
- **v0.5 tool layer** (`jaan/tools/base.py`) — registry to replace the runtime's `if` chain once it stops scaling.
- **v0.6 audio** (`jaan/audio/`) — STT in front of the text pipeline, TTS behind the responder.

## Later

Semantic memory, vision, body actuation, RL policy over the trajectory log. JAAN core runs on a Raspberry Pi.
