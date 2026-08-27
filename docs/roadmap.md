<!-- What's planned for JAAN next, and in what order. -->

# JAAN Roadmap

## 2026-08-10 — v0.1 rule-based brainstem (done)

`text input to route intent to read/write memory/state → return response → save trajectory`.
Deterministic router, JSONL memory, JSON state, trajectory log, CLI. No STT, no LLM, no device.

## 2026-08-12 — v0.2 LLM routing (done)

Local open weights (qwen3:1.7b via ollama, no API anywhere). Rules run first; the model
only sees what they miss. On real logged phrasings: 48% → 86% routed correctly, 0.31s/turn,
no regressions. Thinking is disabled — it cost 12x latency for worse accuracy.

## 2026-08-13 — v0.3 simulated devices (done)

Five devices, each an integer on its own scale: 3 leds (0–1), 2 fans (0–3). Registry owns the
truth, `DeviceBackend` is the transport seam. `observe()` returns mode + device values — the RL
state vector. Routing 35% → 97% on 31 real phrasings. Commands and preferences separate
correctly: "turn the fan down" acts, "I like the fan low when I study" is remembered.

## 2026-08-13 — v0.4 speech in (done)

whisper.cpp with local GGML weights, no network. Wake phrase **"Hey Jaan"** — two words, because
every Siri localisation adds a word to the name and a bare syllable collides with John/Jan/yawn.
10/10 wake detection, 0/3 false accepts, RTF 0.22x on an M2. Vocabulary primed from the device
registry: unprompted, base.en hears "desk led" as "desk lead". Mic capture with a calibrated
noise floor. Voice is an input device only — a spoken turn and a typed turn are identical by the
time they reach the router.

## Next

- **v0.5 feedback** (`jaan/rl/feedback.py`) — post-action correction → salience detection → update/add memory.
  Behavior policy is recorded (`RouteResult.source`); `InteractionLog.feedback` is the hindsight slot and is still null.
- **v0.6 acoustic wake word** — openWakeWord custom-trained on "Hey Jaan", so the tiny model gates
  whisper instead of transcribing everything. Required before a Pi: continuous transcription is not viable there.
- **v0.7 hardware** — Home Assistant as the transport (read-back plus an event stream, so changes JAAN did not
  cause are still observed). Zigbee dimmable bulbs; the 0–3 fan needs a speed module or ESP32+ESPHome, not a plug.
- **tool layer** (`jaan/tools/base.py`) — registry to replace the runtime's `if` chain once it stops scaling.

## Later

Semantic memory, TTS, vision, body actuation, RL policy over the trajectory log, persona from
accumulated sessions. JAAN core runs on a Raspberry Pi.
