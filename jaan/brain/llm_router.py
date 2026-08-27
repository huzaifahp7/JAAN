"""LLM routing for the cases the rules miss.

Rules run first, always. The model is only asked about text no rule matched.

That ordering is not about avoiding the model -- it is that generation on a Pi 5
is memory-bandwidth-bound, not storage-bound: every token streams the active
weights through RAM, so a 1.7B at Q4 (~1.1 GB) sits near 5-8 tok/s regardless of
how fast the disk is. A routing call is a short prompt plus a small JSON object,
so it is on the order of a second or two, versus microseconds for a string
prefix match. Measure it on the actual board -- `scripts/bench_llm.py` -- and let
the number, not this comment, decide how much routing the model does.

The model is constrained to a JSON schema rather than trusted to emit clean JSON,
and its output is validated into a `RouteResult` before anything acts on it. Any
failure -- daemon down, bad JSON, invented tool -- falls back to the rule result
rather than raising.
"""
from __future__ import annotations

import json
from typing import Optional, Sequence

from jaan.brain.llm import LLMBackend, LLMUnavailable
from jaan.brain.router import route_command
from jaan.brain.schemas import Device, Intent, RouteResult

# Tools the runtime actually implements. A route naming anything else is rejected.
KNOWN_TOOLS = {
    "memory.add": Intent.MEMORY_WRITE,
    "memory.search": Intent.MEMORY_READ,
    "state.set": Intent.STATE_WRITE,
    "state.get": Intent.STATE_READ,
    "device.set": Intent.DEVICE_WRITE,
    "device.get": Intent.DEVICE_READ,
}

# Args each tool cannot run without. Checked before dispatch, because a tool
# call missing an argument fails deep in the runtime where the cause is not
# obvious. device.get is intentionally empty: no args means "the whole room".
REQUIRED_ARGS = {
    "memory.add": ("text",),
    "memory.search": ("query",),
    "state.set": ("key", "value"),
    "state.get": ("key",),
    "device.set": ("device", "value"),
    "device.get": (),
}

# Runs with thinking disabled, so the decision procedure and worked examples have
# to be in the prompt -- there is no chain-of-thought to fall back on. This costs
# prompt length, which is the right trade: the system prompt is fixed, so it is
# KV-cached across calls, while thinking tokens are regenerated every turn.
# Measured on qwen3:1.7b: this prompt with thinking off routes 11/13 of the real
# logged phrasings at 0.44s median, against 5.28s with thinking on.
SYSTEM_PROMPT = """You route ONE user message to ONE tool. Reply with JSON only.

TOOLS
memory.add     the user states a fact or preference worth keeping.
               args {"text": "<the fact, in the third person>"}
memory.search  the user asks about something said or learned earlier.
               args {"query": "<what they are asking about>"}
state.set      the user wants to change the current mode right now.
               args {"key": "current_mode", "value": "<mode>"}
               value MUST be one of: default, focus, study
               Never invent a mode name out of the user's wording. If they want
               to change mode but name no valid one, use tool_name null with
               needs_clarification true.
state.get      the user asks what the current mode is.
               args {"key": "current_mode"}
device.set     the user wants a device changed now.
               args {"device": "<device id>", "value": <integer in its range>}
device.get     the user asks what a device is doing, or about the room.
               args {"device": "<device id>"} or {} for everything
null           greeting, thanks, small talk, or nothing above fits.
               intent "chat", args {}

DEVICES
{devices}
Use only these device ids. For an on/off device, on is 1 and off is 0.
If the user names something that is NOT in the list above, do NOT substitute the
closest one -- there is no such device. Use tool_name null, intent "chat", and
say which device they meant in clarification_question.

DECIDE
- Is it a command to change a device now?  -> device.set
- Is it a question about a device now?     -> device.get
- Is it a command to change mode now?      -> state.set
- Is it a question about the mode now?     -> state.get
- Is it a question about the past?         -> memory.search
- Is it a statement of fact or preference? -> memory.add
- None of these?                           -> null

A command acts now; a preference is about how things usually should be.
"turn the fan down"            -> device.set   (do it now)
"I like the fan low when I study" -> memory.add (how it usually should be)

EXAMPLES
"lets enter focus mode"             {"intent":"state_write","confidence":0.95,"tool_name":"state.set","args":{"key":"current_mode","value":"focus"}}
"exit focus"                        {"intent":"state_write","confidence":0.9,"tool_name":"state.set","args":{"key":"current_mode","value":"default"}}
"go back to default mode"           {"intent":"state_write","confidence":0.95,"tool_name":"state.set","args":{"key":"current_mode","value":"default"}}
"lets get some studying done"       {"intent":"state_write","confidence":0.9,"tool_name":"state.set","args":{"key":"current_mode","value":"study"}}
"lets switch modes"                 {"intent":"state_write","confidence":0.5,"tool_name":null,"args":{},"needs_clarification":true,"clarification_question":"Which mode - default, focus, or study?"}
"what mode are we in"               {"intent":"state_read","confidence":0.95,"tool_name":"state.get","args":{"key":"current_mode"}}
"the desk lamp is too bright"       {"intent":"memory_write","confidence":0.9,"tool_name":"memory.add","args":{"text":"the desk lamp is too bright"}}
"I study best with the door shut"   {"intent":"memory_write","confidence":0.9,"tool_name":"memory.add","args":{"text":"studies best with the door shut"}}
"what did I say about the lamp"     {"intent":"memory_read","confidence":0.9,"tool_name":"memory.search","args":{"query":"the lamp"}}
"how do I usually set up to study"  {"intent":"memory_read","confidence":0.85,"tool_name":"memory.search","args":{"query":"study setup"}}
"turn on the desk led"              {"intent":"device_write","confidence":0.95,"tool_name":"device.set","args":{"device":"desk_led","value":1}}
"turn off the wall led"             {"intent":"device_write","confidence":0.95,"tool_name":"device.set","args":{"device":"wall_led","value":0}}
"set the room fan to 2"             {"intent":"device_write","confidence":0.95,"tool_name":"device.set","args":{"device":"room_fan","value":2}}
"its stuffy in here"                {"intent":"device_write","confidence":0.6,"tool_name":"device.set","args":{"device":"room_fan","value":2}}
"is the desk led on"                {"intent":"device_read","confidence":0.95,"tool_name":"device.get","args":{"device":"desk_led"}}
"turn on the toaster"               {"intent":"chat","confidence":0.8,"tool_name":null,"args":{},"needs_clarification":true,"clarification_question":"I have no toaster. Did you mean the desk led, wall led, night led, room fan, or bathroom fan?"}
"whats the room like right now"     {"intent":"device_read","confidence":0.9,"tool_name":"device.get","args":{}}
"I like the fan low when I study"   {"intent":"memory_write","confidence":0.9,"tool_name":"memory.add","args":{"text":"likes the room fan low when studying"}}
"hello, how are you"                {"intent":"chat","confidence":0.9,"tool_name":null,"args":{}}
"thanks"                            {"intent":"chat","confidence":0.9,"tool_name":null,"args":{}}
"""

ROUTE_SCHEMA = {
    "type": "object",
    "properties": {
        "intent": {"type": "string", "enum": [i.value for i in Intent]},
        "confidence": {"type": "number", "minimum": 0, "maximum": 1},
        "tool_name": {"type": ["string", "null"], "enum": [*KNOWN_TOOLS, None]},
        "args": {"type": "object"},
        "needs_clarification": {"type": "boolean"},
        "clarification_question": {"type": ["string", "null"]},
        "reasoning": {"type": ["string", "null"]},
    },
    "required": ["intent", "confidence", "tool_name", "args"],
}


def device_lines(devices: Sequence[Device] | None) -> str:
    """The DEVICES block. Stable for a given room, so it stays prompt-cacheable."""
    if not devices:
        return "(none connected)"

    return "\n".join(
        f"  {d.id:12} {d.name:12} {d.min_value}-{d.max_value} ({d.unit})"
        for d in devices
    )


def system_prompt(devices: Sequence[Device] | None = None) -> str:
    return SYSTEM_PROMPT.replace("{devices}", device_lines(devices))


def parse_route(raw: str) -> Optional[RouteResult]:
    """Validate raw model text into a RouteResult. None if unusable."""
    try:
        data = json.loads(raw)
    except json.JSONDecodeError:
        return None

    if not isinstance(data, dict):
        return None

    # Drop anything the model invented for fields we own.
    data.pop("source", None)

    tool = data.get("tool_name")
    if tool is not None and tool not in KNOWN_TOOLS:
        return None

    try:
        route = RouteResult.model_validate(data)
    except Exception:
        return None

    # A tool paired with the wrong intent would dispatch fine but log a lie,
    # which poisons the trajectory data. Correct it rather than trust it.
    if route.tool_name is not None:
        route.intent = KNOWN_TOOLS[route.tool_name]

        missing = [k for k in REQUIRED_ARGS[route.tool_name] if k not in route.args]
        if missing:
            return None

    route.source = "llm"
    return route


def llm_route(
    text: str,
    backend: LLMBackend,
    devices: Sequence[Device] | None = None,
) -> Optional[RouteResult]:
    """Ask the model to route `text`. None on any failure."""
    try:
        raw = backend.generate(system_prompt(devices), text, schema=ROUTE_SCHEMA)
    except LLMUnavailable:
        return None

    return parse_route(raw)


def route(
    text: str,
    backend: LLMBackend | None = None,
    devices: Sequence[Device] | None = None,
) -> RouteResult:
    """Rules first; the model only sees what the rules could not place."""
    ruled = route_command(text)

    if backend is None or ruled.intent is not Intent.CHAT:
        return ruled

    guessed = llm_route(text, backend, devices)
    if guessed is None:
        # Distinguishes "model declined/unreachable" from "rules chose chat".
        ruled.source = "llm_failed"
        return ruled

    return guessed
