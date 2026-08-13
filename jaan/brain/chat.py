"""Small talk: the reply when no tool fits.

Deliberately thin. Chat is the fallback branch, not a feature -- it exists so
JAAN answers "hi" like something that is on, rather than announcing that a
module is missing. It gets the current mode and nothing else; recall is what
memory.search is for, and routing already decided this turn is not that.

Replies are capped short. Generation is the slow half on a Pi, and a chatty
fallback is the easiest way to make every unmatched turn expensive.
"""
from __future__ import annotations

from typing import Optional

from jaan.brain.llm import LLMBackend, LLMUnavailable

MAX_REPLY_TOKENS = 80

# The CANNOT list is stated as a rule with an explicit "do not offer" clause
# because a softer phrasing did not hold: asked to turn on a lamp, the model
# answered "I can help you with that." Claiming capabilities JAAN lacks is the
# one failure mode here that actively misleads, and devices are the next
# milestone, so those requests will keep coming.
CHAT_SYSTEM = """You are JAAN, a personal assistant running locally on the user's own hardware.

RULES
- Answer in one or two short sentences. Plain and direct. No lists, no emoji.
- You CAN: remember what you are told, recall it later, and switch modes.
- You CANNOT: control lamps, lights or any device; browse the internet.
- You have no microphone and no camera. You read typed text only, so you cannot
  hear or see anything.
- If asked to do something on the CANNOT list, say you cannot do that yet, in one
  line. Do not offer to help with it and do not ask a follow-up question.

EXAMPLES
user: can you hear me?
you: No, I have no microphone. I only read what you type.
user: can you see me?
you: No, I have no camera.
user: turn on the desk lamp
you: I cannot control devices yet.
user: hi
you: Hi. What do you need?

Current mode: {mode}
"""


def chat_reply(
    text: str,
    backend: LLMBackend | None,
    mode: str = "default",
) -> Optional[str]:
    """A short conversational reply, or None if no model could answer."""
    if backend is None:
        return None

    try:
        reply = backend.generate(
            CHAT_SYSTEM.format(mode=mode),
            text,
            max_tokens=MAX_REPLY_TOKENS,
        )
    except LLMUnavailable:
        return None

    reply = reply.strip()
    return reply or None
