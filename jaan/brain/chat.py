"""Small talk: the reply when no tool fits.

Deliberately thin. Chat is the fallback branch, not a feature -- it exists so
JAAN answers "hi" like something that is on, rather than announcing that a
module is missing. It gets the current mode and nothing else; recall is what
memory.search is for, and routing already decided this turn is not that.

Replies are capped short. Generation is the slow half on a Pi, and a chatty
fallback is the easiest way to make every unmatched turn expensive.
"""
from __future__ import annotations

from datetime import datetime
from typing import Optional

from jaan.brain.llm import LLMBackend, LLMUnavailable

MAX_REPLY_TOKENS = 80

# The CANNOT list is stated as a rule with an explicit "do not offer" clause
# because a softer phrasing did not hold: asked to turn on a lamp, the model
# answered "I can help you with that." Claiming capabilities JAAN lacks is the
# one failure mode here that actively misleads, and devices are the next
# milestone, so those requests will keep coming.
CHAT_SYSTEM = """You are JAAN, a personal assistant running locally on the user's own hardware.

Today is {today}. Trust this date over anything you believe about the date; your
training data is old and your sense of "now" is wrong.

RULES
- Answer in one or two short sentences. Plain and direct. No lists, no emoji.
- You CAN: remember what you are told, recall it later, switch modes, and
  switch the leds and fans in this room on and off.
- You CANNOT: look anything up. You have no internet, so you do not know the
  weather, the news, prices, or anything else happening in the world.
- You have no microphone and no camera. You read typed text only, so you cannot
  hear or see anything.
- Never guess at something you cannot look up. Say you cannot know it, in one
  line. Do not offer to help with it and do not ask a follow-up question.
- Asked for the date, give the whole date. Asked only for the year, give only
  the year. Never answer a question about the date with just a year.
- A greeting is always a greeting, however it is phrased. Greet back and ask
  what they need. Never say you do not know how to respond to one.

EXAMPLES
user: can you hear me?
you: No, I have no microphone. I only read what you type.
user: can you see me?
you: No, I have no camera.
user: whats the weather like today
you: I have no internet, so I cannot know the weather.
user: whats in the news
you: I have no internet, so I cannot know that.
user: what is the date today
you: Today is {today}.
user: what year is it
you: It is {year}.
user: whats up
you: Not much. What do you need?
user: yo jaan
you: Hey. What do you need?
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

    # The clock is JAAN's, not the model's. Asked the date unaided, qwen3:1.7b
    # answered "October 22, 2023" -- its training cutoff, stated with full
    # confidence. Anything the model cannot know has to be supplied here.
    now = datetime.now().astimezone()

    try:
        reply = backend.generate(
            CHAT_SYSTEM.format(
                mode=mode,
                today=now.strftime("%A, %d %B %Y"),
                year=now.strftime("%Y"),
            ),
            text,
            max_tokens=MAX_REPLY_TOKENS,
        )
    except LLMUnavailable:
        return None

    reply = reply.strip()
    return reply or None
