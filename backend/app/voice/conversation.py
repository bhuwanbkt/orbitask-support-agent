"""What every voice option says and recognises, in one place (Deepgram and Gemini).

The cascade voice (Deepgram, via cascade.py) uses these directly in code. The Gemini relay says the same GREETING and
uses is_goodbye as a backup for its end_call tool, so the behaviour is the same spec on every voice.
"""

from __future__ import annotations

import re

_WORD = re.compile(r"[a-z0-9']+")


def is_echo(heard: str, spoken: str) -> bool:
    """Is this "speech" just Orbi's own reply coming back through the speakers?

    Live test on laptop speakers: Whisper transcribed Orbi's reply ("I can re…", "refund.", "I drafted.") as the
    customer, cutting Orbi off and even opening a ticket. Only used for speech that STARTED while Orbi was talking:
    mostly Orbi's own words means echo. Real interruptions ("wait, how much is it?") bring new words.
    """
    heard_words = _WORD.findall(heard.lower())
    if not heard_words:
        return True
    spoken_words = set(_WORD.findall(spoken.lower()))
    new = [w for w in heard_words if w not in spoken_words]
    # Echo brings back Orbi's words, maybe one misheard. Two new words, or one "wait"/"stop", is the customer, even
    # mixed with echo (live test: "can you please wait" over the greeting was judged echo by a ratio rule).
    return len(new) < 2 and not any(w in _INTERRUPT_WORDS for w in new)


# The same opening as the Gemini voice (voice_instructions): who Orbi is, that it's an AI, and the tip to type.
GREETING = ("Hi, I'm Orbi, Orbitask's AI assistant. I can help with billing, plans and your account, and for "
            "account changes I'll verify you first. If you'd rather not say personal details out loud, you can type "
            "them in the chat.")
GOODBYE = "Goodbye, and thanks for contacting Orbitask!"


def greeting(name: str | None = None, workspace: str | None = None, confirm_phrase: str | None = None) -> str:
    """The call's opening. Someone already verified in this chat (typed, then started a call) is told so, plus any
    change still waiting for their answer.

    Local test: after verifying and getting a refund preview in chat, the call opened with "for account changes I'll
    verify you first"; the customer began "You already had my…" and that fragment was taken as a no.
    """
    if not name:
        return GREETING
    first = name.split()[0]
    text = (f"Hi {first}, I'm Orbi, Orbitask's AI assistant. You're already verified for {workspace} in this chat, "
            "so you don't need to give your details again.")
    if confirm_phrase:
        text += (f" The change we discussed is still waiting for your answer: say \"{confirm_phrase}\" to go ahead, "
                 "or \"no\" to cancel it.")
    return text


async def opening_for(deps: object, session_id: str) -> str:
    """greeting() for this session: who is verified, and any change waiting for a yes."""
    identity = getattr(deps, "identity", None)
    current = identity.current(session_id) if identity is not None else None
    if current is None:
        return GREETING
    session = await deps.sessions.get(session_id)  # type: ignore[attr-defined]
    action = (session.pending_action or {}).get("action")
    phrase = None
    if action:
        from app.agent.router import CONFIRM_PHRASE  # local import: the agent package imports this module
        phrase = CONFIRM_PHRASE.get(action, "yes")
    return greeting(current.name, current.workspace_name, phrase)
_GOODBYE_WORDS = {"bye", "goodbye", "good", "that's", "thats", "that", "is", "all", "thanks", "thank", "you", "ok",
                  "okay", "no", "nope", "i'm", "im", "i", "am", "for", "now", "see", "ya", "then", "so", "alright",
                  "right", "cool", "great"}
_HOLD = re.compile(r"\b(wait|hold on|one (sec|second|moment|minute)|give me a (sec|second|moment|minute)|"
                   r"just a (sec|second|moment|minute)|let me (check|find|look)|i'?m (trying to talk|looking|checking)|"
                   r"hang on|pause)\b", re.I)
# One of these is the customer even if it's the only new word (live test: a real "Goodbye." said while Orbi was
# still talking was ignored as her echo, so the call only ended on the second try).
_INTERRUPT_WORDS = {"wait", "stop", "hold", "hang", "no", "sorry", "excuse", "pause", "bye", "goodbye", "yes", "yeah"}
HOLD_REPLY = "Sure, take your time. I'm listening."


def is_goodbye(text: str) -> bool:
    """The whole message is a goodbye ("Bye goodbye goodbye that's all", "No, I'm good, goodbye"), not a request
    that ends with one ("I want a refund, bye")."""
    words = _WORD.findall(text.lower())
    said_bye = any(w in ("bye", "goodbye") for w in words) or "that's all" in text.lower() or "that is all" in text.lower()
    return bool(words) and said_bye and all(w in _GOODBYE_WORDS for w in words)


def is_hold_request(text: str) -> bool:
    """ "Can you please wait?", "Hold on, I'm trying to talk": a pause, not a support question (live test: these got
    "I can only help with Orbitask questions"). Short messages only, so "wait, how much is it?" is still a question."""
    return bool(_HOLD.search(text)) and len(_WORD.findall(text)) <= 10 and "?" not in text.replace("wait?", "")


# Silence: one "are you still there?" after IDLE_PROMPT_S (counted from when Orbi finished speaking), then the call
# ends after another IDLE_END_S. 20 s felt pushy in live tests.
IDLE_PROMPT_S = 30.0
IDLE_END_S = 60.0
STILL_THERE = "Are you still there? Take your time, I'm here when you're ready."
SILENCE_ENDED = "The call ended after a long silence. You can keep going in chat."


def spoken_chat_reply(answer: str, confirm_phrase: str | None = None) -> str:
    """What to say aloud after the customer TYPED during a call (the reply itself is in the chat).

    Live Deepgram test: after typing their email the call went silent. A preview waiting for a yes is not read out
    (the exact figures are in the chat); anything else is said without formatting hints like "(INV-YYYY-NNNNNN)".
    """
    if confirm_phrase:
        return f"The details are in the chat. To go ahead, say: {confirm_phrase}. Or say no."
    text = re.sub(r"\*\*|__|`", "", answer)
    text = re.sub(r"\s*\((?:looks like|INV-|WS-)[^)]*\)", "", text)
    text = re.sub(r"\[S\d+\]", "", text)
    text = re.sub(r"\s*\(?(?:invoice\s+)?INV-\d{4}-\d{6}\)?", "", text)  # never read invoice numbers aloud
    return re.sub(r"\s{2,}", " ", text).strip()
