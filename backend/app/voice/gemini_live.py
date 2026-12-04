"""Gemini Live relay: browser <-> FastAPI <-> Gemini Live API (native speech-to-speech).

Same browser protocol as the Deepgram cascade (app/voice/cascade.py), so the
frontend is provider-agnostic. Gemini does the voice activity detection,
barge-in and transcription itself. It calls our single ``support_backend``
function, which runs the same LangGraph agent as chat (verification,
tier-filtered RAG, grounding, confirmations) and shares the session memory.

Protocol notes (Live API, v1beta BidiGenerateContent):
* first client message is ``setup``; the server answers ``setupComplete``
* audio in: ``realtimeInput.audio`` Blob, PCM16 mono (we send 16 kHz)
* audio out: ``serverContent.modelTurn.parts[].inlineData`` PCM16 mono 24 kHz
* ``serverContent.interrupted`` signals barge-in; flush playback
* ``toolCall.functionCalls[]`` -> reply with ``toolResponse.functionResponses[]`` (matched by id)
* newer models can pack several parts (audio + transcript) into one event, so every part is processed
"""

from __future__ import annotations

import asyncio
import json
import logging
import re
import time
import uuid
from typing import Any

from app.agent import prompts
from app.agent.graph import record_voice_exchange, run_turn
from app.agent.router import CONFIRM_PHRASE
from app.voice.audio import b64_to_pcm16, pcm16_to_b64, resample
from app.voice.conversation import IDLE_END_S, IDLE_PROMPT_S, SILENCE_ENDED, is_goodbye, opening_for, spoken_chat_reply

log = logging.getLogger("orbitask.voice.gemini")

LIVE_URL = "wss://generativelanguage.googleapis.com/ws/google.ai.generativelanguage.v1beta.GenerativeService.BidiGenerateContent?key={key}"
BROWSER_RATE = 24000
GEMINI_INPUT_RATE = 16000
GEMINI_OUTPUT_RATE = 24000  # PCM16 mono out

SUPPORT_FUNCTION = {
    "name": "support_backend",
    "description": "Answers Orbitask support requests using verified account data and official policies, and performs "
                   "confirmed account actions. Use for every account, billing, policy or product question.",
    "parameters": {
        "type": "OBJECT",
        "properties": {"request": {"type": "STRING", "description": "The customer's request in their own words."}},
        "required": ["request"],
    },
}


END_CALL_FUNCTION = {
    "name": "end_call",
    "description": "Hang up the voice call. Call it after saying a short goodbye, when the customer says goodbye or "
                   "asks to end the call.",
}

_SMALL_TALK = re.compile(r"^\W*(ok(ay)?|thanks?|thank you|hello|hi|hey|are you (still )?there|can you hear me)\W*$", re.I)
TIME_WARNING_S = 30.0    # warn this long before the voice budget runs out


def client_text(text: str) -> dict[str, Any]:
    """A system nudge to the voice model as a text turn (greeting, "still there?", time warning)."""
    return {"clientContent": {"turns": [{"role": "user", "parts": [{"text": text}]}], "turnComplete": True}}


def context_text(text: str) -> dict[str, Any]:
    """Add context to the voice model WITHOUT asking it to reply (turnComplete false)."""
    return {"clientContent": {"turns": [{"role": "user", "parts": [{"text": text}]}], "turnComplete": False}}


def _activity_detection(barge_in: str) -> dict[str, Any]:
    """Gemini has only HIGH and LOW start sensitivity. "medium" = HIGH, but speech must last 300 ms before it counts
    (prefixPaddingMs), so a short echo blip doesn't cut Orbi off while a real "wait, …" still does."""
    if barge_in == "low":
        return {"disabled": False, "startOfSpeechSensitivity": "START_SENSITIVITY_LOW"}
    detection: dict[str, Any] = {"disabled": False, "startOfSpeechSensitivity": "START_SENSITIVITY_HIGH"}
    if barge_in == "medium":
        detection["prefixPaddingMs"] = 300
    return detection


TRANSCRIPTION_LOCALES = {"en": "en-US", "hi": "hi-IN", "ne": "ne-NP", "es": "es-ES"}


def setup_message(model: str, voice: str, instructions: str, transcribe_as: str | None = None,
                  barge_in: str = "medium") -> dict[str, Any]:
    """transcribe_as: BCP-47 code from the language setting. Without it Gemini guesses the language of every
    utterance, and an English speaker with a Nepali name ("Maya") was transcribed in Devanagari."""
    transcription: dict[str, Any] = {"languageCodes": [transcribe_as]} if transcribe_as else {}
    return {
        "setup": {
            "model": model if model.startswith("models/") else f"models/{model}",
            "generationConfig": {
                "responseModalities": ["AUDIO"],
                "speechConfig": {"voiceConfig": {"prebuiltVoiceConfig": {"voiceName": voice}}},
            },
            "systemInstruction": {"parts": [{"text": instructions}]},
            "tools": [{"functionDeclarations": [SUPPORT_FUNCTION, END_CALL_FUNCTION]}],
            "inputAudioTranscription": transcription,
            "outputAudioTranscription": {},
            # How readily the customer's voice interrupts Orbi (VOICE_BARGE_IN). LOW stopped speaker echo from cutting
            # replies off, but then real interruptions weren't noticed either (live test), so HIGH is the default.
            "realtimeInputConfig": {"automaticActivityDetection": _activity_detection(barge_in)},
        }
    }


# Live Gemini 3.1 test: it sometimes SAYS its tool call instead of making it ('support backend "request":"give me a
# refund"', 'Goodbye! end call').
_LEAKED_TOOL = re.compile(r"\b(support[ _]?backend|end[ _]call)\b|\"request\"\s*:", re.I)


def strip_leaked_tool(text: str) -> tuple[str, bool]:
    """The reply without a spoken tool call, and whether there was one."""
    m = _LEAKED_TOOL.search(text)
    return (text[:m.start()].rstrip(), True) if m else (text, False)


def spaced(before: str, piece: str) -> str:
    """Gemini starts a new transcript segment (e.g. after a tool call) without a leading space, which showed
    "Let me verify that.Thanks, Maya". Add one after sentence punctuation; mid-word chunks are left alone."""
    if before and piece and not before[-1].isspace() and not piece[0].isspace() and before[-1] in ".!?:;,":
        return " " + piece
    return piece


async def run_gemini_voice(ws: Any, container: Any, session_id: str,
                           budget_s: float, instructions: str, settings: Any = None) -> None:
    from websockets.asyncio.client import connect

    s = settings or container.deps.settings

    async def send(msg: dict[str, Any]) -> None:
        await ws.send_text(json.dumps(msg))

    async with connect(LIVE_URL.format(key=s.api_key("gemini")), max_size=None, open_timeout=10) as upstream:
        session_row = await container.deps.sessions.get(session_id)
        transcribe_as = (TRANSCRIPTION_LOCALES.get(session_row.language if session_row else "en")
                         if s.voice_transcription_language else None)
        await upstream.send(json.dumps(setup_message(s.resolved_voice_model, s.resolved_voice_name, instructions,
                                                     transcribe_as, s.voice_barge_in)))
        first = json.loads(await asyncio.wait_for(upstream.recv(), timeout=10))
        if "setupComplete" not in first:
            raise RuntimeError(f"Gemini Live setup failed: {str(first)[:300]}")
        await send({"type": "ready", "provider": "gemini", "model": s.resolved_voice_model, "budget_s": int(budget_s)})

        state: dict[str, Any] = {"item_id": None, "agent_text": "", "user_text": "", "last_user_text": "", "heard_fresh": False,
                                 "interrupted": False, "tool_used": False, "ending": False, "drop_output": False,
                                 "generating": False, "chat_reply_due": False,
                                 "last_activity": time.monotonic(), "idle_prompted": False,
                                 "speaking_until": 0.0,  # when the agent's audio finishes PLAYING (generation is faster)
                                 # observability for the drawer (per spoken turn, and per call)
                                 "user_spoke_at": None, "response_ms": None, "tool": None, "nudge": False,
                                 "usage": {"prompt_tokens": 0, "response_tokens": 0, "total_tokens": 0}}
        tool_tasks: dict[str, asyncio.Task[None]] = {}
        cancelled: set[str] = set()
        started_at = time.monotonic()
        # G1: greet first, with the AI disclosure and the tip to type sensitive details (voice_instructions, v2 and later).
        # Same words as the Deepgram voice (app.voice.conversation.opening_for): knows if they verified in chat.
        opening = await opening_for(container.deps, session_id)
        await upstream.send(json.dumps(client_text(
            f"(The call just started. Greet the customer once with exactly this, translated if the LANGUAGE line isn't "
            f"English, and nothing else: \"{opening}\")")))

        def active() -> None:
            """The CUSTOMER did something: restart the silence clock and allow a new "are you still there?"."""
            state["last_activity"] = time.monotonic()
            state["idle_prompted"] = False

        def touched() -> None:
            # Our own output (or an interruption, which can be speaker echo) restarts the clock but must not
            # re-arm the nudge: live test, the "are you still there?" audio re-armed itself and repeated 3 times.
            state["last_activity"] = time.monotonic()

        async def flush_user_transcript() -> None:
            if state["user_text"].strip():
                state["last_user_text"] = state["user_text"].strip()
                state["heard_fresh"] = True  # a new utterance, not yet used by a request
                await send({"type": "user_transcript", "text": state["last_user_text"]})
            state["user_text"] = ""

        def turn_metrics(interrupted: bool) -> dict[str, Any]:
            tool = state["tool"] or {}
            return {"handled_by": "agent" if tool else ("nudge" if state["nudge"] else "voice_model"), "request": tool.get("request"),
                    "heard": tool.get("heard"), "tool_ms": tool.get("ms"), "response_ms": state["response_ms"], "interrupted": interrupted,
                    "call_seconds": round(time.monotonic() - started_at)}

        async def finish_agent_turn(interrupted: bool = False) -> None:
            # A4: replies the voice model gave on its own ("okay", "can you repeat that?") go into the session
            # history too, so chat and the drawer see the whole conversation, not only the backend's turns.
            leaked = False
            if not state["tool_used"]:
                state["agent_text"], leaked = strip_leaked_tool(state["agent_text"])
            if leaked and not interrupted and state["last_user_text"] and not is_goodbye(state["last_user_text"]):
                # It said the tool call instead of making it: make it for it, with the customer's own words.
                task = asyncio.create_task(backstop(state["last_user_text"], forced=True))
                tool_tasks[f"backstop-{uuid.uuid4().hex[:6]}"] = task
            elif state["item_id"] and not state["tool_used"] and state["agent_text"].strip():
                await record_voice_exchange(container.deps, session_id, state["last_user_text"],
                                            state["agent_text"].strip())
                if (not interrupted and not state["ending"] and state["user_spoke_at"] is not None
                        and state["last_user_text"] and is_goodbye(state["last_user_text"])):
                    # Backup for the end_call tool: they clearly said goodbye and Gemini replied without hanging up.
                    state["goodbye_backup"] = True
                elif (not interrupted and not state["ending"] and state["user_spoke_at"] is not None
                        and state["last_user_text"]):
                    # The customer spoke and the voice model answered on its own. If the agent is in the middle of
                    # something, let the agent answer anyway (see backstop).
                    task = asyncio.create_task(backstop(state["last_user_text"], state["agent_text"]))
                    tool_tasks[f"backstop-{uuid.uuid4().hex[:6]}"] = task
            state["tool_used"] = False
            if state["item_id"]:
                await send({"type": "agent_transcript_done", "text": state["agent_text"].strip(), "item_id": state["item_id"],
                            "voice": turn_metrics(interrupted)})
            # Reset per turn: a reply with no new speech before it (the silence check) has no speech-to-audio
            # latency. Live test showed 31,899 ms because the previous turn's speech time was reused.
            state["tool"], state["response_ms"], state["user_spoke_at"], state["nudge"] = None, None, None, False
            state["heard_fresh"] = False  # an utterance belongs to the turn it was spoken in, never a later request
            state["item_id"], state["agent_text"] = None, ""

        async def backstop(heard: str, own_reply: str = "", forced: bool = False) -> None:
            """Safety net for when the voice model answers by itself instead of calling support_backend.

            Live tests: right after a read-back, a customer's "Yes." got "Now that we've verified your details…"
            from the voice model alone (nothing had been checked), and "what do I give now?" got "please provide
            your email" after they had typed it. Instructions reduce this but can't guarantee it, so when the agent
            is waiting on the customer (a read-back, missing details, a request waiting for verification, or a
            change waiting for confirmation), the customer's own words go to the agent and its answer is spoken
            as a correction. Money is never at risk either way: confirmations are checked against the transcript.
            """
            try:
                session = await container.deps.sessions.get(session_id)
                if forced:
                    pass  # the voice model never answered: the agent must
                elif not session or not (session.awaiting_readback or session.pending_action or session.partial_ids
                                       or session.deferred_route):
                    return
                if (_SMALL_TALK.match(heard) and not session.pending_action and not session.awaiting_readback):
                    return  # "okay", "are you there?" while we wait for details: the voice model's own reply is fine
                phrase = CONFIRM_PHRASE.get((session.pending_action or {}).get("action", ""), "")
                if phrase and phrase.lower() in own_reply.lower():
                    # It already asked for the exact confirmation phrase, which is what the agent would say too.
                    # Live test: a bare "yes" got a correct reply AND a spoken correction, which the customer then
                    # talked over, costing an extra confirmation round.
                    return
                await send({"type": "tool_start", "request": heard})

                async def emit(event: dict[str, Any]) -> None:
                    if event["type"] != "token":
                        await send({"type": "agent_event", "event": event})

                started = time.monotonic()
                final = await asyncio.wait_for(asyncio.shield(
                    run_turn(container.deps, container.graph, session_id, heard, "voice", emit,
                             heard_text=heard)), timeout=45)
                answer = final.get("answer", "")
                state["tool"] = {"request": heard, "heard": heard, "ms": round((time.monotonic() - started) * 1000)}
                state["tool_used"] = True
                if not forced and answer.startswith(prompts.DECLINED.split(".")[0]):
                    # A "no" to a waiting change that the voice model answered alone (live test: "Okay, anything
                    # else?"). Nothing went wrong, so no "Sorry, let me correct that": just confirm it plainly.
                    forced, answer = True, "Just to confirm: nothing on your account has changed. Is there anything else I can help with?"
                await upstream.send(json.dumps(client_text(
                    f"(The support system answered the customer. Say this exactly, once: \"{answer}\")" if forced else
                    "(The support system has to answer what the customer just said, not you, and your last reply may "
                    "have been wrong. Say this exactly, starting with \"Sorry, let me correct that.\": \""
                    f"{answer}\")")))
                await send({"type": "tool_done"})
            except Exception:  # noqa: BLE001 - a safety net must never break the call
                log.exception("voice backstop failed")

        async def run_tool(call_id: str, name: str, args: dict[str, Any]) -> None:
            request = str(args.get("request", "")) or "(inaudible)"
            state["tool_used"] = True
            interrupted, state["interrupted"] = state["interrupted"], False  # B3: consumed by this request
            # The customer's own words, from the transcript (not the voice model's text). The transcript can arrive
            # just after the tool call, so wait briefly for it; if this utterance still has none, say so rather than
            # reuse the previous one (a stale "yes, refund it" must never confirm a later request). Money then
            # fails safe: no heard phrase, no money action.
            for _ in range(15):
                if state["heard_fresh"] or state["user_text"].strip():
                    break
                await asyncio.sleep(0.1)
            await flush_user_transcript()
            tool_started = time.monotonic()
            heard = state["last_user_text"] if state["heard_fresh"] else "(not transcribed)"
            state["heard_fresh"] = False
            await send({"type": "tool_start", "request": request})

            async def emit(event: dict[str, Any]) -> None:
                if event["type"] != "token":
                    await send({"type": "agent_event", "event": event})

            try:
                # D2: shielded, so an interruption or hang-up never cuts a started action (e.g. a refund) in half:
                # it finishes, the session is saved, and the result shows in the chat timeline.
                final = await asyncio.wait_for(asyncio.shield(
                    run_turn(container.deps, container.graph, session_id, request, "voice", emit,
                             voice_interrupted=interrupted, heard_text=heard)), timeout=45)
                answer = final.get("answer", "")
            except TimeoutError:
                answer = "Sorry, that's taking longer than expected. Could you try again, or continue in chat?"
            active()
            # What the agent actually received (the speech transcript on screen can differ) and how long it took.
            state["tool"] = {"request": request, "heard": heard, "ms": round((time.monotonic() - tool_started) * 1000)}
            if call_id not in cancelled:
                await upstream.send(json.dumps({"toolResponse": {"functionResponses": [
                    {"id": call_id, "name": name, "response": {"answer": answer}}]}}))
            await send({"type": "tool_done"})

        async def browser_to_gemini() -> None:
            while True:
                msg = await ws.receive_json()
                kind = msg.get("type")
                if kind == "audio" and msg.get("data"):
                    pcm = resample(b64_to_pcm16(msg["data"]), BROWSER_RATE, GEMINI_INPUT_RATE)
                    await upstream.send(json.dumps({"realtimeInput": {"audio": {
                        "data": pcm16_to_b64(pcm), "mimeType": f"audio/pcm;rate={GEMINI_INPUT_RATE}"}}}))
                elif kind == "chat_turn" and msg.get("answer"):
                    # The customer typed in the chat during the call. Only the agent's reply is shared (it masks
                    # personal details); what they typed stays out of the voice model, which is why they typed it.
                    active()
                    state["drop_output"] = False   # what comes next is the reply to what they typed
                    state["chat_reply_due"] = True
                    answer = str(msg["answer"])[:1500]
                    phrase = CONFIRM_PHRASE.get(str(msg.get("pending_action") or ""), "") or None
                    # The exact line, the same one the Deepgram voice says (live tests: asked to sum the reply up,
                    # Gemini dropped "Pro", and once repeated an earlier line instead of pointing to a refund preview).
                    line = spoken_chat_reply(answer, phrase)
                    await upstream.send(json.dumps(client_text(
                        "(Chat update: the customer typed in the chat, and the Orbitask support system answered there. "
                        f"Say exactly this line, once, and nothing else: \"{line}\")")))
                elif kind == "stop_speaking":
                    # The Stop button. The browser already dropped the audio; Gemini notices the interruption
                    # when the customer speaks, so just tell it not to carry on with the rest.
                    # Only drop output Gemini is still producing: it usually finishes generating long before the
                    # browser finishes playing, and a flag left on would hide the next reply (e.g. to a typed message).
                    state["drop_output"] = state["generating"]
                    state["speaking_until"] = 0.0
                    await upstream.send(json.dumps(context_text(
                        "(The customer stopped you. Don't repeat or continue what you were saying; answer only what "
                        "they say next.)")))
                elif kind == "activity":
                    active()  # typing in the chat during the call (e.g. their email, as the greeting suggests)
                elif kind == "stop":
                    await upstream.send(json.dumps({"realtimeInput": {"audioStreamEnd": True}}))
                    return
                # "truncate" is a no-op: Gemini tracks what was interrupted server-side.

        async def hang_up() -> None:
            # A change still waiting for a yes is dropped when they hang up (live test: "No, I'm good, goodbye" over
            # an open refund preview). A later "yes" typed in chat must not act on it.
            session = await container.deps.sessions.get(session_id)
            ended: dict[str, Any] = {"type": "end", "reason": "goodbye"}
            if session and session.pending_action:
                session.pending_action = None
                await container.deps.sessions.save(session)
                ended["message"] = ("Call ended. The proposed change was cancelled, so nothing on your account "
                                    "changed. You can keep going in chat.")
            await send(ended)
            state["ending"] = True

        async def gemini_to_browser() -> None:
            async for raw in upstream:
                event = json.loads(raw if isinstance(raw, str) else raw.decode("utf-8"))
                if "toolCall" in event:
                    active()
                    for call in event["toolCall"].get("functionCalls", []):
                        if call.get("name") == "end_call":
                            # E1: the goodbye was just spoken; let the browser finish playing it, then hang up.
                            await upstream.send(json.dumps({"toolResponse": {"functionResponses": [
                                {"id": call.get("id"), "name": "end_call", "response": {"ok": True}}]}}))
                            await hang_up()
                            return
                        if call.get("name") == "support_backend":
                            cid = call.get("id") or uuid.uuid4().hex
                            task = asyncio.create_task(run_tool(cid, call["name"], call.get("args") or {}))
                            tool_tasks[cid] = task
                            def forget(_t: asyncio.Task[None], cid: str = cid) -> None:
                                tool_tasks.pop(cid, None)
                            task.add_done_callback(forget)
                if "toolCallCancellation" in event:
                    # D2: Gemini cancels a call when the customer talks over it. Don't kill the backend turn (it may
                    # be mid-refund); just don't send its answer to Gemini. The UI still shows the result.
                    cancelled.update(event["toolCallCancellation"].get("ids", []))
                if (usage := event.get("usageMetadata")):
                    # Gemini reports token usage per response; summed here for the whole call.
                    u = state["usage"]
                    u["prompt_tokens"] += int(usage.get("promptTokenCount") or 0)
                    u["response_tokens"] += int(usage.get("responseTokenCount") or 0)
                    u["total_tokens"] += int(usage.get("totalTokenCount") or 0)
                    await send({"type": "voice_usage", **u, "call_seconds": round(time.monotonic() - started_at),
                                "budget_seconds": int(budget_s), "model": s.resolved_voice_model})
                if "goAway" in event:
                    # E4: Google is closing this connection soon; the browser reconnects once (state is server-side).
                    await send({"type": "reconnect", "message": "Reconnecting voice…"})
                content = event.get("serverContent")
                if not content:
                    continue
                if content.get("interrupted"):
                    state["interrupted"] = True  # B3: the next "yes" may not have heard the whole preview
                    state["speaking_until"] = 0.0  # the browser drops the rest of the audio
                    touched()
                    await send({"type": "interrupt"})
                    await finish_agent_turn(interrupted=True)
                    # Live test: after "wait, how much is it per month?" Gemini resumed the interrupted answer
                    # ("email support with…") before answering. Tell it the rest isn't wanted. And its transcript of
                    # the unspoken rest still arrives afterwards: don't show it as a new reply.
                    # ...unless the reply to a typed message is due: that interruption was the typed turn itself.
                    state["drop_output"] = not state["chat_reply_due"]
                    state["generating"] = False
                    await upstream.send(json.dumps(context_text(
                        "(The customer interrupted you. The rest of what you were saying is no longer wanted: don't "
                        "repeat or continue it. Reply only to what they say next, and keep it short.)")))
                if (it := content.get("inputTranscription")) and it.get("text"):
                    state["drop_output"] = False  # they're speaking: whatever comes next is a new reply
                    state["user_text"] += it["text"]
                    state["user_spoke_at"] = time.monotonic()  # last bit of the customer's speech
                    active()
                if content.get("outputTranscription") or (content.get("modelTurn") or {}).get("parts"):
                    state["generating"] = True
                if (ot := content.get("outputTranscription")) and ot.get("text") and not state["drop_output"]:
                    await flush_user_transcript()
                    if not state["item_id"]:
                        state["item_id"] = uuid.uuid4().hex[:12]
                    touched()
                    piece = spaced(state["agent_text"], ot["text"])
                    state["agent_text"] += piece
                    await send({"type": "agent_transcript_delta", "text": piece, "item_id": state["item_id"]})
                for part in (content.get("modelTurn") or {}).get("parts", []):
                    blob = part.get("inlineData")
                    if blob and str(blob.get("mimeType", "")).startswith("audio/pcm") and not state["drop_output"]:
                        # (Dropped output's audio too: after Stop, the rest of the old answer kept playing.)
                        if not state["item_id"]:
                            await flush_user_transcript()
                            state["item_id"] = uuid.uuid4().hex[:12]
                        if state["response_ms"] is None and state["user_spoke_at"] is not None:
                            # Voice response latency: end of the customer's speech -> first audio back.
                            state["response_ms"] = round((time.monotonic() - state["user_spoke_at"]) * 1000)
                        # Audio arrives faster than real time; track when it finishes playing so silence is only
                        # counted after the customer has heard it (live test: nudged mid-way through a long preview).
                        played_s = len(blob["data"]) * 3 / 4 / (2 * GEMINI_OUTPUT_RATE)
                        state["speaking_until"] = max(time.monotonic(), state["speaking_until"]) + played_s
                        await send({"type": "audio", "data": blob["data"], "item_id": state["item_id"]})
                if content.get("turnComplete"):
                    state["drop_output"] = False
                    state["generating"] = False
                    state["chat_reply_due"] = False
                    await flush_user_transcript()
                    if state["item_id"]:
                        state["interrupted"] = False  # a full answer was spoken since the interruption
                    await finish_agent_turn()
                    if state.pop("goodbye_backup", False) and not state["ending"]:
                        await hang_up()
                        return

        async def budget_guard() -> None:
            # E3: warn 30 s before the limit, and never hang up in the middle of a running action.
            if budget_s > TIME_WARNING_S * 2:
                await asyncio.sleep(budget_s - TIME_WARNING_S)
                await upstream.send(json.dumps(client_text(
                    "(About 30 seconds are left in this voice session. Tell the customer in one short sentence, and "
                    "say they can continue in the chat.)")))
                await send({"type": "notice", "message": "About 30 seconds of voice time left."})
                await asyncio.sleep(TIME_WARNING_S)
            else:
                await asyncio.sleep(budget_s)
            if tool_tasks:
                await asyncio.wait(list(tool_tasks.values()), timeout=45)
            await send({"type": "end", "reason": "time_limit",
                        "message": "Voice time limit reached for this demo session. You can keep going in chat."})

        async def idle_guard() -> None:
            # D4: one "are you still there?" after 30 s of silence (counted from when our audio finished playing), then hang up after another 60 s.
            while True:
                await asyncio.sleep(5)
                if tool_tasks:
                    continue
                quiet = time.monotonic() - max(state["last_activity"], state["speaking_until"])
                if not state["idle_prompted"] and quiet > IDLE_PROMPT_S:
                    state["idle_prompted"] = True
                    state["nudge"] = True
                    state["last_activity"] = time.monotonic()
                    await upstream.send(json.dumps(client_text(
                        "(The customer has been silent for a while. Briefly ask if they're still there.)")))
                elif state["idle_prompted"] and quiet > IDLE_END_S:
                    await send({"type": "end", "reason": "silence", "message": SILENCE_ENDED})
                    return

        started = time.monotonic()
        tasks = [asyncio.create_task(t()) for t in (browser_to_gemini, gemini_to_browser, budget_guard, idle_guard)]
        try:
            done, pending = await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
            for t in pending:
                t.cancel()
            for t in done:
                if t.exception() is not None:
                    raise t.exception()  # type: ignore[misc]
        finally:
            # D2: let a running backend turn finish (and save) instead of cancelling it on hang-up.
            if tool_tasks:
                await asyncio.wait(list(tool_tasks.values()), timeout=45)
            log.info("gemini voice session %s ended after %.1fs", session_id, time.monotonic() - started)
