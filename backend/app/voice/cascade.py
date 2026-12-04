"""Cascade voice session: speech in -> speech-to-text -> the support agent -> text-to-speech out.

Shared by every cascade provider (today: Deepgram, in deepgram_pipeline.py, which adds its speech-to-text and voice).
It speaks the same WebSocket protocol to the browser as the Gemini relay, so the frontend doesn't know which
provider is behind it, and it follows the behaviour spec in conversation.py: greeting, interruptions, echo filter,
goodbye, hold, typed turns and the silence check.

* Every sentence the customer says goes to the agent: no voice model can answer on its own.
* The answer's first sentence is synthesized alone so the customer hears it while the rest is prepared.
* Barge-in: speech that isn't Orbi's own echo cancels the reply and tells the browser to drop its audio.
* Batch listening (this class): an energy VAD closes an utterance after ~700 ms of silence and the recording is
  transcribed. The streaming subclass (DeepgramStreamSession) replaces this with live transcription.
"""

from __future__ import annotations

import asyncio
import json
import logging
import time
import uuid
from collections.abc import Awaitable, Callable
from typing import Any

import httpx
import numpy as np

from app.agent.graph import run_turn
from app.agent.router import CONFIRM_PHRASE
from app.voice.audio import SAMPLE_RATE, EnergyVAD, b64_to_pcm16, pcm16_to_b64
from app.voice.conversation import (  # noqa: F401
    _WORD,
    GOODBYE,
    GREETING,
    HOLD_REPLY,
    IDLE_END_S,
    IDLE_PROMPT_S,
    SILENCE_ENDED,
    STILL_THERE,
    is_echo,
    is_goodbye,
    is_hold_request,
    opening_for,
    spoken_chat_reply,
)
from app.voice.text import split_for_speech

log = logging.getLogger("orbitask.voice.cascade")

ECHO_GRACE_S = 0.8  # speech starting this soon after Orbi stops can still be its echo
BARGE_CHECK_EVERY = 8    # while Orbi talks, check the latest speech about every 0.8 s ...
BARGE_CHECK_WINDOW = 12  # ... looking at the last ~1.2 s (Orbi's echo can start the "utterance" before the customer)
BARGE_CHECK_MAX = 10     # per utterance, to bound speech-to-text calls


VOICE_UNAVAILABLE = "Voice isn't available right now, so I've ended the call. You can keep going in chat."
MAX_HEARING_FAILURES = 2  # failed transcriptions in a row before the call is ended


class VoiceUnavailable(Exception):
    """The voice service can't be used (key rejected, account blocked or out of credit): end the call, keep chat."""


def service_refused(exc: BaseException) -> bool:
    """A 401/402/403 from the provider: retrying or falling back won't help."""
    status = getattr(getattr(exc, "response", None), "status_code", None)  # httpx and websockets errors both have it
    return status in (401, 402, 403)


SendJson = Callable[[dict[str, Any]], Awaitable[None]]


TIME_LIMIT_ENDED = "Voice time limit reached for this demo session. You can keep going in chat."


class CascadeVoiceSession:
    """Subclasses provide `http` (an httpx client for their API), `transcribe` and `synthesize`."""

    def __init__(self, container: Any, session_id: str, send: SendJson,
                 settings: Any = None, language: str = "en") -> None:
        self.c = container
        self.s = settings or container.deps.settings
        self.language = language  # speech-to-text is told the language (never guesses): the app's language setting
        self.session_id = session_id
        self.send = send
        self.vad = EnergyVAD()
        self.reply_task: asyncio.Task[None] | None = None
        self.playing_until = 0.0  # monotonic time when the browser finishes playing queued audio
        self.spoken_text = ""  # what Orbi is saying / just said (for the echo check)
        self.started_while_speaking = False
        self.barge_frames = 0          # frames since the last mid-speech echo check
        self.barge_checks = 0
        self.barge_in_flight = False
        self.barge_confirmed = False  # the customer (not Orbi's echo) is talking: they already interrupted Orbi
        self.last_activity = time.monotonic()  # the customer's last speech or typing (for "are you still there?")
        self.idle_prompted = False
        self.hearing_failures = 0
        self.ended = False
        self.http: httpx.AsyncClient | None = None

    @property
    def agent_busy(self) -> bool:
        return (self.reply_task is not None and not self.reply_task.done()) or time.monotonic() < self.playing_until

    async def start(self) -> None:
        """Called once the call is up (the streaming Deepgram voice opens its live connection here)."""

    async def end_unavailable(self, why: str) -> None:
        """The voice service failed in a way the call can't recover from: say so and hang up (chat still works).
        Live test: with a wrong key Orbi greeted in the browser's robot voice, then couldn't hear anything."""
        if self.ended:
            return
        self.ended = True
        log.warning("ending voice call: %s", why)
        await self.send({"type": "end", "reason": "unavailable", "message": VOICE_UNAVAILABLE})

    async def close(self) -> None:
        if self.reply_task and not self.reply_task.done():
            self.reply_task.cancel()
        if self.http is not None:
            await self.http.aclose()

    # ------------------------------------------------------------ input

    async def on_audio(self, b64: str) -> None:
        if self.ended:
            return
        frame = b64_to_pcm16(b64)
        event, utterance = self.vad.process(frame, agent_speaking=self.agent_busy)
        if event == "start" and not self.agent_busy:
            self.customer_active()
        if event == "start":
            self.started_while_speaking = self.agent_busy or time.monotonic() < self.playing_until + ECHO_GRACE_S
            self.barge_frames = self.barge_checks = 0
            self.barge_confirmed = False
            if self.agent_busy and self.s.voice_barge_in == "high":
                await self.barge_in()  # "high": stop at once (headphones); otherwise confirm it's not echo first
        elif (event is None and self.vad.speaking and self.started_while_speaking and self.agent_busy
              and not self.barge_confirmed):
            # While Orbi talks, its own echo keeps the "utterance" going until Orbi stops, so waiting for the end
            # meant interruptions never landed, and checking only the first 0.8 s heard only the echo (live tests
            # with Deepgram). Keep checking the latest speech while Orbi talks.
            self.barge_frames += 1
            if (self.barge_frames >= BARGE_CHECK_EVERY and not self.barge_in_flight
                    and self.barge_checks < BARGE_CHECK_MAX):
                self.barge_frames = 0
                self.barge_checks += 1
                self.barge_in_flight = True
                asyncio.create_task(self.check_barge_in(np.concatenate(self.vad._buffer[-BARGE_CHECK_WINDOW:])))
        elif event == "end" and utterance is not None and len(utterance) >= SAMPLE_RATE * 0.35:
            previous = self.reply_task
            during = self.started_while_speaking and not self.barge_confirmed
            self.reply_task = asyncio.create_task(self.respond(utterance, during_speech=during, previous=previous))

    def customer_active(self) -> None:
        self.last_activity = time.monotonic()
        self.idle_prompted = False

    async def idle_guard(self) -> None:
        """Same as the Gemini voice: one "are you still there?" after 30 s of silence, then hang up after 60 s more
        (live Deepgram test: Orbi just stayed quiet)."""
        while True:
            await asyncio.sleep(2)
            if self.agent_busy:
                continue
            quiet = time.monotonic() - max(self.last_activity, self.playing_until)
            if not self.idle_prompted and quiet > IDLE_PROMPT_S:
                self.idle_prompted = True
                self.reply_task = asyncio.create_task(self.speak(STILL_THERE, uuid.uuid4().hex[:12]))
            elif self.idle_prompted and quiet > IDLE_END_S:
                await self.send({"type": "end", "reason": "silence", "message": SILENCE_ENDED})
                return

    async def check_barge_in(self, snapshot: np.ndarray) -> None:
        try:
            text = await self.transcribe(snapshot)
        except Exception:  # noqa: BLE001 - a failed check just means no early interruption
            return
        finally:
            self.barge_in_flight = False
        if text and not is_echo(text, self.spoken_text) and self.agent_busy:
            self.barge_confirmed = True
            await self.barge_in()

    async def barge_in(self) -> None:
        if self.reply_task and not self.reply_task.done():
            self.reply_task.cancel()
        self.playing_until = 0.0
        await self.send({"type": "interrupt"})

    # ------------------------------------------------------------ provider calls

    async def _post_with_retry(self, url: str, **kwargs: Any) -> httpx.Response:
        for attempt in range(2):
            try:
                assert self.http is not None
                res = await self.http.post(url, **kwargs)
                if res.status_code in (429, 500, 502, 503, 504) and attempt == 0:
                    await asyncio.sleep(0.6)
                    continue
                res.raise_for_status()
                return res
            except (httpx.TimeoutException, httpx.TransportError):
                if attempt:
                    raise
                await asyncio.sleep(0.4)
        raise RuntimeError("unreachable")

    async def transcribe(self, utterance: np.ndarray) -> str:
        raise NotImplementedError

    async def synthesize(self, text: str) -> np.ndarray:
        raise NotImplementedError

    # ------------------------------------------------------------ turn

    async def respond(self, utterance: np.ndarray, during_speech: bool = False,
                      previous: asyncio.Task[None] | None = None) -> None:
        item_id = uuid.uuid4().hex[:12]
        try:
            text = await self.transcribe(utterance)
        except Exception as exc:  # noqa: BLE001
            log.warning("transcription failed: %r", exc)
            self.hearing_failures += 1
            if service_refused(exc) or self.hearing_failures >= MAX_HEARING_FAILURES:
                await self.end_unavailable(f"speech-to-text failed: {exc!r}")
            elif not during_speech:
                await self.send({"type": "error", "message": "I couldn't catch that. Could you say it again?"})
            return
        self.hearing_failures = 0
        if not text:
            return
        await self.handle_text(text, item_id, during_speech, previous)

    async def handle_text(self, text: str, item_id: str, during_speech: bool = False,
                          previous: asyncio.Task[None] | None = None) -> None:
        """One thing the customer said (already transcribed): echo check, goodbye, hold, or the agent's answer."""
        if during_speech:
            if is_echo(text, self.spoken_text):
                log.info("voice echo ignored: %r", text[:80])
                return
            # A real interruption: stop the reply that's playing, then answer this.
            if previous and previous is not asyncio.current_task() and not previous.done():
                previous.cancel()
            self.playing_until = 0.0
            await self.send({"type": "interrupt"})
        await self.send({"type": "user_transcript", "text": text})
        self.customer_active()
        if is_goodbye(text):
            await self.say_goodbye(item_id)
            return
        if is_hold_request(text):
            await self.speak(HOLD_REPLY, item_id)  # nothing for the agent to do; whatever was pending stays pending
            return
        await self.send({"type": "tool_start", "request": text})

        async def emit(event: dict[str, Any]) -> None:
            if event["type"] != "token":
                await self.send({"type": "agent_event", "event": event})

        try:
            final = await asyncio.wait_for(
                run_turn(self.c.deps, self.c.graph, self.session_id, text, "voice", emit=emit), timeout=45)
            answer = final.get("answer", "")
        except TimeoutError:
            answer = "Sorry, that's taking longer than expected. Could you try again, or continue in chat?"
        await self.send({"type": "tool_done"})
        await self.speak(answer, item_id)

    async def greet(self) -> None:
        await self.speak(await opening_for(getattr(self.c, "deps", None), self.session_id), uuid.uuid4().hex[:12])

    async def say_goodbye(self, item_id: str) -> None:
        """Like the Gemini voice's end_call: say goodbye, drop a change still waiting for a yes, hang up."""
        session = await self.c.deps.sessions.get(self.session_id)
        message = None
        if session and session.pending_action:
            session.pending_action = None
            await self.c.deps.sessions.save(session)
            message = "Call ended. The proposed change was cancelled, so nothing on your account changed."
        await self.speak(GOODBYE, item_id)
        await asyncio.sleep(max(0.0, self.playing_until - time.monotonic()))
        await self.send({"type": "end", "reason": "goodbye", **({"message": message} if message else {})})

    async def speak(self, answer: str, item_id: str) -> None:
        # At most 2 text-to-speech requests per answer: the first sentence alone for a fast start, then the rest.
        self.spoken_text = answer
        chunks = split_for_speech(answer)
        parts = [chunks[0], " ".join(chunks[1:])] if len(chunks) > 1 else chunks
        spoken = ""
        browser_tts = False
        cut_off = False
        try:
            for part in [p for p in parts if p]:
                await self.send({"type": "agent_transcript_delta", "text": (" " if spoken else "") + part, "item_id": item_id})
                spoken += (" " if spoken else "") + part
                if browser_tts:
                    await self.send({"type": "speak_text", "text": part, "item_id": item_id})
                    continue
                try:
                    audio = await self.synthesize(part)
                except Exception as exc:  # noqa: BLE001 - quota/outage: the browser's built-in voice takes over
                    if service_refused(exc):
                        # Key rejected: listening uses the same key, so the call can't work. Don't greet in the
                        # browser's voice and then hear nothing.
                        await self.end_unavailable(f"text-to-speech refused: {exc!r}")
                        return
                    log.warning("text-to-speech unavailable, using browser speech: %r", exc)
                    browser_tts = True
                    await self.send({"type": "speak_text", "text": part, "item_id": item_id,
                                     "reason": "tts_rate_limited" if "429" in str(exc) else "tts_unavailable"})
                    continue
                await self.stream_audio(audio, item_id)
        except asyncio.CancelledError:
            # Interrupted (barge-in, or they typed): the client already closed this bubble. A late "done" carrying
            # the old text landed on the NEXT reply's bubble (live Deepgram test: "No." showed the refund preview again).
            cut_off = True
            raise
        finally:
            if not cut_off:
                await self.send({"type": "agent_transcript_done", "text": spoken or answer, "item_id": item_id})
            if browser_tts:
                # Browser speech duration is unknown server-side; estimate ~15 chars/second so barge-in still works.
                self.playing_until = max(self.playing_until, time.monotonic()) + len(spoken) / 15

    async def stream_audio(self, audio: np.ndarray, item_id: str) -> None:
        """Send audio in 200 ms pieces and keep track of when playback will finish."""
        step = SAMPLE_RATE // 5
        now = time.monotonic()
        self.playing_until = max(self.playing_until, now) + len(audio) / SAMPLE_RATE
        for i in range(0, len(audio), step):
            await self.send({"type": "audio", "data": pcm16_to_b64(audio[i:i + step]), "item_id": item_id})
            await asyncio.sleep(0)  # let barge-in cancellation land between pieces


async def run_cascade_voice(ws: Any, container: Any, session_id: str, budget_s: float,
                            settings: Any, session_cls: type[CascadeVoiceSession], provider_label: str) -> None:
    s = settings or container.deps.settings
    stored = await container.deps.sessions.get(session_id)

    async def send(msg: dict[str, Any]) -> None:
        await ws.send_text(json.dumps(msg))

    session = session_cls(container, session_id, send, s,
                                                stored.language if stored else "en")
    await session.start()
    await send({"type": "ready", "provider": provider_label, "model": f"{s.resolved_voice_stt_model} + {s.resolved_voice_model}",
                "budget_s": int(budget_s)})
    deadline = time.monotonic() + budget_s
    session.reply_task = asyncio.create_task(session.greet())  # same opening as the Gemini voice
    idle = asyncio.create_task(session.idle_guard())
    try:
        while True:
            timeout = deadline - time.monotonic()
            if timeout <= 0:
                await send({"type": "end", "reason": "time_limit", "message": TIME_LIMIT_ENDED})
                return
            msg = await asyncio.wait_for(ws.receive_json(), timeout=timeout)
            kind = msg.get("type")
            if kind == "audio" and msg.get("data"):
                await session.on_audio(msg["data"])
            elif kind == "activity":
                session.customer_active()  # typing in the chat during the call isn't silence
            elif kind == "chat_turn" and msg.get("answer"):
                # They typed in the chat during the call: say the reply (or point to a preview), like the Gemini voice.
                session.customer_active()
                phrase = CONFIRM_PHRASE.get(str(msg.get("pending_action") or ""))
                if session.reply_task and not session.reply_task.done():
                    session.reply_task.cancel()
                    session.playing_until = 0.0
                    await send({"type": "interrupt"})  # stop the old audio and close its bubble before the new reply
                session.reply_task = asyncio.create_task(session.speak(
                    spoken_chat_reply(str(msg["answer"])[:1500], phrase), uuid.uuid4().hex[:12]))
            elif kind == "stop_speaking":
                await session.barge_in()  # the Stop button: works even when the mic is muted for browser speech
            elif kind == "stop":
                return
            # "truncate" is a no-op here: the cascade has no model-side audio memory to trim.
    except TimeoutError:
        await send({"type": "end", "reason": "time_limit", "message": TIME_LIMIT_ENDED})
    finally:
        idle.cancel()
        await session.close()
