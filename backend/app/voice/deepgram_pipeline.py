"""Deepgram voice: Nova-3 speech-to-text -> the support agent -> Aura-2 voice.

Listening is STREAMED (DeepgramStreamSession): the call's audio goes to Deepgram live, Deepgram transcribes while the
customer talks and says when they've finished (endpointing), so the words are ready the moment they stop. The batch
way (DeepgramVoiceSession: wait ~0.7 s of silence, then upload the recording) took about 1 s longer per turn and is
kept only as a fallback if the live connection can't open or drops.

Built on the shared cascade session (cascade.CascadeVoiceSession: echo filter, barge-in, sentence streaming, greeting,
goodbye, hold, typed turns, silence check), with Deepgram's recognition and voice. Every utterance goes straight to the agent,
so no voice model can answer on its own (the problem with speech-to-speech models in the live tests).

Why Deepgram: it takes the language as a setting (never guesses), and Nova-3 "keyterms" tell it which unusual words
to expect, so "maya at brightline dot example" and workspace IDs come through right more often. It runs on Deepgram's
free credit.
"""

from __future__ import annotations

import asyncio
import json
import logging
import time
import uuid
from typing import Any
from urllib.parse import urlencode

import httpx
import numpy as np

from app.voice.audio import SAMPLE_RATE, b64_to_pcm16, pcm16_to_wav, wav_to_pcm16
from app.voice.cascade import ECHO_GRACE_S, CascadeVoiceSession, VoiceUnavailable, run_cascade_voice, service_refused
from app.voice.conversation import is_echo

log = logging.getLogger("orbitask.voice.deepgram")

DEEPGRAM_BASE = "https://api.deepgram.com/v1"
DEEPGRAM_LISTEN_WS = "wss://api.deepgram.com/v1/listen"
ENDPOINTING_MS = 400      # silence after speech that ends a turn (Deepgram also uses the words, not only silence)
UTTERANCE_END_MS = 1000   # backstop: end the turn after this much silence even if endpointing didn't fire
KEEPALIVE_S = 5           # Deepgram closes a stream after ~10 s without data
# Words a sentence doesn't end on. Live test: "What is my" + a short pause was answered as a whole question. After
# one of these, the turn waits for UtteranceEnd (~1 s more silence) instead of the 400 ms endpoint.
_DANGLING = frozenset({"a", "an", "the", "my", "our", "your", "is", "are", "was", "what", "which", "how", "why", "when",
                       "where", "who", "for", "to", "of", "in", "on", "at", "with", "about", "and", "or", "but", "so",
                       "if", "can", "could", "would", "should", "do", "does", "did", "i", "i'm", "want", "need",
                       "like", "um", "uh", "it's", "that", "this"})
# Words Nova-3 should expect (keyterm prompting is for English). Demo company domains and support terms.
KEYTERMS = ("Orbitask", "Orbi", "brightline", "acmerobotics", "northpeak", "starkflorals", "pixelpals", "initech",
            "workspace ID", "invoice", "refund")
# Nova-3 has no Nepali: Hindi is the closest script and sound.
_STT_LANGUAGE = {"en": "en", "es": "es", "hi": "hi", "ne": "hi"}


class DeepgramVoiceSession(CascadeVoiceSession):
    def __init__(self, container: Any, session_id: str, claims: dict[str, Any] | None, send: Any,
                 settings: Any = None, language: str = "en") -> None:
        super().__init__(container, session_id, claims, send, settings, language)
        self.http = httpx.AsyncClient(base_url=DEEPGRAM_BASE, timeout=httpx.Timeout(20.0, connect=5.0),
                                      headers={"Authorization": f"Token {self.s.api_key('deepgram')}"})

    def listen_params(self) -> list[tuple[str, str]]:
        lang = _STT_LANGUAGE.get(self.language, "en")
        params = [("model", self.s.resolved_voice_stt_model), ("language", lang),
                  ("smart_format", "true"), ("punctuate", "true")]
        if lang == "en":
            params += [("keyterm", term) for term in KEYTERMS]
        return params

    async def transcribe(self, utterance: np.ndarray) -> str:
        res = await self._post_with_retry("/listen", params=self.listen_params(), content=pcm16_to_wav(utterance),
                                          headers={"Content-Type": "audio/wav"})
        alternatives = res.json()["results"]["channels"][0]["alternatives"]
        text = str(alternatives[0].get("transcript", "")).strip() if alternatives else ""
        # Every transcript is kept: Deepgram doesn't invent "Bye." / "Thank you." from noise (a filter for that,
        # written for Whisper, threw away a customer's real "Bye." five times in a live test).
        return text

    async def synthesize(self, text: str) -> np.ndarray:
        res = await self._post_with_retry("/speak", params={"model": self.s.resolved_voice_model,
                                                            "encoding": "linear16", "sample_rate": str(SAMPLE_RATE)},
                                          json={"text": text})
        return wav_to_pcm16(res.content, SAMPLE_RATE)


class DeepgramStreamSession(DeepgramVoiceSession):
    """Streaming listening on a live Deepgram connection; replies, barge-in, echo filter, greeting, goodbye, hold
    and the silence check are the shared cascade behaviour (CascadeVoiceSession)."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.stream: Any = None
        self.streaming = False
        self.closing = False
        self.tasks: list[asyncio.Task[None]] = []
        self.parts: list[str] = []          # final pieces of the current utterance
        self.utterance_open = False
        self.barged = False                 # this utterance already interrupted Orbi
        self.inflight_text: str | None = None   # what the agent is working on and Orbi hasn't started saying yet
        self.speaking_now = False

    @property
    def audible(self) -> bool:
        """Orbi is actually talking (not just thinking): only then is new speech an interruption or possibly echo."""
        return self.speaking_now or time.monotonic() < self.playing_until

    async def speak(self, answer: str, item_id: str) -> None:
        self.inflight_text = None
        self.speaking_now = True
        try:
            await super().speak(answer, item_id)
        finally:
            self.speaking_now = False

    def stream_params(self) -> list[tuple[str, str]]:
        return self.listen_params() + [
            ("encoding", "linear16"), ("sample_rate", str(SAMPLE_RATE)), ("channels", "1"),
            ("interim_results", "true"), ("endpointing", str(ENDPOINTING_MS)),
            ("utterance_end_ms", str(UTTERANCE_END_MS)), ("vad_events", "true")]

    async def start(self) -> None:
        try:
            from websockets.asyncio.client import connect
            self.stream = await connect(f"{DEEPGRAM_LISTEN_WS}?{urlencode(self.stream_params())}",
                                        additional_headers={"Authorization": f"Token {self.s.api_key('deepgram')}"},
                                        open_timeout=5, max_size=None)
        except Exception as exc:  # noqa: BLE001 - no live connection: listen the batch way instead
            if service_refused(exc):
                # Key rejected: batch listening and the voice use the same key, so there's no call to fall back to.
                raise VoiceUnavailable("Deepgram rejected the API key") from exc
            log.warning("deepgram stream unavailable, using batch listening: %r", exc)
            return
        self.streaming = True
        self.tasks = [asyncio.create_task(self.read_stream()), asyncio.create_task(self.keepalive())]

    async def on_audio(self, b64: str) -> None:
        if self.ended:
            return
        if not self.streaming:
            await super().on_audio(b64)
            return
        try:
            await self.stream.send(b64_to_pcm16(b64).astype("<i2").tobytes())
        except Exception as exc:  # noqa: BLE001
            self.stop_streaming(f"send failed: {exc!r}")

    def stop_streaming(self, why: str) -> None:
        if self.streaming and not self.closing:
            log.warning("deepgram stream lost (%s), using batch listening", why)
        self.streaming = False

    async def read_stream(self) -> None:
        try:
            async for raw in self.stream:
                if isinstance(raw, str):
                    await self.on_stream_message(json.loads(raw))
        except Exception as exc:  # noqa: BLE001
            self.stop_streaming(repr(exc))
            return
        self.stop_streaming("closed")

    async def keepalive(self) -> None:
        while self.streaming:
            await asyncio.sleep(KEEPALIVE_S)
            try:
                await self.stream.send(json.dumps({"type": "KeepAlive"}))
            except Exception:  # noqa: BLE001 - read_stream notices the drop
                return

    # ------------------------------------------------------------ stream events

    def begin_utterance(self) -> None:
        self.utterance_open = True
        self.parts = []
        self.barged = False
        self.started_while_speaking = self.audible or time.monotonic() < self.playing_until + ECHO_GRACE_S
        self.customer_active()

    async def on_stream_message(self, msg: dict[str, Any]) -> None:
        kind = msg.get("type")
        if kind == "SpeechStarted":
            if not self.utterance_open:
                self.begin_utterance()
                if self.audible and self.s.voice_barge_in == "high":
                    self.barged = True
                    await self.barge_in()  # "high": stop at once (headphones)
        elif kind == "Results":
            alts = (msg.get("channel") or {}).get("alternatives") or [{}]
            text = str(alts[0].get("transcript") or "").strip()
            if text:
                if not self.utterance_open:
                    self.begin_utterance()
                self.customer_active()
                so_far = " ".join(self.parts + [text])
                if self.audible and not self.barged and not is_echo(so_far, self.spoken_text):
                    # New words over Orbi's reply (interim results arrive while they're still talking): interrupt
                    # now, not when they finish.
                    self.barged = True
                    await self.barge_in()
                if msg.get("is_final"):
                    self.parts.append(text)
            if msg.get("speech_final") and not self.sounds_unfinished():
                await self.finish_utterance()
        elif kind == "UtteranceEnd":
            await self.finish_utterance()

    def sounds_unfinished(self) -> bool:
        words = " ".join(self.parts).lower().replace(",", " ").replace(".", " ").split()
        return bool(words) and words[-1] in _DANGLING and not " ".join(self.parts).rstrip().endswith("?")

    async def finish_utterance(self) -> None:
        text = " ".join(self.parts).strip()
        was_open, self.utterance_open, self.parts = self.utterance_open, False, []
        if not was_open or not text:
            return
        during = self.started_while_speaking and not self.barged
        if during and is_echo(text, self.spoken_text):
            # Orbi's own voice through the speakers. Dropped here, before it replaces the reply that's playing (which
            # a real interruption must still be able to stop).
            log.info("voice echo ignored: %r", text[:80])
            return
        previous = self.reply_task
        if previous and not previous.done() and self.inflight_text and not self.audible:
            # They paused, then went on ("I want a refund… for my last invoice") while the agent was still working
            # on the first part: answer both together instead of only the second half.
            previous.cancel()
            text, during = f"{self.inflight_text} {text}", False
        self.inflight_text = text
        self.reply_task = asyncio.create_task(
            self.handle_text(text, uuid.uuid4().hex[:12], during_speech=during, previous=previous))

    async def close(self) -> None:
        self.closing = True
        self.streaming = False
        for task in self.tasks:
            task.cancel()
        if self.stream is not None:
            try:
                await self.stream.send(json.dumps({"type": "CloseStream"}))
                await self.stream.close()
            except Exception:  # noqa: BLE001
                pass
        await super().close()


async def run_deepgram_voice(ws: Any, container: Any, session_id: str, claims: dict[str, Any] | None, budget_s: float,
                             settings: Any = None) -> None:
    await run_cascade_voice(ws, container, session_id, claims, budget_s, settings,
                            session_cls=DeepgramStreamSession, provider_label="deepgram")
