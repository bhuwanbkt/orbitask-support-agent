"""Streaming Deepgram listening: utterances from live results, interruptions, echo, split turns, fallback."""

import asyncio
import time
from types import SimpleNamespace

import pytest

pytest.importorskip("numpy")
pytest.importorskip("httpx")
pytest.importorskip("pydantic_settings")
pytest.importorskip("langchain_core")  # the voice session imports the agent

from app.config import Settings  # noqa: E402
from app.voice.deepgram_pipeline import DeepgramStreamSession  # noqa: E402


def results(text: str, is_final: bool = False, speech_final: bool = False) -> dict:
    return {"type": "Results", "channel": {"alternatives": [{"transcript": text}]},
            "is_final": is_final, "speech_final": speech_final}


def make_session(**settings):
    s = Settings(_env_file=None, deepgram_api_key="test", **settings).for_voice("deepgram")
    sent: list[dict] = []

    async def send(msg: dict) -> None:
        sent.append(msg)

    session = DeepgramStreamSession(SimpleNamespace(deps=SimpleNamespace(settings=s)), "s", None, send, s)
    handled: list[tuple[str, bool]] = []

    async def handle_text(text, _item, during_speech=False, previous=None):
        handled.append((text, during_speech))
    session.handle_text = handle_text
    return session, sent, handled


def run(coro_fn):
    async def main():
        session, sent, handled = make_session()
        try:
            await coro_fn(session, sent, handled)
            await asyncio.sleep(0)  # let the reply task run
        finally:
            await session.http.aclose()
        return sent, handled
    return asyncio.run(main())


def test_live_results_make_one_utterance():
    async def go(session, _sent, _handled):
        await session.on_stream_message({"type": "SpeechStarted"})
        await session.on_stream_message(results("I want"))                           # interim: not kept
        await session.on_stream_message(results("I want a refund", is_final=True))
        await session.on_stream_message(results("for my last invoice", is_final=True, speech_final=True))
    _sent, handled = run(go)
    assert handled == [("I want a refund for my last invoice", False)]


def test_utterance_end_closes_a_turn_without_speech_final():
    async def go(session, _sent, _handled):
        await session.on_stream_message(results("Bye.", is_final=True))
        await session.on_stream_message({"type": "UtteranceEnd"})
        await session.on_stream_message({"type": "UtteranceEnd"})               # a second one is a no-op
    _sent, handled = run(go)
    assert handled == [("Bye.", False)]


def test_new_words_over_orbi_interrupt_before_they_finish():
    async def go(session, sent, _handled):
        session.spoken_text = "I can refund your $360.00 charge from November 22."
        session.playing_until = time.monotonic() + 5
        await session.on_stream_message({"type": "SpeechStarted"})
        await session.on_stream_message(results("wait how much"))                  # interim, mid-sentence
        assert {"type": "interrupt"} in sent
    run(go)


def test_orbis_own_voice_is_not_a_turn_and_does_not_interrupt():
    async def go(session, sent, handled):
        session.spoken_text = "I can refund your $360.00 charge from November 22."
        session.playing_until = time.monotonic() + 5
        speaking = asyncio.create_task(asyncio.sleep(5))
        session.reply_task = speaking
        await session.on_stream_message(results("refund your charge", is_final=True, speech_final=True))
        assert {"type": "interrupt"} not in sent and not handled
        assert session.reply_task is speaking          # a later real interruption can still stop this reply
        speaking.cancel()
    run(go)


def test_a_pause_while_the_agent_is_thinking_joins_the_two_parts():
    async def go(session, _sent, handled):
        await session.on_stream_message(results("I want a refund", is_final=True, speech_final=True))
        await asyncio.sleep(0)
        thinking = asyncio.create_task(asyncio.sleep(5))                          # the agent is still working
        session.reply_task = thinking
        await session.on_stream_message(results("for my last invoice", is_final=True, speech_final=True))
        await asyncio.sleep(0)
        assert thinking.cancelled() or thinking.cancelling()
    _sent, handled = run(go)
    assert handled[-1] == ("I want a refund for my last invoice", False)


def test_without_a_live_connection_it_listens_the_batch_way(monkeypatch):
    pytest.importorskip("websockets")
    import websockets.asyncio.client as client

    async def refuse(*_a, **_k):
        raise OSError("no network")
    monkeypatch.setattr(client, "connect", refuse)

    async def go(session, _sent, _handled):
        await session.start()
        assert not session.streaming
    run(go)


def test_stream_params_ask_for_live_results_and_endpointing():
    session, _sent, _handled = make_session()
    params = dict(session.stream_params())
    assert params["encoding"] == "linear16" and params["sample_rate"] == "24000"
    assert params["interim_results"] == "true" and params["endpointing"] == "400"
    assert params["utterance_end_ms"] == "1000" and params["vad_events"] == "true"
    asyncio.run(session.http.aclose())


class Refused(Exception):
    """Stands in for httpx's / websockets' error on a 401: both carry response.status_code."""

    def __init__(self, status: int = 401) -> None:
        super().__init__(f"HTTP {status}")
        self.response = SimpleNamespace(status_code=status)


def test_rejected_key_ends_the_call_instead_of_falling_back(monkeypatch):
    """Live test: with a wrong key Orbi greeted in the browser's robot voice, then couldn't hear anything."""
    pytest.importorskip("websockets")
    import websockets.asyncio.client as client

    from app.voice.cascade import VoiceUnavailable

    async def refuse(*_a, **_k):
        raise Refused(401)
    monkeypatch.setattr(client, "connect", refuse)

    async def go(session, _sent, _handled):
        with pytest.raises(VoiceUnavailable):
            await session.start()
    run(go)


def test_refused_voice_ends_the_call_without_the_robot_voice():
    from app.voice.cascade import VOICE_UNAVAILABLE

    async def go(session, sent, _handled):
        async def refuse(_text):
            raise Refused(401)
        session.synthesize = refuse
        await session.speak("Hi, I'm Orbi.", "g1")
        assert {"type": "end", "reason": "unavailable", "message": VOICE_UNAVAILABLE} in sent
        assert not any(m["type"] == "speak_text" for m in sent)
    run(go)


def test_hearing_failures_end_the_call():
    import numpy as np

    async def go(session, sent, _handled):
        async def broken(_audio):
            raise OSError("network down")
        session.transcribe = broken
        del session.handle_text      # use the real class method path up to transcription
        audio = np.zeros(2400, dtype=np.int16)
        await session.respond(audio)
        assert not any(m["type"] == "end" for m in sent)            # one failure: "say it again"
        await session.respond(audio)
        assert any(m["type"] == "end" and m["reason"] == "unavailable" for m in sent)
        before = len(sent)
        await session.on_audio("AAAA")                               # after the end, audio is ignored
        assert len(sent) == before
    run(go)


def test_a_pause_after_an_unfinished_phrase_waits_for_the_rest():
    """Live test: "What is my" + a short pause was answered as if it were the whole question."""
    async def go(session, _sent, handled):
        await session.on_stream_message(results("What is my", is_final=True, speech_final=True))
        assert not handled                                                       # waits for more
        await session.on_stream_message(results("last invoice?", is_final=True, speech_final=True))
    _sent, handled = run(go)
    assert handled == [("What is my last invoice?", False)]


def test_an_unfinished_phrase_still_ends_after_a_longer_silence():
    async def go(session, _sent, _handled):
        await session.on_stream_message(results("I want to", is_final=True, speech_final=True))
        await session.on_stream_message({"type": "UtteranceEnd"})
    _sent, handled = run(go)
    assert handled == [("I want to", False)]
