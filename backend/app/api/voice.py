"""Real-time voice: one browser protocol, two backends picked by ``VOICE_PROVIDER`` (or the app's 🎙 picker).

* ``deepgram`` (default): cascade in ``app/voice/deepgram_pipeline.py``. Streaming Nova-3 speech-to-text, the
  LangGraph agent, Aura-2 voice. Every sentence the customer says goes to the agent.
* ``gemini``: Gemini Live native audio in ``app/voice/gemini_live.py``. The voice model calls the agent as a tool;
  relay-side safety nets cover the turns where it answers on its own.

Both run on the server so API keys never reach the browser, every account answer comes from the **same agent** as
chat (verification, tier-filtered RAG, grounding, confirmations), chat and voice share one session, and every voice
turn shows up in the same traces and observability drawer. The behaviour both follow (greeting, interruptions,
goodbye, silence check, hold, typed turns) is defined once in ``app/voice/conversation.py``.

Browser -> server messages:
    {"type": "start", "token"?: "<zitadel id token>", "language"?: "en", "provider"?: "<picker option>"}
    {"type": "audio", "data": "<base64 pcm16 mono 24kHz>"}
    {"type": "activity"} | {"type": "chat_turn", "answer": "...", "pending_action"?: "..."} | {"type": "stop_speaking"}
    {"type": "truncate", "item_id": "...", "audio_end_ms": 1234}
    {"type": "stop"}
Server -> browser messages:
    ready | audio | speak_text | interrupt | user_transcript | agent_transcript_delta | agent_transcript_done
    tool_start | agent_event (step/token/final from the agent) | tool_done | notice | error | end | closed
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import time

from fastapi import APIRouter, WebSocket, WebSocketDisconnect

from app.agent import prompts
from app.auth import optional_claims

log = logging.getLogger("orbitask.voice")
router = APIRouter()


@router.websocket("/api/voice/{session_id}")
async def voice(ws: WebSocket, session_id: str) -> None:
    await ws.accept()
    c = ws.app.state.container
    s = c.deps.settings
    from app.api.ratelimit import client_key, get_limiter
    if not get_limiter(s.rate_limit_per_minute, s.rate_limit_per_day).allow(
            client_key(ws.headers, ws.client.host if ws.client else None)):
        await ws.send_json({"type": "error", "fallback": "chat", "message": "Too many requests. Please wait a minute."})
        await ws.close()
        return
    # Explicit configuration: use exactly VOICE_PROVIDER. A missing key is a config error,
    # reported clearly (startup log, /api/health and here), never silently swapped for another provider.
    provider = s.voice_provider.lower()
    api_key = s.api_key(provider)
    if provider not in ("gemini", "deepgram") or not api_key:
        await ws.send_json({"type": "error", "fallback": "chat",
                            "message": f"Voice isn't configured on this server (VOICE_PROVIDER={provider} needs its API key). Chat still works."})
        await ws.close()
        return

    try:
        first = await asyncio.wait_for(ws.receive_json(), timeout=10)
    except (TimeoutError, WebSocketDisconnect, json.JSONDecodeError):
        await ws.close()
        return
    claims = optional_claims(f"Bearer {first['token']}" if first.get("token") else None, s)
    chosen = str(first.get("provider") or "").lower()
    if chosen and chosen in s.voice_providers_available():
        # The app's voice picker: test each provider without editing .env. Only providers with a key.
        s = s.for_voice(chosen)
        provider = s.voice_provider.lower()  # an option id ("gemini-3.1") maps to its provider
        api_key = s.api_key(provider)
    if first.get("language"):
        from app.api.main import set_session_language
        await set_session_language(c.deps.sessions, session_id, str(first["language"]))

    session = await c.deps.sessions.get(session_id)
    budget_s = s.voice_max_minutes_per_session * 60 - session.voice_seconds
    if budget_s <= 5:
        await ws.send_json({"type": "error", "message": "This demo session has used its voice minutes. Please continue in chat."})
        await ws.close()
        return

    voice_prompt = prompts.select("voice_instructions", session_id, s.prompt_versions)
    started = time.monotonic()
    if provider in ("gemini", "deepgram"):
        try:
            if provider == "gemini":
                from app.languages import language_name
                from app.voice.gemini_live import run_gemini_voice
                lang = language_name((await c.deps.sessions.get(session_id)).language)
                # Google's documented way to pin the Live model's language (it otherwise picks one itself).
                instructions = (voice_prompt.render(history=session.summary_for_voice() or "(none)")
                                + f"\n\nLANGUAGE: {lang}. RESPOND IN {lang.upper()}. YOU MUST RESPOND UNMISTAKABLY IN "
                                  f"{lang.upper()}, even if the customer speaks another language or has an accent.")
                await run_gemini_voice(ws, c, session_id, claims, budget_s, instructions, settings=s)
            else:
                from app.voice.deepgram_pipeline import run_deepgram_voice

                await run_deepgram_voice(ws, c, session_id, claims, budget_s, settings=s)
        except WebSocketDisconnect:
            pass
        except Exception as exc:  # noqa: BLE001
            from app.voice.cascade import VOICE_UNAVAILABLE, VoiceUnavailable
            if isinstance(exc, VoiceUnavailable):
                log.warning("%s voice unavailable: %s", provider, exc)
                message = VOICE_UNAVAILABLE
            else:
                log.exception("%s voice failed", provider)
                message = f"Voice is unavailable right now ({type(exc).__name__}). You can keep going in chat."
            with contextlib.suppress(Exception):  # the socket may already be gone
                await ws.send_json({"type": "error", "fallback": "chat", "message": message})
        finally:
            session = await c.deps.sessions.get(session_id)
            session.voice_seconds += time.monotonic() - started
            await c.deps.sessions.save(session)
            try:
                await ws.send_json({"type": "closed"})
                await ws.close()
            except Exception:  # noqa: BLE001
                pass
