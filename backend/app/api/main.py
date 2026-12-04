"""HTTP API.

    GET  /api/health                 liveness + dependency status (used by the frontend warm-up ping)
    POST /api/sessions               start a support session
    GET  /api/sessions/{id}          history + last trace (restores the UI after a refresh or mode switch)
    POST /api/chat                   one customer turn, streamed as Server-Sent Events
    GET  /api/demo/personas          mock customers for the landing page
    GET/POST/DELETE /api/admin/faults   failure injection for the demo

    SSE event types: start, step, tool_retry, llm_call, token, replace, error, final
"""

from __future__ import annotations

import asyncio
import json
import logging
import uuid
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any, Literal

from fastapi import Depends, FastAPI, Header, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field, field_validator
from sse_starlette.sse import EventSourceResponse

from app.agent.graph import run_turn
from app.api.deps import Container, build_container, warm_retriever
from app.api.ratelimit import client_key, get_limiter
from app.config import Settings, get_settings
from app.tools.faults import FaultMode

logging.basicConfig(level=get_settings().app_log_level, format="%(asctime)s %(levelname)s %(name)s %(message)s")
log = logging.getLogger("orbitask")


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    settings = get_settings()
    report = settings.check()
    for msg in report.errors:
        log.error("config error: %s", msg)
    for msg in report.warnings:
        log.warning("config warning: %s", msg)
    if report.errors and settings.app_env == "prod":
        raise RuntimeError("Invalid configuration (see errors above). Fix the environment variables and redeploy.")
    log.info("LLM: %s/%s (fallback %s) | voice: %s/%s | embeddings: %s/%s", settings.llm_provider,
             settings.resolved_llm_model, settings.resolved_llm_fallback_model, settings.voice_provider,
             settings.resolved_voice_model, settings.rag_embeddings_provider, settings.resolved_embeddings_model)
    container = build_container(settings)
    app.state.container = container
    warm = asyncio.create_task(warm_retriever(container))
    yield
    warm.cancel()


app = FastAPI(title="Orbitask Support Agent", version="0.1.0", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=get_settings().app_cors_origins,
    allow_credentials=True,
    allow_methods=["GET", "POST", "DELETE"],
    allow_headers=["Authorization", "Content-Type", "X-Admin-Token"],
)

# Voice relay lives in its own module (WebSocket).
from app.api import voice  # noqa: E402

app.include_router(voice.router)


def container(request: Request) -> Container:
    return request.app.state.container  # type: ignore[no-any-return]


# ---------------------------------------------------------------- models


class ChatRequest(BaseModel):
    session_id: str = Field(min_length=8, max_length=64, pattern=r"^[A-Za-z0-9_-]+$")
    message: str = Field(min_length=1, max_length=2000)
    mode: Literal["chat", "voice"] = "chat"
    language: str | None = Field(default=None, max_length=8)  # app setting; unknown codes fall back to English

    @field_validator("message")
    @classmethod
    def not_blank(cls, v: str) -> str:
        v = v.replace("\x00", "").strip()
        if not v:
            raise ValueError("message is empty")
        return v


class FaultRequest(BaseModel):
    tool: str
    fail_rate: float = Field(0.0, ge=0, le=1)
    extra_latency_ms: int = Field(0, ge=0, le=15000)
    mode: FaultMode = FaultMode.ERROR
    force_next: int = Field(0, ge=0, le=5)


class LLMFaultRequest(BaseModel):
    simulate: Literal["none", "primary_timeout", "primary_rate_limit", "provider_down", "all_down"] = "none"


class VectorFaultRequest(BaseModel):
    down: bool


def require_admin(x_admin_token: str | None = Header(default=None), settings: Settings = Depends(get_settings)) -> None:
    if settings.app_admin_token:
        if x_admin_token != settings.app_admin_token:
            raise HTTPException(status_code=403, detail="admin token required")
    elif settings.app_env == "prod":
        # A public deployment without a token must not let visitors inject failures.
        raise HTTPException(status_code=403, detail="failure injection is disabled: set APP_ADMIN_TOKEN")


# ---------------------------------------------------------------- routes




@app.get("/api/health")
async def health(c: Container = Depends(container)) -> dict[str, Any]:
    s = c.deps.settings
    report = s.check()
    return {
        "status": "ok" if report.ok else "degraded",
        "env": s.app_env,
        "llm": {"primary": f"{s.llm_provider}/{s.resolved_llm_model}",
                "fallback": f"{s.llm_fallback_provider}/{s.resolved_llm_fallback_model}" if s.fallback_enabled else None,
                "ready_models": len(c.deps.llm.chain),
                "rate_limited": c.deps.llm.breaker.status()},  # model -> seconds until it's tried again
        "retrieval": c.retriever_status,
        "voice": {"provider": s.voice_provider, "model": s.resolved_voice_model, "name": s.resolved_voice_name,
                  "ready": bool(s.api_key(s.voice_provider)), "available": s.voice_providers_available()},
        "config": {"ok": report.ok, "errors": report.errors, "warnings": report.warnings},
        "sessions": "redis" if s.redis_url else "memory",
    }


@app.post("/api/sessions")
async def create_session() -> dict[str, str]:
    return {"session_id": uuid.uuid4().hex}


@app.get("/api/sessions/{session_id}")
async def get_session(session_id: str, c: Container = Depends(container)) -> dict[str, Any]:
    state = await c.deps.sessions.get(session_id)
    identity = c.deps.identity.current(session_id)
    return {"session_id": session_id, "history": state.history, "pending_action": state.pending_action,
            "last_trace": state.last_trace,
            "identity": {"name": identity.name, "workspace_name": identity.workspace_name, "role": identity.role.value,
                         "method": identity.method} if identity else None}


@app.post("/api/sessions/{session_id}/end")
async def end_session(session_id: str, c: Container = Depends(container)) -> dict[str, bool]:
    """The customer chose "End session" (after a call, or New session): sign them out on the server.

    Clears the verified identity and anything waiting on it, and hides the conversation from every later
    model call (same as saying "log me out" in chat). The browser then starts a new session ID.
    """
    was_verified = c.deps.identity.current(session_id) is not None
    c.deps.identity.clear(session_id)
    state = await c.deps.sessions.get(session_id)
    state.pending_action = state.deferred_route = state.partial_ids = None
    state.awaiting_readback = False
    state.start_new_context()
    await c.deps.sessions.save(state)
    log.info("identity_event=end_session_button session=%s was_verified=%s", session_id, was_verified)
    return {"ended": True, "was_verified": was_verified}


@app.post("/api/chat")
async def chat(body: ChatRequest, request: Request, c: Container = Depends(container)) -> EventSourceResponse:
    s = c.deps.settings
    if not get_limiter(s.rate_limit_per_minute, s.rate_limit_per_day).allow(
            client_key(request.headers, request.client.host if request.client else None)):
        raise HTTPException(429, "Too many messages. Please wait a minute and try again.")
    queue: asyncio.Queue[dict[str, Any] | None] = asyncio.Queue()

    async def emit(event: dict[str, Any]) -> None:
        await queue.put(event)

    async def runner() -> None:
        try:
            if body.language is not None:
                await set_session_language(c.deps.sessions, body.session_id, body.language)
            await run_turn(c.deps, c.graph, body.session_id, body.message, body.mode, emit=emit)
        finally:
            await queue.put(None)

    task = asyncio.create_task(runner())

    async def events() -> AsyncIterator[dict[str, str]]:
        try:
            while True:
                if await request.is_disconnected():
                    task.cancel()
                    break
                try:
                    event = await asyncio.wait_for(queue.get(), timeout=15)
                except TimeoutError:
                    yield {"event": "ping", "data": "{}"}
                    continue
                if event is None:
                    break
                yield {"event": event["type"], "data": json.dumps(event, default=str)}
        finally:
            if not task.done():
                task.cancel()

    # X-Accel-Buffering stops proxies from buffering the stream.
    return EventSourceResponse(events(), headers={"X-Accel-Buffering": "no", "Cache-Control": "no-cache"})


@app.get("/api/demo/personas")
async def personas(c: Container = Depends(container)) -> list[dict[str, Any]]:
    today = c.deps.crm.today
    out = []
    for ws in c.deps.crm.all():
        status = ws.contract_status(today)
        out.append({"workspace_id": ws.workspace_id, "workspace_name": ws.name, "tier": ws.tier,
                    "contract_status": status.value if status else None,
                    "members": [{"email": m.email, "name": m.name, "role": m.role.value} for m in ws.members],
                    "latest_invoice": ws.latest_invoice().invoice_number if ws.latest_invoice() else None,
                    "scenario": ws.scenario})
    return out


@app.get("/api/admin/faults", dependencies=[Depends(require_admin)])
async def get_faults(c: Container = Depends(container)) -> dict[str, Any]:
    return {"tools": c.deps.faults.snapshot(), "llm": c.deps.llm.simulate or "none",
            "vector_down": c.deps.retriever.simulate_down}


@app.post("/api/admin/faults", dependencies=[Depends(require_admin)])
async def set_fault(body: FaultRequest, c: Container = Depends(container)) -> dict[str, Any]:
    allowed = {"verify_identity", "get_account_status", "fetch_tier_docs", "execute_action"}
    if body.tool not in allowed:
        raise HTTPException(400, f"tool must be one of {sorted(allowed)}")
    c.deps.faults.configure(body.tool, body.fail_rate, body.extra_latency_ms, body.mode)
    if body.force_next:
        c.deps.faults.force_next(body.tool, body.mode, body.force_next)
    return await get_faults(c)


@app.post("/api/admin/faults/llm", dependencies=[Depends(require_admin)])
async def set_llm_fault(body: LLMFaultRequest, c: Container = Depends(container)) -> dict[str, Any]:
    c.deps.llm.simulate = None if body.simulate == "none" else body.simulate
    return await get_faults(c)


@app.post("/api/admin/faults/vector", dependencies=[Depends(require_admin)])
async def set_vector_fault(body: VectorFaultRequest, c: Container = Depends(container)) -> dict[str, Any]:
    c.deps.retriever.simulate_down = body.down
    return await get_faults(c)


@app.post("/api/admin/demo/reset", dependencies=[Depends(require_admin)])
async def reset_demo(c: Container = Depends(container)) -> dict[str, Any]:
    """Restore the demo customers (undo refunds, plan changes, seats) and clear every simulated failure."""
    c.deps.crm.reset()
    c.deps.actions.reset()
    c.deps.faults.reset()
    c.deps.llm.simulate = None
    c.deps.retriever.simulate_down = False
    log.info("admin: demo data reset")
    return {"reset": True, **(await get_faults(c))}


@app.delete("/api/admin/faults", dependencies=[Depends(require_admin)])
async def clear_faults(c: Container = Depends(container)) -> dict[str, Any]:
    c.deps.faults.reset()
    c.deps.llm.simulate = None
    c.deps.retriever.simulate_down = False
    return await get_faults(c)


async def set_session_language(sessions: Any, session_id: str, code: str) -> None:
    """Store the reply language chosen in the app on the session (chat and voice share it)."""
    from app.languages import normalize
    session = await sessions.get(session_id)
    if session and session.language != normalize(code):
        session.language = normalize(code)
        await sessions.save(session)
