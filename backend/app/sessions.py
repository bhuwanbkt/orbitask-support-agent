"""Session state shared by chat and voice: history, pending action, usage counters.

One ``session_id`` covers the whole support conversation. Switching from chat
to voice keeps the same session, so history, verified identity and any pending
confirmation carry over. Redis is used when ``REDIS_URL`` is set (required
when running more than one backend instance); otherwise state is in memory.
"""

from __future__ import annotations

import json
import threading
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime
from typing import Any, Protocol

from app.tools.crm import Role
from app.tools.identity import Identity, InMemoryVerificationStore


@dataclass
class SessionState:
    session_id: str
    created_at: float = field(default_factory=time.time)
    history: list[dict[str, Any]] = field(default_factory=list)
    pending_action: dict[str, Any] | None = None
    deferred_route: dict[str, Any] | None = None
    partial_ids: dict[str, str] | None = None  # verification details collected so far (email, WS-…, INV-…)
    awaiting_readback: bool = False  # voice: details read back, waiting for "yes" before checking them
    identity_switches: int = 0   # different accounts verified in this chat (see agent/session_identity.py)
    context_start: int = 0       # history before this index belongs to a previous identity: kept, never sent to a model
    message_count: int = 0
    voice_seconds: float = 0.0
    language: str = "en"  # reply language chosen in the app (app.languages); never auto-detected
    last_trace: dict[str, Any] | None = None

    def add(self, role: str, content: str, mode: str, **extra: Any) -> None:
        self.history.append({"role": role, "content": content, "mode": mode, "ts": time.time(), **extra})

    def start_new_context(self) -> None:
        """After an identity switch: keep the transcript for audit, hide it from every model call."""
        self.context_start = len(self.history)

    def recent(self, turns: int) -> list[dict[str, Any]]:
        return self.history[self.context_start:][-turns * 2:]

    def summary_for_voice(self, turns: int = 6) -> str:
        """Compact recap injected into the voice session's instructions on mode switch."""
        lines = [f"{m['role']}: {m['content'][:300]}" for m in self.recent(turns)]
        return "\n".join(lines)


class SessionStore(Protocol):
    async def get(self, session_id: str) -> SessionState: ...
    async def save(self, state: SessionState) -> None: ...


class InMemorySessionStore:
    def __init__(self) -> None:
        self._data: dict[str, SessionState] = {}
        self._lock = threading.Lock()

    async def get(self, session_id: str) -> SessionState:
        with self._lock:
            return self._data.setdefault(session_id, SessionState(session_id))

    async def save(self, state: SessionState) -> None:
        with self._lock:
            self._data[state.session_id] = state


class RedisSessionStore:
    def __init__(self, url: str, ttl_s: int) -> None:
        import redis.asyncio as aioredis

        self._r = aioredis.from_url(url, decode_responses=True)
        self._ttl = ttl_s

    async def get(self, session_id: str) -> SessionState:
        raw = await self._r.get(f"sess:{session_id}")
        if not raw:
            return SessionState(session_id)
        return SessionState(**json.loads(raw))

    async def save(self, state: SessionState) -> None:
        await self._r.set(f"sess:{state.session_id}", json.dumps(asdict(state), default=str), ex=self._ttl)


# --- Verification store backed by Redis (so lockouts and identity survive instance changes) ---


def _identity_to_json(identity: Identity) -> str:
    d = asdict(identity)
    d["role"] = identity.role.value
    d["verified_at"] = identity.verified_at.isoformat()
    d["expires_at"] = identity.expires_at.isoformat()
    return json.dumps(d)


def _identity_from_json(raw: str) -> Identity:
    d = json.loads(raw)
    d["role"] = Role(d["role"])
    d["verified_at"] = datetime.fromisoformat(d["verified_at"])
    d["expires_at"] = datetime.fromisoformat(d["expires_at"])
    return Identity(**d)


class RedisVerificationStore:
    def __init__(self, url: str) -> None:
        import redis

        self._r = redis.Redis.from_url(url, decode_responses=True)

    def get_identity(self, session_id: str) -> Identity | None:
        raw = self._r.get(f"ident:{session_id}")
        return _identity_from_json(raw) if raw else None  # type: ignore[arg-type]

    def set_identity(self, session_id: str, identity: Identity) -> None:
        self._r.set(f"ident:{session_id}", _identity_to_json(identity), ex=3600)

    def clear_identity(self, session_id: str) -> None:
        self._r.delete(f"ident:{session_id}")

    def failures(self, session_id: str) -> int:
        return int(self._r.get(f"vfail:{session_id}") or 0)  # type: ignore[arg-type]

    def add_failure(self, session_id: str) -> int:
        n = int(self._r.incr(f"vfail:{session_id}"))  # type: ignore[arg-type]
        self._r.expire(f"vfail:{session_id}", 3600)
        return n

    def reset_failures(self, session_id: str) -> None:
        self._r.delete(f"vfail:{session_id}")

    def lock(self, key: str, until: datetime) -> None:
        ttl = max(1, int((until - datetime.now(until.tzinfo)).total_seconds()))
        self._r.set(f"vlock:{key}", until.isoformat(), ex=ttl)

    def locked_until(self, key: str) -> datetime | None:
        raw = self._r.get(f"vlock:{key}")
        return datetime.fromisoformat(raw) if raw else None  # type: ignore[arg-type]


def make_stores(redis_url: str | None, ttl_s: int) -> tuple[SessionStore, Any]:
    if redis_url:
        return RedisSessionStore(redis_url, ttl_s), RedisVerificationStore(redis_url)
    return InMemorySessionStore(), InMemoryVerificationStore()
