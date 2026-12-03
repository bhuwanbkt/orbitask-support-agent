"""Identity verification (tool 1), implementing the Identity Verification Policy.

``verify_with_factors``: the customer (chat or voice) gives their email plus their
workspace ID or latest invoice number. 3 failed attempts lock assisted actions for 30 minutes.

State lives behind ``VerificationStore`` so it can move from memory to Redis
and be shared across chat and voice in the same session.
"""

from __future__ import annotations

import threading
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from enum import Enum
from typing import Any, Protocol

from app.tools.crm import CRM, Role

MAX_ATTEMPTS = 3
LOCKOUT = timedelta(minutes=30)
SESSION_TTL = timedelta(minutes=60)

Now = Callable[[], datetime]


def _utcnow() -> datetime:
    return datetime.now(UTC)


class VerifyStatus(str, Enum):
    VERIFIED = "verified"
    FAILED = "failed"
    LOCKED = "locked"


@dataclass(frozen=True)
class Identity:
    email: str
    name: str
    workspace_id: str
    workspace_name: str
    role: Role
    method: str  # "factors" (email + workspace ID or invoice number)
    verified_at: datetime
    expires_at: datetime

    def is_valid(self, now: datetime) -> bool:
        return now < self.expires_at

    def masked_email(self) -> str:
        local, _, domain = self.email.partition("@")
        return f"{local[:1]}***@{domain}"


@dataclass(frozen=True)
class VerifyResult:
    status: VerifyStatus
    message: str
    identity: Identity | None = None
    attempts_remaining: int | None = None
    escalate: bool = False
    citations: tuple[str, ...] = ("identity-verification-policy#verification-factors",)


class VerificationStore(Protocol):
    def get_identity(self, session_id: str) -> Identity | None: ...
    def set_identity(self, session_id: str, identity: Identity) -> None: ...
    def clear_identity(self, session_id: str) -> None: ...
    def failures(self, session_id: str) -> int: ...
    def add_failure(self, session_id: str) -> int: ...
    def reset_failures(self, session_id: str) -> None: ...
    def lock(self, key: str, until: datetime) -> None: ...
    def locked_until(self, key: str) -> datetime | None: ...


class InMemoryVerificationStore:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._identities: dict[str, Identity] = {}
        self._failures: dict[str, int] = {}
        self._locks: dict[str, datetime] = {}

    def get_identity(self, session_id: str) -> Identity | None:
        return self._identities.get(session_id)

    def set_identity(self, session_id: str, identity: Identity) -> None:
        with self._lock:
            self._identities[session_id] = identity

    def clear_identity(self, session_id: str) -> None:
        with self._lock:
            self._identities.pop(session_id, None)

    def failures(self, session_id: str) -> int:
        return self._failures.get(session_id, 0)

    def add_failure(self, session_id: str) -> int:
        with self._lock:
            self._failures[session_id] = self._failures.get(session_id, 0) + 1
            return self._failures[session_id]

    def reset_failures(self, session_id: str) -> None:
        with self._lock:
            self._failures.pop(session_id, None)

    def lock(self, key: str, until: datetime) -> None:
        with self._lock:
            self._locks[key] = until

    def locked_until(self, key: str) -> datetime | None:
        return self._locks.get(key)


class IdentityService:
    def __init__(self, crm: CRM, store: VerificationStore | None = None, now: Now = _utcnow,
                 notify_owner: Callable[[str, str], None] | None = None) -> None:
        self.crm = crm
        self.store = store or InMemoryVerificationStore()
        self.now = now
        self.notify_owner = notify_owner or (lambda workspace_id, reason: None)

    # -- session -----------------------------------------------------------

    def current(self, session_id: str) -> Identity | None:
        identity = self.store.get_identity(session_id)
        if identity and not identity.is_valid(self.now()):
            self.store.clear_identity(session_id)
            return None
        return identity

    def session_locked(self, session_id: str) -> bool:
        return self._is_locked(f"session:{session_id}")

    def lock_session(self, session_id: str) -> None:
        """Pause verification in this session (same lock as too many failed attempts)."""
        self.store.lock(f"session:{session_id}", self.now() + LOCKOUT)

    def clear(self, session_id: str) -> None:
        """End the session's verified identity (e.g. the customer switches to another account)."""
        self.store.clear_identity(session_id)

    def touch(self, session_id: str) -> None:
        """Extend the 60-minute activity window."""
        identity = self.current(session_id)
        if identity:
            now = self.now()
            self.store.set_identity(session_id, _replace(identity, expires_at=now + SESSION_TTL))

    def _is_locked(self, *keys: str) -> bool:
        now = self.now()
        return any((until := self.store.locked_until(k)) is not None and until > now for k in keys)

    # -- conversational factors path -----------------------------------------

    def verify_with_factors(self, session_id: str, email: str, workspace_id: str | None = None,
                            invoice_number: str | None = None) -> VerifyResult:
        email = (email or "").strip().lower()
        claimed_ws = self.crm.get(workspace_id) if workspace_id else (
            self.crm.find_by_invoice(invoice_number) if invoice_number else None)
        account_key = f"account:{claimed_ws.workspace_id}" if claimed_ws else None
        session_key = f"session:{session_id}"

        if self._is_locked(session_key, *( [account_key] if account_key else [])):
            return VerifyResult(VerifyStatus.LOCKED,
                                "Verification is temporarily locked after too many attempts. I've passed this to a human agent who can help.",
                                attempts_remaining=0, escalate=True,
                                citations=("identity-verification-policy#failed-verification-attempts",))

        ok = False
        ws = claimed_ws
        member = ws.member(email) if ws else None
        if ws and member:
            if workspace_id:
                ok = ws.workspace_id == workspace_id.strip().upper()
            elif invoice_number:
                latest = ws.latest_invoice()
                ok = latest is not None and latest.invoice_number == invoice_number.strip().upper()

        if ok and ws and member:
            now = self.now()
            identity = Identity(email=member.email, name=member.name, workspace_id=ws.workspace_id,
                                workspace_name=ws.name, role=member.role, method="factors",
                                verified_at=now, expires_at=now + SESSION_TTL)
            self.store.set_identity(session_id, identity)
            self.store.reset_failures(session_id)
            return VerifyResult(VerifyStatus.VERIFIED, f"Thanks, {member.name}. You're verified for {ws.name}.", identity=identity)

        failures = self.store.add_failure(session_id)
        remaining = MAX_ATTEMPTS - failures
        if remaining <= 0:
            until = self.now() + LOCKOUT
            self.store.lock(session_key, until)
            if claimed_ws:
                self.store.lock(f"account:{claimed_ws.workspace_id}", until)
                self.notify_owner(claimed_ws.workspace_id, "3 failed support verification attempts")
            return VerifyResult(VerifyStatus.LOCKED,
                                "I couldn't verify those details, and that was the last attempt. For security, assisted account actions are paused for 30 minutes, and I'm handing this to a human agent.",
                                attempts_remaining=0, escalate=True,
                                citations=("identity-verification-policy#failed-verification-attempts",))
        # Never reveal which factor was wrong.
        return VerifyResult(VerifyStatus.FAILED,
                            f"I couldn't verify those details. Please double-check them. You have {remaining} attempt{'s' if remaining != 1 else ''} left.",
                            attempts_remaining=remaining)


def _replace(identity: Identity, **changes: Any) -> Identity:
    from dataclasses import replace
    return replace(identity, **changes)
