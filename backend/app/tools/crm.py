"""Mock Orbitask CRM: workspaces, members, charges, refunds and contracts.

Dates in ``customers.json`` are stored as offsets from today, then resolved
against an injectable clock. Demo scenarios (a charge 9 days ago, a contract
in Grace Period) therefore stay valid on whatever day reviewers run the app.
"""

from __future__ import annotations

import json
import threading
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import date, timedelta
from enum import Enum
from pathlib import Path
from typing import Any

Clock = Callable[[], date]


class Role(str, Enum):
    OWNER = "owner"
    BILLING_ADMIN = "billing_admin"
    MEMBER = "member"

    @property
    def can_manage_billing(self) -> bool:
        return self in (Role.OWNER, Role.BILLING_ADMIN)


class ContractStatus(str, Enum):
    ACTIVE = "active"
    PENDING_RENEWAL = "pending_renewal"
    GRACE_PERIOD = "grace_period"
    EXPIRED = "expired"
    SUSPENDED = "suspended"
    TERMINATED = "terminated"


@dataclass(frozen=True)
class Member:
    email: str
    name: str
    role: Role


@dataclass(frozen=True)
class Charge:
    invoice_number: str
    type: str  # "subscription" | "seat_addition"
    amount: float
    charged_on: date
    description: str
    duplicate_of: str | None = None
    cancelled_renewal: bool = False


@dataclass(frozen=True)
class Refund:
    invoice_number: str
    amount: float
    refunded_on: date
    reason: str
    automated: bool = False


@dataclass(frozen=True)
class Contract:
    start_date: date
    end_date: date
    renewal_in_negotiation: bool
    csm: str


@dataclass
class Workspace:
    workspace_id: str
    name: str
    tier: str
    billing_cycle: str | None
    seats: int
    auto_renew: bool
    payment_status: str
    chargeback_open: bool
    currency: str
    members: list[Member]
    charges: list[Charge]
    refunds: list[Refund]
    committed_seats: int | None = None
    past_due_days: int | None = None
    contract: Contract | None = None
    scheduled_downgrade: bool = False
    scenario: str = ""
    tickets: list[dict[str, Any]] = field(default_factory=list)

    def member(self, email: str) -> Member | None:
        email = email.strip().lower()
        return next((m for m in self.members if m.email.lower() == email), None)

    def latest_invoice(self) -> Charge | None:
        return max(self.charges, key=lambda c: c.charged_on, default=None)

    def contract_status(self, today: date) -> ContractStatus | None:
        """Derive Enterprise contract status per Enterprise Contract Terms."""
        if self.tier != "enterprise" or self.contract is None:
            return None
        if self.payment_status == "suspended":
            return ContractStatus.SUSPENDED
        c = self.contract
        if today <= c.end_date:
            return (
                ContractStatus.PENDING_RENEWAL
                if (c.end_date - today).days <= 90
                else ContractStatus.ACTIVE
            )
        days_past = (today - c.end_date).days
        if c.renewal_in_negotiation and days_past <= 30:
            return ContractStatus.GRACE_PERIOD
        # Expired lasts 30 days after the end date (or after grace ends).
        expiry_start = c.end_date + timedelta(days=30) if c.renewal_in_negotiation else c.end_date
        if (today - expiry_start).days <= 30:
            return ContractStatus.EXPIRED
        return ContractStatus.TERMINATED


def _resolve_date(today: date, days_ago: int | None = None, days_from_now: int | None = None) -> date:
    if days_ago is not None:
        return today - timedelta(days=days_ago)
    if days_from_now is not None:
        return today + timedelta(days=days_from_now)
    raise ValueError("date offset missing")


def _parse_workspace(raw: dict[str, Any], today: date) -> Workspace:
    contract = None
    if raw.get("contract"):
        c = raw["contract"]
        contract = Contract(
            start_date=_resolve_date(today, days_ago=c["start_days_ago"]),
            end_date=_resolve_date(today, days_from_now=c["end_days_from_now"]),
            renewal_in_negotiation=bool(c["renewal_in_negotiation"]),
            csm=c["csm"],
        )
    return Workspace(
        workspace_id=raw["workspace_id"],
        name=raw["name"],
        tier=raw["tier"],
        billing_cycle=raw.get("billing_cycle"),
        seats=int(raw["seats"]),
        committed_seats=raw.get("committed_seats"),
        auto_renew=bool(raw["auto_renew"]),
        payment_status=raw["payment_status"],
        past_due_days=raw.get("past_due_days"),
        chargeback_open=bool(raw["chargeback_open"]),
        currency=raw["currency"],
        members=[Member(m["email"], m["name"], Role(m["role"])) for m in raw["members"]],
        charges=[
            Charge(
                invoice_number=ch["invoice_number"],
                type=ch["type"],
                amount=float(ch["amount"]),
                charged_on=_resolve_date(today, days_ago=ch["days_ago"]),
                description=ch["description"],
                duplicate_of=ch.get("duplicate_of"),
                cancelled_renewal=bool(ch.get("cancelled_renewal", False)),
            )
            for ch in raw["charges"]
        ],
        refunds=[
            Refund(
                invoice_number=r["invoice_number"],
                amount=float(r["amount"]),
                refunded_on=_resolve_date(today, days_ago=r["days_ago"]),
                reason=r["reason"],
                automated=bool(r.get("automated", False)),
            )
            for r in raw["refunds"]
        ],
        contract=contract,
        scenario=raw.get("scenario", ""),
    )


class CRM:
    """In-memory mock CRM. Thread-safe for the demo; swap for a real DB later."""

    def __init__(self, data_path: str | Path, clock: Clock = date.today) -> None:
        self._clock = clock
        self._lock = threading.Lock()
        self._data_path = Path(data_path)
        self._load()

    def _load(self) -> None:
        raw = json.loads(self._data_path.read_text(encoding="utf-8"))
        today = self._clock()
        self._workspaces = {w["workspace_id"]: _parse_workspace(w, today) for w in raw["workspaces"]}
        self._ticket_seq = 1000

    def reset(self) -> None:
        """Back to the demo data on disk (refunds, plan changes and tickets undone). Admin-only, for demos."""
        with self._lock:
            self._load()

    @property
    def today(self) -> date:
        return self._clock()

    def get(self, workspace_id: str) -> Workspace | None:
        return self._workspaces.get(workspace_id.strip().upper())

    def find_by_invoice(self, invoice_number: str) -> Workspace | None:
        inv = invoice_number.strip().upper()
        return next((w for w in self._workspaces.values() if any(c.invoice_number == inv for c in w.charges)), None)

    def all(self) -> list[Workspace]:
        return list(self._workspaces.values())

    def next_ticket_id(self) -> str:
        with self._lock:
            self._ticket_seq += 1
            return f"TCK-{self._ticket_seq}"

    def mutate(self, workspace_id: str, fn: Callable[[Workspace], Any]) -> Any:
        with self._lock:
            ws = self._workspaces[workspace_id]
            return fn(ws)
