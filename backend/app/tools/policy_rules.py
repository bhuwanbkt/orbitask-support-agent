"""Deterministic business rules encoded from the policy corpus.

The LLM never decides money: refund eligibility, amounts and approval routing
are computed here and cite the policy sections they come from. The LLM's job
is to explain the result, and the grounding check confirms the explanation
matches the retrieved policy text.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date
from enum import Enum

from app.tools.crm import Charge, Workspace

REFUND_V3_EFFECTIVE = date(2026, 7, 1)
AUTO_REFUND_LIMIT = 500.0
AUTO_REFUND_WINDOW_DAYS = 30
REPEAT_REFUND_WINDOW_DAYS = 90
DUPLICATE_REPORT_WINDOW_DAYS = 60


class Decision(str, Enum):
    AUTO_APPROVE = "auto_approve"
    HUMAN_REVIEW = "human_review"
    NOT_ELIGIBLE = "not_eligible"


@dataclass(frozen=True)
class RefundAssessment:
    decision: Decision
    amount: float
    policy_version: str
    reason: str
    citations: tuple[str, ...] = field(default_factory=tuple)
    route_to: str | None = None


def months_used(charged_on: date, today: date) -> int:
    """Term months started since the charge; a started month counts as used.

    Example from the Refund Policy: charged March 1, requested April 10 -> 2.
    """
    months = (today.year - charged_on.year) * 12 + (today.month - charged_on.month)
    if today.day < charged_on.day:
        months -= 1
    return max(0, months) + 1


def _approval(ws: Workspace, amount: float, today: date, version: str, reason: str, cites: tuple[str, ...]) -> RefundAssessment:
    limit = AUTO_REFUND_LIMIT if version == "3.0" else 250.0
    recent_any = [r for r in ws.refunds if (today - r.refunded_on).days <= REPEAT_REFUND_WINDOW_DAYS]
    recent_auto_total = sum(
        r.amount for r in ws.refunds if r.automated and (today - r.refunded_on).days <= AUTO_REFUND_WINDOW_DAYS
    )
    approval_cite = "refund-policy#approval-limits"
    if recent_any:
        return RefundAssessment(Decision.HUMAN_REVIEW, amount, version,
                                f"{reason} A refund was already issued on this account in the last 90 days, so the billing team must review it.",
                                cites + (approval_cite,), route_to="billing_team")
    if amount > limit or recent_auto_total + amount > AUTO_REFUND_LIMIT:
        return RefundAssessment(Decision.HUMAN_REVIEW, amount, version,
                                f"{reason} The amount is over the ${limit:,.0f} automated approval limit, so the billing team must review it (response within 2 business days).",
                                cites + (approval_cite,), route_to="billing_team")
    return RefundAssessment(Decision.AUTO_APPROVE, amount, version, reason, cites + (approval_cite,))


def assess_refund(ws: Workspace, charge: Charge, today: date) -> RefundAssessment:
    days = (today - charge.charged_on).days
    version = "3.0" if charge.charged_on >= REFUND_V3_EFFECTIVE else "2.0"
    doc = "refund-policy" if version == "3.0" else "refund-policy-v2"

    if ws.chargeback_open:
        return RefundAssessment(Decision.NOT_ELIGIBLE, 0.0, version,
                                "This account has an open chargeback, so it isn't eligible for refunds until the dispute is resolved.",
                                ("billing-and-payments#chargebacks", "refund-policy#approval-limits"))

    if ws.tier == "enterprise":
        return RefundAssessment(Decision.HUMAN_REVIEW, 0.0, version,
                                "Enterprise refunds are governed by the Order Form and are reviewed by the billing team with the customer's CSM.",
                                ("refund-policy#enterprise-plans",), route_to="csm")

    if ws.tier == "free":
        return RefundAssessment(Decision.NOT_ELIGIBLE, 0.0, version,
                                "Free workspaces have no charges to refund.", (f"{doc}#free-plan",))

    # Duplicate or wrongly charged renewal: full refund within 60 days, any plan, any version.
    if charge.duplicate_of or charge.cancelled_renewal:
        if days <= DUPLICATE_REPORT_WINDOW_DAYS:
            return _approval(ws, charge.amount, today, "3.0",
                             f"Invoice {charge.invoice_number} is a duplicate or erroneous charge, which is refunded in full.",
                             ("refund-policy#duplicate-and-incorrect-charges",))
        return RefundAssessment(Decision.HUMAN_REVIEW, charge.amount, version,
                                "The duplicate charge was reported more than 60 days after it was made, so the billing team must review it.",
                                ("billing-and-payments#duplicate-or-incorrect-charges",), route_to="billing_team")

    if ws.billing_cycle == "monthly":
        return RefundAssessment(Decision.NOT_ELIGIBLE, 0.0, version,
                                "Monthly Pro charges aren't refundable, including partially used months. Cancelling keeps Pro until the end of the month.",
                                (f"{doc}#pro-monthly-plans",))

    full_window, prorate_window = (14, 60) if version == "3.0" else (30, 90)

    if charge.type == "seat_addition":
        if version == "3.0" and days <= 14:
            return _approval(ws, charge.amount, today, version,
                             "Seats added mid-term can be refunded in full within 14 days if the seats are removed.",
                             ("refund-policy#seats-added-mid-term",))
        return RefundAssessment(Decision.NOT_ELIGIBLE, 0.0, version,
                                "Seats added mid-term are only refundable within 14 days of the seat charge.",
                                ("refund-policy#seats-added-mid-term",))

    if days <= full_window:
        return _approval(ws, charge.amount, today, version,
                         f"The annual charge was {days} days ago, within the {full_window}-day full refund window.",
                         (f"{doc}#pro-annual-plans",))
    if days <= prorate_window:
        used = months_used(charge.charged_on, today)
        amount = round(charge.amount * max(0, 12 - used) / 12, 2)
        return _approval(ws, amount, today, version,
                         f"The annual charge was {days} days ago, so a prorated refund applies for {12 - used} unused months.",
                         (f"{doc}#pro-annual-plans",))
    return RefundAssessment(Decision.NOT_ELIGIBLE, 0.0, version,
                            f"The annual charge was {days} days ago, past the {prorate_window}-day refund window. Auto-renewal can still be turned off.",
                            (f"{doc}#pro-annual-plans",))


def payment_state(ws: Workspace) -> str:
    """Failed-payment stage per Billing and Payments."""
    if ws.payment_status != "past_due" or ws.past_due_days is None:
        return ws.payment_status
    d = ws.past_due_days
    if d >= 30:
        return "downgraded"
    if d >= 14:
        return "read_only"
    if d >= 10:
        return "past_due_banner"
    return "retrying"


__all__ = [
    "Decision",
    "RefundAssessment",
    "assess_refund",
    "months_used",
    "payment_state",
]
