"""Simulated account actions (tool 4), gated by verification, role, tier and contract status.

Every action is two-phase: a call with ``confirmed=False`` returns a preview
the agent must read back to the customer. Only an explicit "yes" from the
customer leads to a second call with ``confirmed=True``.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field, replace
from datetime import date, timedelta
from enum import Enum
from typing import Any

from app.tools.crm import CRM, ContractStatus, Refund, Workspace
from app.tools.identity import Identity
from app.tools.policy_rules import Decision, assess_refund

_INVOICE = re.compile(r"INV-\d{4}-\d{6}")


class ActionStatus(str, Enum):
    PREVIEW = "needs_confirmation"
    COMPLETED = "completed"
    ESCALATED = "escalated"
    DENIED = "denied"


class Action(str, Enum):
    ISSUE_REFUND = "issue_refund"
    CANCEL_RENEWAL = "cancel_renewal"
    REACTIVATE_RENEWAL = "reactivate_renewal"
    UPGRADE_TO_PRO = "upgrade_to_pro"
    SWITCH_TO_ANNUAL = "switch_to_annual"
    SCHEDULE_DOWNGRADE = "schedule_downgrade"
    ADD_SEATS = "add_seats"
    REQUEST_SLA_CREDIT = "request_sla_credit"
    SEND_PASSWORD_RESET = "send_password_reset"
    CREATE_TICKET = "create_ticket"


# Actions any verified member may take; everything else needs Owner/Billing Admin.
_ANY_MEMBER = {Action.SEND_PASSWORD_RESET, Action.CREATE_TICKET}


@dataclass(frozen=True)
class ActionResult:
    action: str
    status: ActionStatus
    message: str
    data: dict[str, Any] = field(default_factory=dict)
    citations: tuple[str, ...] = ()
    ticket_id: str | None = None
    route_to: str | None = None


_NUMBER_WORDS = {w: i for i, w in enumerate(
    ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten", "eleven", "twelve", "thirteen", "fourteen", "fifteen", "sixteen", "seventeen", "eighteen", "nineteen", "twenty"])}


def as_count(value: Any) -> int | None:
    """Seat counts arrive from an LLM as 5, "5", "five", 5.0 or "a few": accept whole numbers only."""
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, float) and value.is_integer():
        return int(value)
    text = str(value or "").strip().lower()
    if text.isdigit():
        return int(text)
    return _NUMBER_WORDS.get(text)


SEAT_PRICE = {"monthly": 12.0, "annual": 120.0}  # list price per seat per billing period (Plans & Pricing)


def seat_cost(ws: Workspace, count: int, today: date) -> dict[str, Any]:
    """Prorated price of adding seats now, plus what they add at renewal."""
    cycle = ws.billing_cycle if ws.billing_cycle in SEAT_PRICE else "monthly"
    period = 365 if cycle == "annual" else 30
    last = ws.latest_invoice()
    start = last.charged_on if last else today
    renews_on = start + timedelta(days=period)
    while renews_on <= today:  # a charge older than one period: roll forward to the current one
        renews_on += timedelta(days=period)
    days_left = (renews_on - today).days
    recurring = round(count * SEAT_PRICE[cycle], 2)
    return {"prorated": round(recurring * days_left / period, 2), "recurring": recurring, "per_seat": SEAT_PRICE[cycle],
            "days_left": days_left,
            "unit": "year" if cycle == "annual" else "month", "renews_on": renews_on}


class ActionService:
    def __init__(self, crm: CRM) -> None:
        self.crm = crm
        # Confirmed executions by idempotency key: a retried or double-submitted "yes" returns the
        # first result instead of running the change twice. (Production: a TTL'd Redis key, and the
        # same key passed to the billing provider.)
        self._executed: dict[str, ActionResult] = {}

    def reset(self) -> None:
        """Forget past confirmations (used with CRM.reset when the demo data is restored)."""
        self._executed.clear()

    def _ticket(self, ws: Workspace, identity: Identity, team: str, summary: str) -> str:
        ticket_id = self.crm.next_ticket_id()
        self.crm.mutate(ws.workspace_id, lambda w: w.tickets.append(
            {"ticket_id": ticket_id, "team": team, "summary": summary, "requested_by": identity.email}))
        return ticket_id

    def _escalate(self, action: Action, ws: Workspace, identity: Identity, team: str, message: str,
                  citations: tuple[str, ...], data: dict[str, Any] | None = None) -> ActionResult:
        ticket = self._ticket(ws, identity, team, f"{action.value}: {message}")
        return ActionResult(action.value, ActionStatus.ESCALATED, message, data or {}, citations, ticket, team)

    def execute(self, identity: Identity | None, action: str, params: dict[str, Any] | None = None,
                confirmed: bool = False, idempotency_key: str | None = None) -> ActionResult:
        if confirmed and idempotency_key and idempotency_key in self._executed:
            return self._executed[idempotency_key]
        result = self._execute(identity, action, params, confirmed)
        if confirmed and idempotency_key and result.status is ActionStatus.COMPLETED:
            self._executed[idempotency_key] = result
        return result

    def _execute(self, identity: Identity | None, action: str, params: dict[str, Any] | None,
                 confirmed: bool) -> ActionResult:
        params = params or {}
        try:
            act = Action(action)
        except ValueError:
            return ActionResult(action, ActionStatus.DENIED, f"Unknown action '{action}'.")

        if identity is None:
            return ActionResult(act.value, ActionStatus.DENIED,
                                "I need to verify your identity before making changes to an account.",
                                citations=("identity-verification-policy#when-verification-is-required",))
        ws = self.crm.get(identity.workspace_id)
        if ws is None:
            return ActionResult(act.value, ActionStatus.DENIED, "Workspace not found.")

        if act not in _ANY_MEMBER and not identity.role.can_manage_billing:
            return ActionResult(act.value, ActionStatus.DENIED,
                                "Only a workspace Owner or Billing Admin can do this. You could ask your workspace Owner to contact us.",
                                citations=("identity-verification-policy#role-requirements-for-actions",))

        handler = getattr(self, f"_{act.value}")
        result: ActionResult = handler(ws, identity, params, confirmed)
        return result

    # -- helpers ------------------------------------------------------------

    def _enterprise_route(self, act: Action, ws: Workspace, identity: Identity, what: str) -> ActionResult | None:
        if ws.tier != "enterprise":
            return None
        status = ws.contract_status(self.crm.today)
        csm = ws.contract.csm if ws.contract else "your CSM"
        return self._escalate(act, ws, identity, "csm",
                              f"{what} for Enterprise workspaces is handled by your Customer Success Manager, {csm}. I've sent them the request.",
                              ("support-channels-and-escalation#when-the-ai-assistant-must-hand-off-to-a-human",),
                              {"contract_status": status.value if status else None})

    @staticmethod
    def _preview(act: Action, message: str, data: dict[str, Any], cites: tuple[str, ...]) -> ActionResult:
        return ActionResult(act.value, ActionStatus.PREVIEW, message, data, cites)

    # -- actions ------------------------------------------------------------

    def _issue_refund(self, ws: Workspace, identity: Identity, params: dict[str, Any], confirmed: bool) -> ActionResult:
        act = Action.ISSUE_REFUND
        invoice = str(params.get("invoice_number") or "").strip().upper()
        if invoice and not _INVOICE.fullmatch(invoice):
            # Browser test: the router sometimes fills invoice_number with something else (the workspace ID), and
            # Priya got "I couldn't find a charge to refund". Only a real invoice number picks a specific charge.
            invoice = ""
        if invoice:
            charge = next((c for c in ws.charges if c.invoice_number == invoice), None)
        else:
            # No invoice named: an unrefunded duplicate / erroneous charge is what "I was charged twice" means, and
            # it's the one refundable on any plan. Otherwise the latest charge.
            refunded = {r.invoice_number for r in ws.refunds}
            erroneous = [c for c in ws.charges if (c.duplicate_of or c.cancelled_renewal) and c.invoice_number not in refunded]
            charge = max(erroneous, key=lambda c: c.charged_on) if erroneous else ws.latest_invoice()
        if charge is None:
            return ActionResult(act.value, ActionStatus.DENIED, "I couldn't find a charge to refund on this workspace.",
                                citations=("refund-policy#free-plan",))
        if any(r.invoice_number == charge.invoice_number for r in ws.refunds):
            return ActionResult(act.value, ActionStatus.DENIED,
                                f"Invoice {charge.invoice_number} has already been refunded.")

        a = assess_refund(ws, charge, self.crm.today)
        data = {"invoice_number": charge.invoice_number, "charge_amount": charge.amount,
                "refund_amount": a.amount, "policy_version": a.policy_version, "decision": a.decision.value,
                "charged_on": charge.charged_on.isoformat(), "currency": ws.currency}
        if a.decision is Decision.NOT_ELIGIBLE:
            return ActionResult(act.value, ActionStatus.DENIED, a.reason, data, a.citations)
        if a.decision is Decision.HUMAN_REVIEW:
            team = a.route_to or "billing_team"
            return self._escalate(act, ws, identity, team, a.reason, a.citations, data)

        if not confirmed:
            downgrade = "" if charge.duplicate_of else " Your workspace will move to the Free plan immediately."
            # Describe the charge (amount, date) and give the invoice number in brackets: customers recognise "your
            # $360 charge from November 21", not an ID they never typed (found in the voice test).
            when = f"{charge.charged_on:%B} {charge.charged_on.day}"
            kind = "duplicate " if charge.duplicate_of else ""
            what = (f"your {kind}${charge.amount:,.2f} charge from {when}" if a.amount == charge.amount
                    else f"${a.amount:,.2f} of your {kind}${charge.amount:,.2f} charge from {when}")
            return self._preview(act, f"I can refund {what} (invoice {charge.invoice_number}) to the original payment method; it "
                                      f"arrives in 5–10 business days.{downgrade} Shall I go ahead?",
                                 data, a.citations)

        refund = Refund(charge.invoice_number, a.amount, self.crm.today, "customer request", automated=True)

        def apply(w: Workspace) -> None:
            w.refunds.append(refund)
            if not charge.duplicate_of:
                w.tier, w.billing_cycle, w.auto_renew = "free", None, False

        self.crm.mutate(ws.workspace_id, apply)
        return ActionResult(act.value, ActionStatus.COMPLETED,
                            f"Done. ${a.amount:,.2f} is on its way back to the original payment method and should arrive in 5–10 business days.",
                            {**data, "refund_id": f"RF-{charge.invoice_number[-6:]}"}, a.citations)

    def _cancel_renewal(self, ws: Workspace, identity: Identity, params: dict[str, Any], confirmed: bool) -> ActionResult:
        act = Action.CANCEL_RENEWAL
        if (routed := self._enterprise_route(act, ws, identity, "Non-renewal")) is not None:
            return replace(routed, citations=("cancellation-and-account-deletion#ending-an-enterprise-subscription",))
        if ws.tier != "pro":
            return ActionResult(act.value, ActionStatus.DENIED, "There's no paid subscription to cancel on this workspace.")
        if not ws.auto_renew:
            return ActionResult(act.value, ActionStatus.DENIED, "Auto-renewal is already off for this workspace.")
        cites = ("cancellation-and-account-deletion#cancelling-a-pro-subscription",)
        if not confirmed:
            return self._preview(act, "I'll turn off auto-renewal. You keep Pro until the end of the current billing period, then the workspace moves to Free. This doesn't issue a refund by itself. Shall I go ahead?",
                                 {"billing_cycle": ws.billing_cycle}, cites)
        self.crm.mutate(ws.workspace_id, lambda w: setattr(w, "auto_renew", False))
        return ActionResult(act.value, ActionStatus.COMPLETED,
                            "Auto-renewal is off. You can reactivate any time before the period ends.", {}, cites)

    def _reactivate_renewal(self, ws: Workspace, identity: Identity, params: dict[str, Any], confirmed: bool) -> ActionResult:
        act = Action.REACTIVATE_RENEWAL
        if ws.tier != "pro" or ws.auto_renew:
            return ActionResult(act.value, ActionStatus.DENIED, "There's no cancelled Pro subscription to reactivate.")
        cites = ("cancellation-and-account-deletion#cancelling-a-pro-subscription",)
        if not confirmed:
            return self._preview(act, "I'll turn auto-renewal back on with no change to your billing date. Go ahead?", {}, cites)
        self.crm.mutate(ws.workspace_id, lambda w: setattr(w, "auto_renew", True))
        return ActionResult(act.value, ActionStatus.COMPLETED, "Auto-renewal is back on.", {}, cites)

    def _upgrade_to_pro(self, ws: Workspace, identity: Identity, params: dict[str, Any], confirmed: bool) -> ActionResult:
        act = Action.UPGRADE_TO_PRO
        if ws.tier != "free":
            return ActionResult(act.value, ActionStatus.DENIED, f"This workspace is already on {ws.tier.title()}.")
        cycle = params.get("billing_cycle", "monthly")
        seats = as_count(params.get("seats")) if params.get("seats") not in (None, "") else max(1, len(ws.members))
        if cycle not in ("monthly", "annual") or not seats or seats < 1:
            return ActionResult(act.value, ActionStatus.DENIED, "Please choose monthly or annual billing and at least 1 seat.")
        price = seats * (12 if cycle == "monthly" else 120)
        cites = ("plan-changes-and-seats#free-to-pro", "plans-and-pricing#pro-plan")
        if not confirmed:
            unit = "month" if cycle == "monthly" else "year"
            return self._preview(act, f"Upgrading to Pro {cycle} with {seats} seat{'s' if seats != 1 else ''} costs ${price:,.2f} per {unit}, starting today. Shall I upgrade?",
                                 {"seats": seats, "billing_cycle": cycle, "price": price}, cites)

        def apply(w: Workspace) -> None:
            w.tier, w.billing_cycle, w.seats, w.auto_renew = "pro", cycle, seats, True

        self.crm.mutate(ws.workspace_id, apply)
        return ActionResult(act.value, ActionStatus.COMPLETED, "You're on Pro now. All Free limits are lifted.",
                            {"seats": seats, "billing_cycle": cycle, "price": price}, cites)

    def _switch_to_annual(self, ws: Workspace, identity: Identity, params: dict[str, Any], confirmed: bool) -> ActionResult:
        act = Action.SWITCH_TO_ANNUAL
        if ws.tier != "pro" or ws.billing_cycle != "monthly":
            return ActionResult(act.value, ActionStatus.DENIED, "Only Pro monthly workspaces can switch to annual billing.")
        price = ws.seats * 120
        cites = ("plan-changes-and-seats#pro-monthly-to-pro-annual",)
        if not confirmed:
            return self._preview(act, f"Switching to annual billing costs ${price:,.2f} for 12 months, starting today, with the unused part of this month credited. Shall I switch?",
                                 {"price": price}, cites)
        self.crm.mutate(ws.workspace_id, lambda w: setattr(w, "billing_cycle", "annual"))
        return ActionResult(act.value, ActionStatus.COMPLETED, "You're on annual billing now.", {"price": price}, cites)

    def _schedule_downgrade(self, ws: Workspace, identity: Identity, params: dict[str, Any], confirmed: bool) -> ActionResult:
        act = Action.SCHEDULE_DOWNGRADE
        if ws.tier != "pro":
            return ActionResult(act.value, ActionStatus.DENIED, "Only Pro workspaces can be downgraded to Free.")
        cites = ("plan-changes-and-seats#downgrading-from-pro-to-free",)
        if not confirmed:
            return self._preview(act, "The downgrade takes effect at the end of your billing period. Then Free limits apply: 5 members, 3 active projects (others archived, not deleted), 2 GB storage and 2 integrations. Shall I schedule it?",
                                 {}, cites)
        self.crm.mutate(ws.workspace_id, lambda w: setattr(w, "scheduled_downgrade", True))
        return ActionResult(act.value, ActionStatus.COMPLETED, "Your downgrade is scheduled. You can cancel it any time before it takes effect.", {}, cites)

    def _add_seats(self, ws: Workspace, identity: Identity, params: dict[str, Any], confirmed: bool) -> ActionResult:
        act = Action.ADD_SEATS
        count = as_count(params.get("count")) or 0
        if ws.tier == "enterprise":
            status = ws.contract_status(self.crm.today)
            if status in (ContractStatus.GRACE_PERIOD, ContractStatus.EXPIRED, ContractStatus.SUSPENDED, ContractStatus.TERMINATED):
                label = status.value.replace("_", " ")
                return ActionResult(act.value, ActionStatus.DENIED,
                                    f"Seats can't be added while the contract is in {label} status. Your CSM can help once the renewal is signed.",
                                    {"contract_status": status.value},
                                    ("enterprise-contract-terms#what-support-can-do-in-each-status",))
            return self._enterprise_route(act, ws, identity, "Adding seats")  # type: ignore[return-value]
        if count < 1 and ws.tier == "pro":
            # Asked only after the blockers above: don't ask "how many?" when the answer would be "you can't".
            return ActionResult(act.value, ActionStatus.DENIED, "How many seats would you like to add?")
        if ws.tier != "pro":
            return ActionResult(act.value, ActionStatus.DENIED, "Seats can be added on Pro. Would you like to upgrade first?")
        if ws.seats + count > 250:
            return ActionResult(act.value, ActionStatus.DENIED, "Pro supports up to 250 members. Larger teams need Enterprise.",
                                citations=("plans-and-pricing#pro-plan",))
        cites = ("plan-changes-and-seats#pro", "plans-and-pricing#pro-plan")
        if not confirmed:
            # A money preview must say what it costs (live test: "Shall I add them?" with no price). Seats are
            # prorated for the rest of the current billing period (Plan Changes & Seats), at list price.
            cost = seat_cost(ws, count, self.crm.today)
            s_ = "s" if count != 1 else ""
            msg = (f"Adding {count} seat{s_} costs ${cost['prorated']:,.2f} today (prorated for the {cost['days_left']} "
                   f"days left in your current billing period), then ${cost['recurring']:,.2f} more per "
                   f"{cost['unit']} in total for all {count} (${cost['per_seat']:,.2f} per seat) from your renewal on "
                   f"{cost['renews_on']:%B} {cost['renews_on'].day}. "
                   f"They're available immediately. Shall I add them?")
            return self._preview(act, msg, {"count": count, "prorated": cost["prorated"],
                                            "recurring": cost["recurring"], "renews_on": cost["renews_on"].isoformat()},
                                 cites)
        self.crm.mutate(ws.workspace_id, lambda w: setattr(w, "seats", w.seats + count))
        return ActionResult(act.value, ActionStatus.COMPLETED, f"Added {count} seat{'s' if count != 1 else ''}. You now have {ws.seats} seats.",
                            {"seats": ws.seats}, cites)

    def _request_sla_credit(self, ws: Workspace, identity: Identity, params: dict[str, Any], confirmed: bool) -> ActionResult:
        act = Action.REQUEST_SLA_CREDIT
        cites = ("service-level-agreement#requesting-a-service-credit",)
        if ws.tier == "free":
            return ActionResult(act.value, ActionStatus.DENIED, "The Free plan doesn't include an uptime commitment or service credits.",
                                citations=("service-level-agreement#uptime-commitments",))
        details = str(params.get("incident_details") or "").strip()
        if not details:
            return ActionResult(act.value, ActionStatus.DENIED, "Please share the dates and approximate times of the downtime.", citations=cites)
        if not confirmed:
            return self._preview(act, "I'll open a service credit request with those incident details for the billing team to review. Credits apply to your next invoice. Go ahead?",
                                 {"incident_details": details}, cites)
        return self._escalate(act, ws, identity, "billing_team",
                              "Your service credit request is open. The billing team will review it.", cites,
                              {"incident_details": details})

    def _send_password_reset(self, ws: Workspace, identity: Identity, params: dict[str, Any], confirmed: bool) -> ActionResult:
        act = Action.SEND_PASSWORD_RESET
        cites = ("account-access-and-security#resetting-a-password",)
        if ws.tier == "enterprise":
            return ActionResult(act.value, ActionStatus.DENIED,
                                "If your workspace uses single sign-on, password reset is managed by your company's IT administrator.",
                                citations=("account-access-and-security#workspaces-using-single-sign-on-sso",))
        if not confirmed:
            return self._preview(act, f"I'll send a reset link to {identity.masked_email()}. It expires in 60 minutes. Send it?", {}, cites)
        return ActionResult(act.value, ActionStatus.COMPLETED, f"Sent. Check {identity.masked_email()}, including spam.", {}, cites)

    def _create_ticket(self, ws: Workspace, identity: Identity, params: dict[str, Any], confirmed: bool) -> ActionResult:
        team = str(params.get("team") or "support")
        summary = str(params.get("summary") or "Customer requested a human agent")
        return self._escalate(Action.CREATE_TICKET, ws, identity, team,
                              "I've created a ticket with a summary of our conversation, so you won't need to repeat yourself.",
                              ("support-channels-and-escalation#handoff-response-times",), {"summary": summary})
