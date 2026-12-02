"""Account status lookup (tool 2): tier, billing, contract status and flags.

Returns only what the verified member is allowed to see. Invoice amounts and
history require Owner or Billing Admin, per the Identity Verification Policy.
"""

from __future__ import annotations

from typing import Any

from app.tools.crm import CRM
from app.tools.identity import Identity
from app.tools.policy_rules import payment_state


def get_account_status(crm: CRM, identity: Identity | None) -> dict[str, Any]:
    if identity is None:
        return {"ok": False, "error": "not_verified",
                "message": "Identity must be verified before account details can be shared."}
    ws = crm.get(identity.workspace_id)
    if ws is None:
        return {"ok": False, "error": "not_found", "message": "Workspace not found."}

    today = crm.today
    contract_status = ws.contract_status(today)
    status: dict[str, Any] = {
        "ok": True,
        "workspace_id": ws.workspace_id,
        "workspace_name": ws.name,
        "tier": ws.tier,
        "billing_cycle": ws.billing_cycle,
        "seats": ws.seats,
        "auto_renew": ws.auto_renew,
        "payment_status": payment_state(ws),
        "scheduled_downgrade": ws.scheduled_downgrade,
        "requester": {"name": identity.name, "role": identity.role.value, "verified_via": identity.method},
    }
    if contract_status is not None and ws.contract is not None:
        status["contract"] = {
            "status": contract_status.value,
            "start_date": ws.contract.start_date.isoformat(),
            "end_date": ws.contract.end_date.isoformat(),
            "days_until_end": (ws.contract.end_date - today).days,
            "committed_seats": ws.committed_seats,
            "seats_over_commitment": max(0, ws.seats - (ws.committed_seats or ws.seats)),
            "csm": ws.contract.csm,
        }
    if identity.role.can_manage_billing:
        status["recent_charges"] = [
            {"invoice_number": c.invoice_number, "amount": c.amount, "currency": ws.currency,
             "charged_on": c.charged_on.isoformat(), "days_ago": (today - c.charged_on).days,
             "description": c.description, "duplicate_of": c.duplicate_of}
            for c in sorted(ws.charges, key=lambda c: c.charged_on, reverse=True)[:5]
        ]
        status["refunds_last_90_days"] = [
            {"invoice_number": r.invoice_number, "amount": r.amount, "refunded_on": r.refunded_on.isoformat()}
            for r in ws.refunds if (today - r.refunded_on).days <= 90
        ]
        status["chargeback_open"] = ws.chargeback_open
    return status
