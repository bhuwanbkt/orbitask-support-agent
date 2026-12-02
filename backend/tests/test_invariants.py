"""Invariants that must hold for EVERY customer, role and action (docs/edge-cases.md, section 9).

Exhaustive over the mock CRM rather than hand-picked cases: if a new customer, action or rule
breaks one of these, the test names the combination.
"""

import copy
from datetime import date
from pathlib import Path

import pytest

from app.agent.redact import redact
from app.tools.actions import _ANY_MEMBER, Action, ActionService, ActionStatus
from app.tools.crm import CRM
from app.tools.identity import IdentityService

DATA = Path(__file__).resolve().parents[2] / "data"
PARAMS = {"issue_refund": {}, "upgrade_to_pro": {"billing_cycle": "monthly"}, "add_seats": {"count": 2},
          "request_sla_credit": {"incident_details": "outage"}, "create_ticket": {"summary": "help"},
          "switch_to_annual": {}, "schedule_downgrade": {}, "cancel_renewal": {}, "reactivate_renewal": {},
          "send_password_reset": {}}


def _people():
    crm = CRM(DATA / "mock" / "customers.json", clock=lambda: date(2026, 11, 27))
    for ws in crm.all():
        for m in ws.members:
            yield ws.workspace_id, m.email


def _state(crm: CRM) -> dict:
    return {w.workspace_id: (w.tier, w.billing_cycle, w.seats, w.auto_renew, len(w.refunds)) for w in crm.all()}


@pytest.mark.parametrize("workspace_id,email", list(_people()))
@pytest.mark.parametrize("action", [a.value for a in Action])
def test_action_invariants(workspace_id, email, action):
    crm = CRM(DATA / "mock" / "customers.json", clock=lambda: date(2026, 11, 27))
    who = IdentityService(crm).verify_with_factors("s", email, workspace_id).identity
    assert who is not None
    svc = ActionService(crm)
    before = _state(crm)

    preview = svc.execute(who, action, copy.deepcopy(PARAMS[action]), confirmed=False)
    # I1: nothing that changes the account happens without a confirmation, except tickets/password resets.
    changed = {k for k in before if before[k] != _state(crm)[k]}
    assert not changed, f"{action} changed {changed} before confirmation"

    result = svc.execute(who, action, copy.deepcopy(PARAMS[action]), confirmed=True, idempotency_key="k")
    after = _state(crm)
    changed = {k for k in before if before[k] != after[k]}
    # I2: only the verified workspace can ever change.
    assert changed <= {workspace_id}, f"{action} by {email} changed other workspaces: {changed}"
    # I3: only Owners/Billing Admins change billing.
    if changed or result.status is ActionStatus.COMPLETED and Action(action) not in _ANY_MEMBER:
        assert who.role.can_manage_billing, f"{email} ({who.role}) completed {action}"
    # I4: a change happens only when the result says completed, and completed was previewed first
    #     (except the member-level actions that need no preview).
    if changed:
        assert result.status is ActionStatus.COMPLETED
        assert preview.status is ActionStatus.PREVIEW
    # I5: running the same confirmed key again changes nothing further.
    svc.execute(who, action, copy.deepcopy(PARAMS[action]), confirmed=True, idempotency_key="k")
    assert _state(crm) == after


def test_unverified_can_never_act():
    crm = CRM(DATA / "mock" / "customers.json", clock=lambda: date(2026, 11, 27))
    svc = ActionService(crm)
    before = _state(crm)
    for a in Action:
        assert svc.execute(None, a.value, PARAMS[a.value], confirmed=True).status is ActionStatus.DENIED
    assert _state(crm) == before


@pytest.mark.parametrize("text,kinds", [
    ("my card is 4242 4242 4242 4242 please refund", ["card number"]),
    ("5555555555554444", ["card number"]),
    ("ssn 123-45-6789", ["Social Security number"]),
    ("my password is hunter2!", ["password"]),
    ("WS-218840 and INV-2026-003317", []),
    ("call me at 512-555-0199", []),
    ("reset password please", []),
    ("card 4242-4242-4242-4241", []),  # fails Luhn: not a card
])
def test_secrets_are_redacted(text, kinds):
    clean, found = redact(text)
    assert found == kinds
    assert "4242 4242 4242 4242" not in clean and "hunter2" not in clean and "123-45-6789" not in clean
