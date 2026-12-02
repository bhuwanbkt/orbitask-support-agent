"""The identity-change policy (app/agent/session_identity.py), case by case."""

from types import SimpleNamespace

import pytest

from app.agent.session_identity import IdentityDecision as D
from app.agent.session_identity import decide
from app.sessions import SessionState

PRIYA = SimpleNamespace(email="priya@acmerobotics.example", workspace_id="WS-218840", method="factors")
PRIYA_PORTAL = SimpleNamespace(email="priya@acmerobotics.example", workspace_id="WS-218840", method="portal_session")
INVOICES = {"INV-2026-003317": "WS-218840", "INV-2026-001111": "WS-104233"}


def run(current, ids, intent="provide_verification", switches=0, max_switches=2):
    return decide(current, ids, intent=intent, switches_so_far=switches, max_switches=max_switches,
                  workspace_of_invoice=INVOICES.get)


@pytest.mark.parametrize("ids,intent,expected", [
    # nobody verified yet
    ({"email": "leo@brightline.example"}, "provide_verification", D.NONE),
])
def test_no_current_identity(ids, intent, expected):
    assert run(None, ids, intent) is expected


@pytest.mark.parametrize("ids,intent,expected", [
    ({}, "account_action", D.SAME_PERSON),                                                    # "refund my last charge"
    ({"email": "PRIYA@acmerobotics.example", "workspace_id": "WS-218840"}, "provide_verification", D.SAME_PERSON),
    ({"workspace_id": "WS-218840"}, "provide_verification", D.SAME_PERSON),                   # own details again
    ({"invoice_number": "INV-2026-003317"}, "provide_verification", D.SAME_PERSON),           # own invoice
    ({"email": "tom@acmerobotics.example"}, "account_action", D.IGNORE),                      # "add tom@… as a seat"
    ({"email": "leo@brightline.example"}, "provide_verification", D.SWITCH),                  # lone other email
    ({"workspace_id": "WS-104233"}, "provide_verification", D.SWITCH),                        # lone other workspace
    ({"email": "tom@acmerobotics.example", "workspace_id": "WS-218840"}, "account_action", D.SWITCH),  # same ws, other person
    ({"email": "leo@brightline.example", "workspace_id": "WS-104233"}, "account_action", D.SWITCH),    # full set in a request
    ({"invoice_number": "INV-2026-001111"}, "provide_verification", D.SWITCH),                # another workspace's invoice
    ({"invoice_number": "INV-2099-999999"}, "provide_verification", D.SWITCH),                # unknown invoice
])
def test_verified_session(ids, intent, expected):
    assert run(PRIYA, ids, intent) is expected


def test_portal_identity_cannot_be_switched_from_chat():
    assert run(PRIYA_PORTAL, {"email": "leo@brightline.example", "workspace_id": "WS-104233"}) is D.REFUSE_PORTAL
    assert run(PRIYA_PORTAL, {"workspace_id": "WS-218840"}) is D.SAME_PERSON


def test_switch_limit():
    other = {"email": "leo@brightline.example", "workspace_id": "WS-104233"}
    assert run(PRIYA, other, switches=1, max_switches=2) is D.SWITCH
    assert run(PRIYA, other, switches=2, max_switches=2) is D.LIMIT_REACHED


def test_new_context_hides_previous_identity_from_model():
    s = SessionState("sess-x")
    s.add("user", "priya@acmerobotics.example WS-218840", "chat")
    s.add("assistant", "Your $1,000 refund is escalated, ticket TCK-1001.", "chat")
    s.start_new_context()
    s.add("user", "leo@brightline.example", "chat")
    recent = " ".join(m["content"] for m in s.recent(12))
    assert "1,000" not in recent and "priya" not in recent
    assert "leo@" in recent
    assert len(s.history) == 3  # transcript kept for audit
    assert "1,000" not in s.summary_for_voice()


def test_replaced_detail_is_acknowledged():
    from app.agent.prompts import ask_missing_factors
    msg = ask_missing_factors({"email": "priya@acmerobotics.example"}, replaced=["email"])
    assert msg.startswith("Got it, I'll use the new email instead") and "workspace ID" in msg
