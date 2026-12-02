import asyncio
import re
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

import pytest

from app.rag.chunking import _slug, chunk_corpus
from app.rag.lexical import BM25Retriever
from app.tools.account import get_account_status
from app.tools.actions import ActionService, ActionStatus
from app.tools.crm import CRM, ContractStatus, Role
from app.tools.faults import FaultInjector, FaultMode, ToolError
from app.tools.identity import IdentityService, VerifyStatus
from app.tools.policy_rules import Decision, assess_refund, months_used

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data" / "mock" / "customers.json"
CORPUS = ROOT / "data" / "policies"
TODAY = date(2026, 11, 27)


class Clock:
    def __init__(self) -> None:
        self.t = datetime(2026, 11, 27, 15, 0, tzinfo=UTC)

    def __call__(self) -> datetime:
        return self.t


@pytest.fixture
def crm() -> CRM:
    return CRM(DATA, clock=lambda: TODAY)


@pytest.fixture
def clock() -> Clock:
    return Clock()


@pytest.fixture
def ids(crm: CRM, clock: Clock) -> IdentityService:
    return IdentityService(crm, now=clock)


def verify(ids: IdentityService, email: str, ws: str, session: str = "s1"):
    r = ids.verify_with_factors(session, email, workspace_id=ws)
    assert r.status is VerifyStatus.VERIFIED, r.message
    return r.identity


# ---------------------------------------------------------------- CRM


def test_contract_statuses(crm: CRM):
    assert crm.get("WS-710344").contract_status(TODAY) is ContractStatus.ACTIVE
    assert crm.get("WS-812990").contract_status(TODAY) is ContractStatus.GRACE_PERIOD
    assert crm.get("WS-915467").contract_status(TODAY) is ContractStatus.EXPIRED
    assert crm.get("WS-104233").contract_status(TODAY) is None


def test_pending_renewal_window(crm: CRM):
    ws = crm.get("WS-710344")
    later = ws.contract.end_date - timedelta(days=30)
    assert ws.contract_status(later) is ContractStatus.PENDING_RENEWAL


# ---------------------------------------------------------------- refund rules


def test_months_used_matches_policy_example():
    assert months_used(date(2026, 3, 1), date(2026, 4, 10)) == 2


@pytest.mark.parametrize(
    "ws_id,decision,amount",
    [
        ("WS-104233", Decision.AUTO_APPROVE, 360.0),       # 9 days, full refund, under $500
        ("WS-218840", Decision.HUMAN_REVIEW, 1000.0),      # 40 days, prorated 10/12 of $1,200
        ("WS-441208", Decision.NOT_ELIGIBLE, 0.0),         # chargeback open
        ("WS-552017", Decision.NOT_ELIGIBLE, 0.0),         # 370 days, v2 window passed
        ("WS-710344", Decision.HUMAN_REVIEW, 0.0),         # enterprise -> CSM
    ],
)
def test_refund_assessment(crm: CRM, ws_id: str, decision: Decision, amount: float):
    ws = crm.get(ws_id)
    a = assess_refund(ws, ws.latest_invoice(), TODAY)
    assert a.decision is decision, a.reason
    assert a.amount == amount


def test_monthly_not_refundable_but_duplicate_is(crm: CRM):
    ws = crm.get("WS-330972")
    original = next(c for c in ws.charges if not c.duplicate_of)
    duplicate = next(c for c in ws.charges if c.duplicate_of)
    assert assess_refund(ws, original, TODAY).decision is Decision.NOT_ELIGIBLE
    dup = assess_refund(ws, duplicate, TODAY)
    assert dup.decision is Decision.AUTO_APPROVE and dup.amount == 48.0


def test_v2_policy_applies_to_pre_july_charges(crm: CRM):
    ws = crm.get("WS-104233")
    charge = ws.charges[0]
    from dataclasses import replace
    june = replace(charge, charged_on=date(2026, 6, 20))
    # 20 days later: v3 would prorate, v2 gives a full refund (30-day window).
    a = assess_refund(ws, june, date(2026, 7, 10))
    assert a.policy_version == "2.0" and a.amount == 360.0 and a.decision is Decision.HUMAN_REVIEW  # v2 limit $250


# ---------------------------------------------------------------- identity


def test_verify_with_workspace_id(ids: IdentityService):
    identity = verify(ids, "maya@brightline.example", "WS-104233")
    assert identity.role is Role.OWNER and identity.method == "factors"


def test_verify_with_latest_invoice(ids: IdentityService):
    r = ids.verify_with_factors("s1", "Priya@AcmeRobotics.example", invoice_number="inv-2026-003317")
    assert r.status is VerifyStatus.VERIFIED


def test_correct_details_on_last_attempt_still_verify(ids: IdentityService):
    for remaining in (2, 1):
        r = ids.verify_with_factors("s1", "maya@brightline.example", workspace_id="WS-999999")
        assert r.status is VerifyStatus.FAILED and r.attempts_remaining == remaining
    r = ids.verify_with_factors("s1", "maya@brightline.example", workspace_id="WS-104233")
    assert r.status is VerifyStatus.VERIFIED


def test_lockout_blocks_correct_details(ids: IdentityService, clock: Clock):
    notified = []
    ids.notify_owner = lambda ws, reason: notified.append(ws)
    for _ in range(3):
        r = ids.verify_with_factors("s1", "wrong@brightline.example", workspace_id="WS-104233")
    assert r.status is VerifyStatus.LOCKED and r.escalate
    assert notified == ["WS-104233"]
    # Even a new session can't verify into the locked account for 30 minutes.
    assert ids.verify_with_factors("s2", "maya@brightline.example", workspace_id="WS-104233").status is VerifyStatus.LOCKED
    clock.t += timedelta(minutes=31)
    assert ids.verify_with_factors("s2", "maya@brightline.example", workspace_id="WS-104233").status is VerifyStatus.VERIFIED


def test_failure_message_does_not_reveal_factor(ids: IdentityService):
    a = ids.verify_with_factors("s1", "nobody@x.example", workspace_id="WS-104233").message
    b = ids.verify_with_factors("s2", "maya@brightline.example", workspace_id="WS-000000").message
    assert re.sub(r"\d attempts?", "", a) == re.sub(r"\d attempts?", "", b)


def test_portal_claims_path(ids: IdentityService):
    r = ids.verify_with_claims("s1", {"email": "rhea@globex.example", "email_verified": True,
                                      "metadata": {"workspace_id": "WS-710344"}})
    assert r.status is VerifyStatus.VERIFIED and r.identity.method == "portal_session"
    bad = ids.verify_with_claims("s2", {"email": "rhea@globex.example", "email_verified": True,
                                        "metadata": {"workspace_id": "WS-104233"}})
    assert bad.status is VerifyStatus.FAILED


def test_session_expires_after_60_minutes(ids: IdentityService, clock: Clock):
    verify(ids, "maya@brightline.example", "WS-104233")
    clock.t += timedelta(minutes=61)
    assert ids.current("s1") is None


# ---------------------------------------------------------------- account status


def test_member_cannot_see_invoices(crm: CRM, ids: IdentityService):
    identity = verify(ids, "leo@brightline.example", "WS-104233")
    status = get_account_status(crm, identity)
    assert status["tier"] == "pro" and "recent_charges" not in status


def test_enterprise_status_includes_contract(crm: CRM, ids: IdentityService):
    identity = verify(ids, "bill@initech.example", "WS-812990")
    status = get_account_status(crm, identity)
    assert status["contract"]["status"] == "grace_period"


def test_unverified_status_refused(crm: CRM):
    assert get_account_status(crm, None)["error"] == "not_verified"


# ---------------------------------------------------------------- actions


def test_refund_two_phase_then_completes(crm: CRM, ids: IdentityService):
    identity = verify(ids, "maya@brightline.example", "WS-104233")
    svc = ActionService(crm)
    preview = svc.execute(identity, "issue_refund")
    assert preview.status is ActionStatus.PREVIEW and "$360.00" in preview.message
    assert crm.get("WS-104233").tier == "pro"  # nothing changed yet
    done = svc.execute(identity, "issue_refund", confirmed=True)
    assert done.status is ActionStatus.COMPLETED
    assert crm.get("WS-104233").tier == "free"
    again = svc.execute(identity, "issue_refund", confirmed=True)
    assert again.status is ActionStatus.DENIED


def test_member_role_denied(crm: CRM, ids: IdentityService):
    identity = verify(ids, "leo@brightline.example", "WS-104233")
    r = ActionService(crm).execute(identity, "issue_refund", confirmed=True)
    assert r.status is ActionStatus.DENIED and "Owner or Billing Admin" in r.message


def test_large_refund_escalates_with_ticket(crm: CRM, ids: IdentityService):
    identity = verify(ids, "priya@acmerobotics.example", "WS-218840")
    r = ActionService(crm).execute(identity, "issue_refund")
    assert r.status is ActionStatus.ESCALATED and r.ticket_id and r.route_to == "billing_team"
    assert r.data["refund_amount"] == 1000.0


def test_grace_period_blocks_seat_additions(crm: CRM, ids: IdentityService):
    identity = verify(ids, "bill@initech.example", "WS-812990")
    r = ActionService(crm).execute(identity, "add_seats", {"count": 5}, confirmed=True)
    assert r.status is ActionStatus.DENIED and r.data["contract_status"] == "grace_period"


def test_active_enterprise_seats_route_to_csm(crm: CRM, ids: IdentityService):
    identity = verify(ids, "rhea@globex.example", "WS-710344")
    r = ActionService(crm).execute(identity, "add_seats", {"count": 5}, confirmed=True)
    assert r.status is ActionStatus.ESCALATED and r.route_to == "csm"


def test_unverified_action_denied(crm: CRM):
    assert ActionService(crm).execute(None, "cancel_renewal", confirmed=True).status is ActionStatus.DENIED


def test_free_upgrade(crm: CRM, ids: IdentityService):
    identity = verify(ids, "jo@pixelpals.example", "WS-608551")
    svc = ActionService(crm)
    assert svc.execute(identity, "upgrade_to_pro", {"billing_cycle": "annual", "seats": 3}).data["price"] == 360
    assert svc.execute(identity, "upgrade_to_pro", {"billing_cycle": "annual", "seats": 3}, confirmed=True).status is ActionStatus.COMPLETED
    assert crm.get("WS-608551").tier == "pro"


# ---------------------------------------------------------------- faults


def test_forced_fault_fires_once():
    f = FaultInjector()
    f.force_next("get_account_status", FaultMode.ERROR)
    with pytest.raises(ToolError):
        asyncio.run(f.before_call("get_account_status", timeout_s=0.1))
    asyncio.run(f.before_call("get_account_status", timeout_s=0.1))  # second call is clean


# ---------------------------------------------------------------- citations + lexical retrieval


def _all_citations() -> set[str]:
    cites: set[str] = set()
    for path in (ROOT / "backend" / "app" / "tools").glob("*.py"):
        text = path.read_text()
        cites.update(re.findall(r'"([a-z0-9-]+#[a-z0-9-]+)"', text))
        cites.update(re.findall(r'f"\{doc\}#([a-z0-9-]+)"', text) and
                     {f"{d}#{s}" for s in re.findall(r'f"\{doc\}#([a-z0-9-]+)"', text)
                      for d in ("refund-policy", "refund-policy-v2")})
    return cites


def test_every_tool_citation_resolves_to_a_chunk():
    chunks = chunk_corpus(CORPUS)
    index = {(c.doc_id, _slug(c.metadata["heading_path"][-1])) for c in chunks}
    # Sections with no direct body (heading followed by subsections) are valid targets too.
    for c in chunks:
        for h in c.metadata["heading_path"]:
            index.add((c.doc_id, _slug(h)))
    missing = [cite for cite in _all_citations() if tuple(cite.split("#")) not in index]
    assert not missing, missing


def test_lexical_retriever_respects_tier_filter():
    r = BM25Retriever(chunk_corpus(CORPUS))
    pro = r.search("refund annual plan within days", tier="pro", k=3)
    assert {"refund-policy", "faq"} & {x.chunk.doc_id for x in pro}
    assert "refund-policy" in {x.chunk.doc_id for x in pro}
    assert all("pro" in x.chunk.metadata["tiers"] for x in pro)
    ent = r.search("refund", tier="enterprise", k=5)
    assert all("enterprise" in x.chunk.metadata["tiers"] for x in ent)
    assert all(x.chunk.metadata["status"] == "current" for x in pro + ent)


GAP_QUESTIONS = [
    "Do you offer nonprofit discounts?", "can I pay with crypto bitcoin", "self hosted on premises deployment",
    "does the mobile app work offline", "do you have a reseller partner program", "student education discount",
]
COVERED_QUESTIONS = [
    "how long is the refund window for annual plans", "what happens if my payment fails",
    "how do I reset two factor authentication lost phone", "what is the uptime sla for enterprise",
    "how many members on free plan", "can I switch from monthly to annual billing", "notifications not arriving email",
    "cancel enterprise contract notice", "is orbitask hipaa compliant", "github commits not linking to tasks",
]


@pytest.mark.parametrize("question", GAP_QUESTIONS)
def test_lexical_gap_questions_fall_below_threshold(question):
    hits = BM25Retriever(chunk_corpus(CORPUS)).search(question, k=1)
    assert not hits or hits[0].score < 0.40, (question, hits[0].score)


@pytest.mark.parametrize("question", COVERED_QUESTIONS)
def test_lexical_covered_questions_clear_threshold(question):
    hits = BM25Retriever(chunk_corpus(CORPUS)).search(question, k=1)
    assert hits and hits[0].score >= 0.40, (question, hits[0].score if hits else None)


def test_refund_ignores_an_invoice_param_that_is_not_an_invoice_number(crm: CRM):
    """Browser test: the router put the workspace ID in invoice_number and Priya got "couldn't find a charge"."""
    ids, acts = IdentityService(crm), ActionService(crm)
    ids.verify_with_factors("s", "priya@acmerobotics.example", workspace_id="WS-218840")
    priya = ids.current("s")
    assert acts.execute(priya, "issue_refund", {"invoice_number": "WS-218840"}).status is ActionStatus.ESCALATED
    # A real invoice number from another workspace is still refused.
    assert acts.execute(priya, "issue_refund", {"invoice_number": "INV-2026-004181"}).status is ActionStatus.DENIED
