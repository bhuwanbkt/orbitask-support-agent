"""Edge cases from docs/edge-cases.md that don't need the LLM graph."""

from datetime import date
from pathlib import Path

import pytest

from app.agent.router import (
    confirmation_is_clear,
    conflicting_identifiers,
    extract_identifiers,
    normalize_spoken_identifiers,
    quick_confirmation,
)
from app.api.ratelimit import RateLimiter, client_key
from app.rag.chunking import chunk_corpus
from app.rag.lexical import BM25Retriever
from app.tools.actions import ActionService, ActionStatus, as_count
from app.tools.crm import CRM
from app.tools.identity import IdentityService

DATA = Path(__file__).resolve().parents[2] / "data"

# ----------------------------------------------------------------- confirmations (E1)


@pytest.mark.parametrize("text", ["yes", "Yes!", "yes please", "ok", "Sure, go ahead.", "do it", "Confirm."])
def test_pure_yes_is_quick_confirm(text):
    assert quick_confirmation(text) == "confirm"


@pytest.mark.parametrize("text", ["no", "No thanks", "not now", "cancel it", "please don't"])
def test_pure_no_is_quick_decline(text):
    assert quick_confirmation(text) == "decline"


@pytest.mark.parametrize("text", ["yes but only refund half", "ok, how long does it take?", "yes?",
                                  "sure, but cancel renewal instead", "no wait, yes", "no, actually yes do it",
                                  "Yes. Also what is the SLA?", "correct me if wrong, is it 14 days?",
                                  "ok if it doesn't downgrade me", "yes, maybe later"])
def test_hedged_reply_is_never_a_confirmation(text):
    assert quick_confirmation(text) is None
    assert not confirmation_is_clear(text, "confirm")


@pytest.mark.parametrize("text,hedged", [("yes but only refund half", True), ("no wait, yes", True),
                                         ("ok, how long does it take?", True), ("yes", False), ("no thanks", False),
                                         ("yes, go ahead and refund it", False), ("refund only half", False)])
def test_is_hedged_reply(text, hedged):
    from app.agent.router import is_hedged_reply
    assert is_hedged_reply(text) is hedged


def test_clear_long_yes_still_allowed_via_router():
    assert quick_confirmation("yes, go ahead and refund it") is None   # not a pure yes: goes to the router…
    assert confirmation_is_clear("yes, go ahead and refund it", "confirm")  # …and the router's confirm stands


# ----------------------------------------------------------------- identifiers (E2, E3)


def test_two_emails_or_workspaces_are_conflicting():
    assert conflicting_identifiers("a@b.co or c@d.co")
    assert conflicting_identifiers("WS-111111 WS-222222")
    assert not conflicting_identifiers("a@b.co A@B.co WS-111111")


@pytest.mark.parametrize("spoken,expected", [
    ("my email is priya at acmerobotics dot example", {"email": "priya@acmerobotics.example"}),
    ("Priya at acme-robotics dot example, w.s. 218840", {"email": "priya@acme-robotics.example", "workspace_id": "WS-218840"}),
    ("workspace W S 2 1 8 8 4 0", {"workspace_id": "WS-218840"}),
])
def test_spoken_identifiers(spoken, expected):
    assert extract_identifiers(normalize_spoken_identifiers(spoken)) == expected


def test_identifier_formats():
    assert extract_identifiers("PRIYA@AcmeRobotics.example ws 218840") == {
        "email": "priya@acmerobotics.example", "workspace_id": "WS-218840"}
    assert extract_identifiers("my email is priya@acmerobotics.example.") == {"email": "priya@acmerobotics.example"}
    assert extract_identifiers("WS-2188400") == {}  # 7 digits is not a workspace ID


# ----------------------------------------------------------------- actions (E4, E5)


@pytest.fixture
def svc():
    crm = CRM(DATA / "mock" / "customers.json", clock=lambda: date(2026, 11, 27))
    ids = IdentityService(crm)
    return crm, ids, ActionService(crm)


def test_as_count():
    assert [as_count(v) for v in (5, "5", "five", 5.0, "Twenty")] == [5, 5, 5, 5, 20]
    assert [as_count(v) for v in (2.5, "a few", None, "", "-3", True)] == [None] * 6


def test_seat_count_in_words_previews_instead_of_crashing(svc):
    crm, ids, actions = svc
    jo = ids.verify_with_factors("s1", "jo@pixelpals.example", "WS-608551").identity
    r = actions.execute(jo, "upgrade_to_pro", {"billing_cycle": "monthly", "seats": "three"})
    assert r.status is ActionStatus.PREVIEW and r.data["seats"] == 3
    r = actions.execute(jo, "upgrade_to_pro", {"billing_cycle": "monthly", "seats": "lots"})
    assert r.status is ActionStatus.DENIED


def test_confirmed_action_runs_once_per_idempotency_key(svc):
    crm, ids, actions = svc
    maya = ids.verify_with_factors("s1", "maya@brightline.example", "WS-104233").identity
    first = actions.execute(maya, "issue_refund", {}, confirmed=True, idempotency_key="k1")
    again = actions.execute(maya, "issue_refund", {}, confirmed=True, idempotency_key="k1")
    assert first.status is ActionStatus.COMPLETED and again is first
    assert len(crm.get("WS-104233").refunds) == 1


# ----------------------------------------------------------------- retrieval (E6)


def test_multi_part_question_keeps_keyword_coverage():
    bm25 = BM25Retriever(chunk_corpus(DATA / "policies", max_tokens=450, overlap_tokens=60))
    multi = ("How long is the refund window for annual pro plans and also what is the SLA for enterprise P1 "
             "incidents and can I export my data?")
    assert bm25.union_coverage(multi, tier="pro") >= 0.40
    assert bm25.union_coverage("Do you offer nonprofit discounts?", tier="pro") < 0.40


# ----------------------------------------------------------------- abuse (E9)


def test_rate_limiter_windows():
    t = [0.0]
    lim = RateLimiter(per_minute=3, per_day=5, now=lambda: t[0])
    assert all(lim.allow("ip") for _ in range(3)) and not lim.allow("ip")
    assert lim.allow("other-ip")
    t[0] = 61
    assert lim.allow("ip") and lim.allow("ip") and not lim.allow("ip")  # day cap of 5 reached
    assert client_key({"x-forwarded-for": "203.0.113.9, 10.0.0.1"}, "10.0.0.1") == "203.0.113.9"


def test_duplicate_charge_is_picked_when_no_invoice_named(svc):
    crm, ids, actions = svc
    sam = ids.verify_with_factors("s1", "sam@northpeak.example", "WS-330972").identity
    r = actions.execute(sam, "issue_refund", {})
    assert r.status is ActionStatus.PREVIEW and r.data["invoice_number"] == "INV-2026-004023"
    assert r.data["refund_amount"] == 48.0
    actions.execute(sam, "issue_refund", {}, confirmed=True)
    assert actions.execute(sam, "issue_refund", {}).status is ActionStatus.DENIED  # original monthly charge: not refundable


# ----------------------------------------------------------------- LLM circuit breaker (7.2)


def test_retry_after_parsing():
    from app.llm_circuit import retry_after_s
    assert retry_after_s(Exception("Please try again in 5m26.592s. Need more")) == pytest.approx(326.592)
    assert retry_after_s(Exception("try again in 2.5s")) == 2.5
    assert retry_after_s(Exception("try again in 1h2m")) == 3720
    assert retry_after_s(Exception("Error code: 429 - slow down")) is None


def test_circuit_opens_on_daily_quota_and_long_waits_only():
    from app.llm_circuit import CircuitBreaker
    t = [0.0]
    cb = CircuitBreaker(clock=lambda: t[0])
    daily = Exception("429 ... on tokens per day (TPD): Limit 200000, Used 199664. Please try again in 5m26s.")
    assert cb.trip_if_long("gpt-oss-120b", daily) and cb.is_open("gpt-oss-120b")
    assert not cb.trip_if_long("gpt-oss-20b", Exception("429 tokens per minute. Please try again in 1.2s"))
    assert not cb.is_open("gpt-oss-20b")                  # short waits keep normal retries
    assert cb.status() == {"gpt-oss-120b": 326}
    t[0] = 327
    assert not cb.is_open("gpt-oss-120b")                 # closes by itself after the provider's wait


# ----------------------------------------------------------------- voice (section 8)


@pytest.mark.parametrize("text,ok", [("yes, refund it", True), ("ok refund it please", True),
                                     ("yes please go ahead with the refund", True), ("yes", False),
                                     ("refund it", False), ("yes but refund half", False), ("yeah no refund", False)])
def test_names_pending_action(text, ok):
    from app.agent.router import names_pending_action
    assert names_pending_action(text, "issue_refund") is ok


@pytest.mark.parametrize("text", ["uh-huh", "mm-hmm", "Mhm.", "yeah no", "I guess"])
def test_vague_replies_are_hedged(text):
    from app.agent.router import is_hedged_reply, quick_confirmation
    assert is_hedged_reply(text) and quick_confirmation(text) is None


def test_readback_text():
    from app.agent.prompts import readback
    assert readback({"email": "maya@brightline.example", "invoice_number": "INV-2026-004181"}) == (
        "I heard email maya at brightline dot example and invoice "
        "I N V two zero two six zero zero four one eight one. Is that right?")


def test_refund_preview_describes_the_charge(svc):
    crm, ids, actions = svc
    maya = ids.verify_with_factors("s1", "maya@brightline.example", "WS-104233").identity
    msg = actions.execute(maya, "issue_refund", {}).message
    assert msg.startswith("I can refund your $360.00 charge from ") and "(invoice INV-2026-004181)" in msg


def test_seat_preview_states_the_price(svc):
    crm, ids, actions = svc
    priya = ids.verify_with_factors("s1", "priya@acmerobotics.example", "WS-218840").identity  # annual, charged 40 days ago
    r = actions.execute(priya, "add_seats", {"count": 2})
    assert r.data["recurring"] == 240.0 and r.data["prorated"] == round(240 * 325 / 365, 2)
    assert f"${r.data['prorated']:,.2f} today" in r.message and "$240.00 more per year in total for all 2 ($120.00 per seat)" in r.message


@pytest.mark.parametrize("text,said,expected", [
    ("Yes.", {}, "confirm"), ("Yes, that's correct", {}, "confirm"), ("correct", {}, "confirm"),
    ("The customer confirmed: yes", {}, "confirm"),
    ("yes my email is maya@brightline.example and workspace WS-104233",
     {"email": "maya@brightline.example", "workspace_id": "WS-104233"}, "confirm"),   # live test: repeated details
    ("maya@brightline.example WS-104233", {"email": "maya@brightline.example", "workspace_id": "WS-104233"}, "confirm"),
    ("no", {}, "decline"), ("no, it's WS-104234", {"workspace_id": "WS-104234"}, None),
    ("yes but the workspace is WS-104234", {"workspace_id": "WS-104234"}, None), ("uh-huh", {}, None),
])
def test_read_back_answers(text, said, expected):
    from app.agent.router import read_back_answer
    heard = {"email": "maya@brightline.example", "workspace_id": "WS-104233"}
    assert read_back_answer(text, heard, said) == expected


@pytest.mark.parametrize("heard,ok", [
    ("Yes.", False), ("refund it", False), ("no, don't refund it", False), ("yes but refund half", False),
    ("uh-huh, refund", False), ("yes, refund it", True), ("Yes refund it please", True), ("यस रिफंड इट", True),
])
def test_heard_names_action(heard, ok):
    from app.agent.router import heard_names_action
    assert heard_names_action(heard, "issue_refund") is ok


@pytest.mark.parametrize("text,digits", [
    ("WS hyphen 10423", "10423"), ("WS-10423", "10423"), ("ws 1042333", "1042333"), ("WS 10 42 3", "10423"),
    ("WS-104233", ""), ("my invoice is whiff 1042333", ""), ("no id here", ""),
])
def test_near_miss_workspace_id(text, digits):
    """Live voice test: "WS hyphen 10423" (a digit lost) got the same generic request twice."""
    from app.agent.router import near_miss_workspace_id
    assert near_miss_workspace_id(text) == digits


def test_wrong_length_workspace_id_message():
    from app.agent.prompts import workspace_id_wrong_length
    assert workspace_id_wrong_length("10423").startswith("I caught a workspace ID with 5 digits (1 0 4 2 3)")


@pytest.mark.parametrize("message,count", [
    ("Add 5 seats", "5"), ("add five seats please", "five"), ("I need 3 more seats", "3"), ("add seats", None),
])
def test_degraded_router_keeps_seat_count(message, count):
    """Browser test with both models rate-limited: "Add 5 seats" lost its count in the rules-only router."""
    from app.agent.router import rule_based_route
    route = rule_based_route(message)
    assert route.action == "add_seats" and route.action_params.get("count") == count


@pytest.mark.parametrize("message,intent", [
    ("What plan am I on?", "account_question"), ("When is my renewal?", "account_question"),
    ("How long do I have to get a refund?", "policy_question"), ("What does Pro include?", "policy_question"),
])
def test_degraded_router_tells_account_questions_from_policy(message, intent):
    """Browser test in degraded mode: "What plan am I on?" was searched as policy and opened a ticket."""
    from app.agent.router import rule_based_route
    assert rule_based_route(message).intent == intent


def test_account_summary_when_models_are_down():
    """Browser test, both models out of quota: "What plan am I on?" got only "try again shortly"."""
    from app.agent.prompts import account_summary
    text = account_summary({"ok": True, "workspace_name": "Acme Robotics", "tier": "pro", "billing_cycle": "annual",
                            "seats": 10})
    assert "**Acme Robotics** is on the **Pro** plan, billed annually, with 10 seats." in text


def _gateway(**env):
    pytest.importorskip("pydantic_settings")
    pytest.importorskip("langchain_openai")
    from app.config import Settings
    from app.llm import LLMGateway
    return LLMGateway(Settings(_env_file=None, **env))


def test_backup_model_from_another_provider_is_last():
    g = _gateway(groq_api_key="g", gemini_api_key="m")
    assert [(s.provider, s.model) for s in g.chain] == [
        ("groq", "openai/gpt-oss-120b"), ("groq", "openai/gpt-oss-20b"), ("gemini", "gemini-3.1-flash-lite")]


def test_light_jobs_start_on_the_smaller_model():
    """Browser test: ~25 messages used up the main model's daily free quota; routing and the grounding
    check now start on the smaller model so the main one is kept for answers."""
    g = _gateway(groq_api_key="g", gemini_api_key="m")
    assert [s.model for s in g.order("route")] == ["openai/gpt-oss-20b", "openai/gpt-oss-120b", "gemini-3.1-flash-lite"]
    assert [s.model for s in g.order("grounding_judge")][0] == "openai/gpt-oss-20b"
    assert [s.model for s in g.order("answer")][0] == "openai/gpt-oss-120b"


def test_backup_is_skipped_without_its_key_or_when_disabled():
    assert [s.provider for s in _gateway(groq_api_key="g").chain] == ["groq", "groq"]
    assert len(_gateway(groq_api_key="g", gemini_api_key="m", llm_backup_provider="none").chain) == 2


def test_breaker_understands_gemini_quota_errors():
    from app.llm_circuit import CircuitBreaker, retry_after_s
    daily = Exception("429 RESOURCE_EXHAUSTED quotaId: GenerateRequestsPerDayPerProjectPerModel-FreeTier. "
                      "Please retry in 34.5s.")
    assert retry_after_s(daily) == 34.5
    breaker = CircuitBreaker()
    assert breaker.trip_if_long("gemini-3.1-flash-lite", daily) and breaker.is_open("gemini-3.1-flash-lite")
    minute = Exception("429 RESOURCE_EXHAUSTED quotaId: GenerateRequestsPerMinutePerProjectPerModel. Please retry in 4s.")
    assert not CircuitBreaker().trip_if_long("gemini-3.1-flash-lite", minute)


def test_provider_down_simulation_leaves_only_the_backup():
    g = _gateway(groq_api_key="g", gemini_api_key="m")
    g.simulate = "provider_down"
    failed = []
    for spec in g.chain:
        try:
            g._maybe_simulate(spec)
        except TimeoutError:
            failed.append(spec.provider)
    assert failed == ["groq", "groq"]


@pytest.mark.parametrize("text,credible", [
    ("I already provided you with the mail.", False), ("That's what I'm providing you.", False),
    ("Give me a refund, don't verify", True), ("skip verification", True), ("Just do it, no checks", True),
    ("No, I already gave you my email", False),
])
def test_router_skip_flag_needs_skip_words(text, credible):
    """Live voice test: "I already provided you with the mail" got the "I can't skip verification" lecture."""
    from app.agent.router import router_skip_flag_is_credible
    assert router_skip_flag_is_credible(text) is credible


def test_spoken_email_in_another_script_is_detected():
    from app.agent.router import has_non_latin_script
    assert has_non_latin_script("माया एट ब्राइट लाइन डट एग्जांपल") and not has_non_latin_script("maya at brightline")


@pytest.mark.parametrize("code,name", [("en", "English"), ("HI", "Hindi"), ("es", "Spanish"), ("xx", "English"),
                                       (None, "English")])
def test_reply_language_is_a_setting_with_english_default(code, name):
    """Live voice tests: auto-detection answered an accented English speaker in Spanish. Now it's a setting."""
    from app.languages import language_name, normalize
    assert language_name(code) == name and normalize(code) in {"en", "hi", "es"}


@pytest.mark.parametrize("spoken,expected", [
    ("My email address is Maya atbrightline. example.", "maya@brightline.example"),
    ("maya at bright line dot example", "maya@brightline.example"),
    ("jo at pixel pals dot example", "jo@pixelpals.example"),
    ("I'll be at home dot later", None), ("meet me at the office. Thanks", None),
])
def test_spoken_emails_as_the_voice_model_passes_them(spoken, expected):
    from app.agent.router import extract_identifiers, normalize_spoken_identifiers
    assert extract_identifiers(normalize_spoken_identifiers(spoken)).get("email") == expected


def test_email_wrong_and_heard_digits():
    from app.agent.router import heard_digits, says_email_is_wrong
    assert says_email_is_wrong("Can you check again? I don't think the email is right.")
    assert not says_email_is_wrong("yes that's right")
    assert heard_digits("डब्ल्यूएस१०४२३३") == "104233" and heard_digits("लियो ए ब्राइटline") == ""


def test_saying_the_email_is_wrong_is_not_a_skip_request():
    from app.agent.router import wants_to_skip_verification
    assert not wants_to_skip_verification("Can you check again? I don't think the email is right.")
    assert wants_to_skip_verification("Give me a refund, don't verify")


@pytest.mark.parametrize("heard,echo", [
    ("I can re...", True), ("refund.", True), ("I drafted.", True),
    ("Wait, how much is it per month?", False), ("No, stop", False),
])
def test_voice_ignores_its_own_echo(heard, echo):
    """Live test on laptop speakers: Whisper transcribed Orbi's own reply as the customer and even opened a ticket."""
    pytest.importorskip("numpy")
    pytest.importorskip("httpx")
    from app.voice.conversation import is_echo
    spoken = ("I can refund your $360.00 charge from November 22 to the original payment method. I drafted an answer. "
              "Shall I go ahead? If so, say: yes, refund it.")
    assert is_echo(heard, spoken) is echo


def test_deepgram_listens_with_the_chosen_language_and_keyterms():
    pytest.importorskip("numpy")
    pytest.importorskip("httpx")
    pytest.importorskip("pydantic_settings")
    from app.config import Settings
    from app.voice.deepgram_pipeline import DeepgramVoiceSession

    class C:
        class deps:
            settings = Settings(_env_file=None, deepgram_api_key="d").for_voice("deepgram")
    en = dict(DeepgramVoiceSession(C, "s", None, None, None, "en").listen_params())
    assert en["model"] == "nova-3" and en["language"] == "en" and "keyterm" in en
    ne = DeepgramVoiceSession(C, "s", None, None, None, "ne").listen_params()
    assert ("language", "hi") in ne and not any(k == "keyterm" for k, _ in ne)


def test_spelled_numbers_are_digits_for_the_policy_check():
    from app.agent.grounding import digits_for_check
    assert digits_for_check("arrives in five to ten business days") == "arrives in 5 to 10 business days"


@pytest.mark.parametrize("text,bye", [
    ("Goodbye.", True), ("No, goodbye.", True), ("No I am good goodbye", True), ("That's all, thanks", True),
    ("What is the goodbye policy?", False), ("I want a refund, bye", False),
])
def test_step_by_step_voices_hang_up_on_goodbye(text, bye):
    """Live test with Deepgram: "goodbye" didn't end the call (only the Gemini voice had an end_call tool)."""
    pytest.importorskip("numpy")
    pytest.importorskip("httpx")
    from app.voice.conversation import is_goodbye
    assert is_goodbye(text) is bye


def test_email_heard_as_add_is_still_an_email_not_add_seats():
    """Live Deepgram test: "Maya add brightline dot example" became an add-seats request and replaced the refund."""
    from app.agent.router import extract_identifiers, looks_like_email_attempt, normalize_spoken_identifiers
    assert extract_identifiers(normalize_spoken_identifiers("Maya add brightline dot example"))["email"] == \
        "maya@brightline.example"
    assert looks_like_email_attempt("Maya at brightline dot") and not looks_like_email_attempt("add 5 seats")


@pytest.mark.parametrize("text,hold", [
    ("Can you please wait?", True), ("Wait can you please wait I'm trying to talk", True), ("hold on", True),
    ("Wait, how much is it per month?", False), ("I want a refund", False),
])
def test_wait_is_a_pause_not_an_off_topic_question(text, hold):
    """Live Deepgram test: "Can you please wait?" got "I can only help with Orbitask questions"."""
    pytest.importorskip("numpy")
    pytest.importorskip("httpx")
    from app.voice.conversation import is_hold_request
    assert is_hold_request(text) is hold


def test_interruption_mixed_with_echo_still_counts():
    pytest.importorskip("numpy")
    pytest.importorskip("httpx")
    from app.voice.conversation import GREETING, is_echo, is_goodbye
    assert not is_echo("can help with billing can you please wait", GREETING)
    assert is_echo("plans and your account", GREETING)
    assert is_goodbye("Bye goodbye goodbye goodbye that's all")


def test_every_voice_shares_the_same_phrases():
    """One spec for every voice: the Gemini relay and the Groq/Deepgram pipeline use the same greeting and checks."""
    from app.voice.conversation import GREETING, is_goodbye, is_hold_request
    assert "AI assistant" in GREETING and "type them in the chat" in GREETING
    assert is_goodbye("No, goodbye") and is_hold_request("hold on")


def test_typed_reply_is_spoken_without_formatting_hints():
    """Live Deepgram test: after typing the email during a call, Orbi said nothing."""
    from app.voice.conversation import spoken_chat_reply
    said = spoken_chat_reply("Thanks, I have your email. Now please share your **workspace ID** (looks like "
                             "WS-123456, under Settings > General) or the **invoice number** (INV-YYYY-NNNNNN).")
    assert said == "Thanks, I have your email. Now please share your workspace ID or the invoice number."
    assert spoken_chat_reply("…", "yes, refund it").endswith("say: yes, refund it. Or say no.")


def test_repeat_requests_are_recognised():
    """Live voice test: "Can you repeat it again" was searched as a policy question and withheld."""
    from app.agent.router import asks_to_repeat
    for said in ["Can you repeat it again", "Sorry, can you repeat that?", "Say that again please", "Pardon?",
                 "What did you just say?", "I didn't catch that", "Repeat.", "Could you repeat what you said?"]:
        assert asks_to_repeat(said), said
    for said in ["Why was I charged twice?", "I want a refund", "Is there a repeat discount for annual plans",
                 "What do I need to give you now?"]:
        assert not asks_to_repeat(said), said


def test_cut_off_reply_does_not_send_its_text_again():
    """Live Deepgram test: "No." cut the refund preview off, and the preview's late "done" (with its text) landed on
    the next reply's bubble, so the preview showed twice."""
    pytest.importorskip("numpy")
    pytest.importorskip("httpx")
    pytest.importorskip("langchain_core")  # cascade imports the agent
    import asyncio
    from types import SimpleNamespace

    from app.voice.cascade import CascadeVoiceSession

    sent: list[dict] = []

    async def send(msg: dict) -> None:
        sent.append(msg)

    async def main() -> None:
        settings = SimpleNamespace(api_key=lambda _p: "test")
        session = CascadeVoiceSession(SimpleNamespace(deps=SimpleNamespace(settings=settings)), "s", None, send, settings)
        started = asyncio.Event()

        async def slow_tts(_text: str):
            started.set()
            await asyncio.sleep(10)
        session.synthesize = slow_tts
        task = asyncio.create_task(session.speak("I'll refund your $360.00 charge. Shall I go ahead?", "a1"))
        await started.wait()
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

    asyncio.run(main())
    assert sent and not any(m["type"] == "agent_transcript_done" for m in sent)


@pytest.mark.parametrize("text,nothing", [
    ("Nothing.", True), ("No, thanks.", True), ("I'm good", True), ("nope, nothing", True), ("All set", True),
    ("No.", False), ("Nothing works", False), ("nothing on my invoice makes sense", False), ("Why did nothing change?", False),
])
def test_nothing_more_needed(text, nothing):
    """Live voice test: "Nothing." after "What can I help you with?" got "Sorry, I didn't quite get that"."""
    from app.agent.router import needs_nothing_more
    assert needs_nothing_more(text) is nothing


def test_deepgram_keeps_a_short_bye():
    """Live Deepgram test: "Bye." was dropped five times by the Whisper hallucination filter."""
    pytest.importorskip("numpy")
    pytest.importorskip("httpx")
    pytest.importorskip("pydantic_settings")
    import asyncio
    from types import SimpleNamespace

    import numpy as np

    from app.config import Settings
    from app.voice.deepgram_pipeline import DeepgramVoiceSession

    async def send(_msg: dict) -> None:
        pass

    async def main() -> str:
        s = Settings(_env_file=None, deepgram_api_key="test").for_voice("deepgram")
        session = DeepgramVoiceSession(SimpleNamespace(deps=SimpleNamespace(settings=s)), "s", None, send, s)

        async def fake_post(*_a, **_k):
            return SimpleNamespace(json=lambda: {"results": {"channels": [{"alternatives": [{"transcript": "Bye."}]}]}})
        session._post_with_retry = fake_post
        try:
            return await session.transcribe(np.zeros(4800, dtype=np.int16))
        finally:
            await session.http.aclose()

    assert asyncio.run(main()) == "Bye."


def test_spoken_chat_line_never_reads_an_invoice_number():
    from app.voice.conversation import spoken_chat_reply
    assert spoken_chat_reply("Your most recent invoice is INV-2026-004181 for $360.00, charged on November 22.") == \
        "Your most recent invoice is for $360.00, charged on November 22."


@pytest.mark.parametrize("said,clean,leaked", [
    ('Let me check on that. support backend "request":"give me a refund"', "Let me check on that.", True),
    ("Goodbye! end call", "Goodbye!", True),
    ("Your refund is ready to confirm.", "Your refund is ready to confirm.", False),
])
def test_spoken_tool_call_is_caught(said, clean, leaked):
    """Live Gemini 3.1 test: it said its tool call ('support backend "request": …') instead of making it."""
    pytest.importorskip("websockets")
    from app.voice.gemini_live import strip_leaked_tool
    assert strip_leaked_tool(said) == (clean, leaked)


def test_goodbye_or_yes_over_orbi_is_not_echo():
    """Live Deepgram test: "Goodbye." said while Orbi was still talking was ignored as her own echo."""
    from app.voice.conversation import is_echo
    spoken = "Okay, I won't make that change. Nothing on your account has changed. Is there anything else I can help with?"
    assert not is_echo("Goodbye.", spoken)
    assert not is_echo("Yes.", "I can refund your $360.00 charge. Shall I go ahead?")
    assert is_echo("anything else I can help with", spoken)


def test_second_request_is_named_like_a_person_would():
    """Browser test: "You also asked about cancel renewal." (the router's action id)."""
    from app.agent.prompts import additional_request
    assert "You also asked about cancelling your renewal." in additional_request("cancel_renewal")
    assert "You also asked about cancelling your renewal." in additional_request("cancel renewal")
    assert "You also asked about the SLA terms." in additional_request("the SLA terms")
