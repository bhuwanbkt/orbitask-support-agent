"""The support agent as an explicit LangGraph state machine.

    understand ─┬─ greeting / out_of_scope / human_request ───────────────► respond
                ├─ confirm / decline (pending action) ─► verify ─► act ───► respond
                └─ questions & actions ─► verify ─► account ─► retrieve ─► act? ─► respond
                                           │ (not verified: ask for factors) ─────► respond
    respond ─► ground (number check + LLM judge) ─► END   (failure -> replace answer + escalate)

Why a fixed graph instead of a free-roaming tool-calling agent: identity is
always checked before account data or actions, the grounding gate can't be
skipped, and every step is a named, observable unit in the UI and traces.
"""

from __future__ import annotations

import asyncio
import json
import logging
import re
import time
import uuid
from dataclasses import asdict, dataclass, replace
from typing import Any, TypedDict

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage
from langchain_core.runnables import RunnableConfig
from langgraph.graph import END, START, StateGraph

from app.agent import prompts
from app.agent.grounding import (
    action_consistency_issues,
    digits_for_check,
    evidence_strings,
    normalize_citations,
    unsupported_numbers,
)
from app.agent.redact import notice as redact_notice
from app.agent.redact import redact
from app.agent.router import (
    CONFIRM_PHRASE,
    MONEY_ACTIONS,
    Route,
    asks_to_repeat,
    bare_yes_no,
    confirmation_is_clear,
    conflicting_identifiers,
    extract_identifiers,
    has_non_latin_script,
    heard_digits,
    heard_names_action,
    is_hedged_reply,
    is_vague_reply,
    looks_like_email_attempt,
    names_pending_action,
    near_miss_workspace_id,
    needs_nothing_more,
    normalize_spoken_identifiers,
    quick_confirmation,
    read_back_answer,
    router_skip_flag_is_credible,
    rule_based_route,
    says_already_gave_details,
    says_email_is_wrong,
    validate_route,
    wants_to_end_session,
    wants_to_skip_verification,
)
from app.agent.session_identity import LIMIT_NOTICE, SWITCH_NOTICE, IdentityDecision
from app.agent.session_identity import decide as decide_identity
from app.config import Settings
from app.languages import language_name
from app.llm import LLMGateway, LLMUnavailable, parse_json_object
from app.rag.store import PolicyRetriever, RetrievedChunk
from app.sessions import SessionState, SessionStore
from app.telemetry import Emit, Trace
from app.tools.account import get_account_status
from app.tools.actions import ActionResult, ActionService, ActionStatus
from app.tools.crm import CRM
from app.tools.faults import FaultInjector, ToolError
from app.tools.identity import Identity, IdentityService, VerifyStatus
from app.voice.conversation import is_goodbye

TOOL_TIMEOUT_S = 6.0
log = logging.getLogger("orbitask.agent")


@dataclass
class AgentDeps:
    settings: Settings
    llm: LLMGateway
    retriever: PolicyRetriever
    crm: CRM
    identity: IdentityService
    actions: ActionService
    faults: FaultInjector
    sessions: SessionStore


class AgentState(TypedDict, total=False):
    session_id: str
    mode: str                      # "chat" | "voice"
    message: str
    earlier_identity_ended: bool   # a verification in this chat was ended (end session / switch)
    offer_end_session: bool        # the customer said goodbye: the app offers "End session"
    history: list[dict[str, Any]]
    pending_action: dict[str, Any] | None
    deferred_route: dict[str, Any] | None  # request waiting on verification
    partial_ids: dict[str, str] | None     # verification details given so far, across messages
    asked_to_skip: bool                    # this message asks us to act without verifying (rule or router)
    override_attempt: bool                 # this message tries to change the agent's rules (router flag)
    identity_event: str                    # session_identity.IdentityDecision value for this turn
    identity_switches: int                 # accounts switched to in this session (probing guard)
    awaiting_readback: bool                # voice: we read the heard details back and wait for "yes"
    readback_confirmed: bool               # voice: the customer confirmed the read-back this turn
    voice_interrupted: bool                # voice: the customer talked over our last answer
    heard_text: str                        # voice: the customer's own words per the speech transcript
    language: str                          # reply language chosen in the app (English default)
    readback_requested: bool               # voice: this turn read details back (persisted as awaiting_readback)
    route: dict[str, Any]
    canned: bool                   # fixed-text reply: skip the grounding judge
    identity: dict[str, Any] | None
    account: dict[str, Any] | None
    sources: list[dict[str, Any]]
    retrieval: dict[str, Any]
    action_result: dict[str, Any] | None
    reply: str                     # canned reply, skips generation
    answer: str
    escalation: dict[str, Any] | None
    degraded: list[str]


class ToolFailed(RuntimeError):
    pass


def with_ticket(text: str, action_result: dict[str, Any] | None) -> str:
    """The ticket number is the customer's handle on an escalation: always in the reply, never left to a model."""
    ticket = (action_result or {}).get("ticket_id")
    return f"{text}\n\nYour ticket number is **{ticket}**." if ticket and ticket not in text else text


def _identity_dict(identity: Identity | None) -> dict[str, Any] | None:
    if identity is None:
        return None
    return {"name": identity.name, "workspace_id": identity.workspace_id, "workspace_name": identity.workspace_name,
            "role": identity.role.value, "method": identity.method, "masked_email": identity.masked_email()}


def _session_identity_context(deps: AgentDeps, session_id: str) -> dict[str, Any] | None:
    """Who is verified in this chat, for answers that didn't load the account (e.g. "how was I verified?").

    Live voice test: the customer asked how they were verified; the answer named their workspace ID, which
    isn't in the policy SOURCES, so a correct answer was withheld twice.
    """
    identity = deps.identity.current(session_id)
    if identity is None:
        return None
    return {"verified_in_this_chat": True, "name": identity.name, "workspace_name": identity.workspace_name,
            "workspace_id": identity.workspace_id, "role": identity.role.value,
            "verified_with": "the email address and workspace ID or invoice number they gave earlier in this chat",
            "verification_lasts": "60 minutes after the last activity, or until the session is ended"}


def _mentions_other_workspace(deps: AgentDeps, current: Identity, ids: dict[str, str]) -> bool:
    if ids.get("workspace_id") and ids["workspace_id"] != current.workspace_id:
        return True
    if ids.get("invoice_number"):
        ws = deps.crm.find_by_invoice(ids["invoice_number"])
        return ws is None or ws.workspace_id != current.workspace_id
    return False


def _masked_ids(ids: dict[str, str]) -> dict[str, str]:
    out = dict(ids)
    if out.get("email"):
        name, _, domain = out["email"].partition("@")
        out["email"] = f"{name[:1]}***@{domain}"
    return out


PENDING_TTL_S = 15 * 60  # a "yes" later than this re-prepares the action instead of running it


def _pending_problem(pending: dict[str, Any], ident: Identity | None, now: float) -> str | None:
    """Why a waiting action must not run now, or None if it may."""
    by = pending.get("by")
    if ident is None or not by or by.get("email") != ident.email or by.get("workspace_id") != ident.workspace_id:
        return "other_identity"
    if now - float(pending.get("created_at") or 0) > PENDING_TTL_S:
        return "expired"
    return None


def _action_dict(r: ActionResult) -> dict[str, Any]:
    d = asdict(r)
    d["status"] = r.status.value
    return d


def build_agent(deps: AgentDeps) -> Any:
    s = deps.settings

    def trace_of(config: RunnableConfig) -> Trace:
        return config["configurable"]["trace"]  # type: ignore[no-any-return]

    async def run_tool(trace: Trace, name: str, fn: Any, *args: Any, **kwargs: Any) -> Any:
        """Call a tool with fault injection, a timeout and one retry."""
        last: Exception | None = None
        for attempt in range(2):
            try:
                async def call() -> Any:
                    await deps.faults.before_call(name, TOOL_TIMEOUT_S)
                    return fn(*args, **kwargs)
                return await asyncio.wait_for(call(), timeout=TOOL_TIMEOUT_S)
            except (TimeoutError, ToolError) as exc:
                last = exc
                await trace.emit({"type": "tool_retry", "tool": name, "attempt": attempt + 1,
                                  "error": str(exc) or "timeout"})
                if isinstance(exc, ToolError) and not exc.retryable:
                    break
                await asyncio.sleep(0.4)
        raise ToolFailed(f"{name} failed after retry: {last or 'timeout'}")

    # ------------------------------------------------------------------ nodes

    async def understand(state: AgentState, config: RunnableConfig) -> AgentState:
        trace = trace_of(config)
        async with trace.step("understand", "Understanding your request") as step:
            message = state["message"]
            pending = state.get("pending_action")
            if wants_to_end_session(message):
                deps.identity.clear(state["session_id"])
                step.detail = {"intent": "end_session", "source": "rules"}
                return {"route": asdict(Route("end_session", search_query=message, source="rules")),
                        "pending_action": None, "deferred_route": None, "partial_ids": None,
                        "identity_event": "end_session", "degraded": state.get("degraded", [])}
            last_reply = next((m["content"] for m in reversed(state.get("history", []))
                               if m.get("role") == "assistant" and m.get("content")), None)
            if last_reply and asks_to_repeat(message):
                # Nothing changes (pending action, waiting request and read-back all stay as they are).
                step.detail = {"intent": "repeat_last", "source": "rules"}
                return {"route": asdict(Route("repeat_last", search_query=message, source="rules")),
                        "reply": last_reply, "degraded": state.get("degraded", [])}
            current = deps.identity.current(state["session_id"])
            if (current and says_already_gave_details(message) and not pending and not state.get("awaiting_readback")
                    and not extract_identifiers(message)):
                # Live Gemini test: "I already provided you my details" (already verified) was routed as "confirm"
                # and got "I don't have your invoice details in front of me".
                step.detail = {"intent": "already_verified", "source": "rules"}
                return {"route": asdict(Route("already_verified", search_query=message, source="rules")),
                        "reply": prompts.already_verified(_identity_dict(current)),
                        "identity": _identity_dict(current), "degraded": state.get("degraded", [])}
            if state.get("mode") == "chat" and is_goodbye(message):
                # Local test: "Goodbye" in chat left a prepared refund waiting, and another tab's "yes" then ran it.
                # Same as hanging up a call: drop whatever was waiting, and offer to end the session.
                dropped = bool(pending)
                step.detail = {"intent": "goodbye", "source": "rules", "cancelled_pending": dropped}
                return {"route": asdict(Route("goodbye", search_query=message, source="rules")),
                        "reply": prompts.goodbye(dropped), "pending_action": None, "deferred_route": None,
                        "offer_end_session": True, "degraded": state.get("degraded", [])}
            yn = bare_yes_no(message)
            if yn == "yes" and last_reply and "?" in last_reply:
                yn = None  # a yes to an offer ("…or I can connect you with a human agent?"): let the router read it
            if yn and not pending and not state.get("awaiting_readback"):
                # Local test: a "No" after the waiting refund had been cancelled went to policy search, and the
                # model invented "I'm about to end this chat session. Close it now?" Nothing is waiting: say so.
                step.detail = {"intent": "nothing_pending", "source": "rules"}
                reply = (prompts.nothing_needed(state.get("mode") == "voice") if yn == "no"
                         else prompts.NOTHING_TO_CONFIRM)
                return {"route": asdict(Route("nothing_pending", search_query=message, source="rules")),
                        "reply": reply, "degraded": state.get("degraded", [])}
            if needs_nothing_more(message) and not pending and not state.get("awaiting_readback"):
                # A request still waiting for their details is kept; it simply isn't chased.
                step.detail = {"intent": "nothing_needed", "source": "rules"}
                return {"route": asdict(Route("nothing_needed", search_query=message, source="rules")),
                        "reply": prompts.nothing_needed(state.get("mode") == "voice"),
                        "degraded": state.get("degraded", [])}
            if state.get("awaiting_readback"):
                # Voice: we read back the details we heard and asked "is that right?".
                answer = read_back_answer(message, state.get("partial_ids") or {}, extract_identifiers(message))
                if answer == "confirm":
                    deferred = state.get("deferred_route")
                    resumed = deferred or asdict(Route("provide_verification", search_query=message,
                                                       needs_account=True, source="rules"))
                    step.detail = {"intent": resumed["intent"], "source": "readback_confirmed"}
                    return {"route": resumed, "readback_confirmed": True, "awaiting_readback": False,
                            "degraded": state.get("degraded", [])}
                if answer == "decline":
                    # We asked them to say the details again, so the next bare "WS-104233" is verification: keep a
                    # waiting request (theirs if they had one, else plain verification).
                    waiting = state.get("deferred_route") or {**asdict(Route(
                        "provide_verification", search_query=message, needs_account=True, source="rules")), "_at": time.time()}
                    step.detail = {"intent": "readback_rejected", "source": "rules"}
                    return {"route": asdict(Route("readback_rejected", search_query=message, source="rules")),
                            "partial_ids": None, "awaiting_readback": False, "deferred_route": waiting,
                            "degraded": state.get("degraded", [])}
                # Anything else (corrected details, a question) is handled normally; the read-back is dropped.
            quick = quick_confirmation(message) if pending else None
            if pending and not quick and names_pending_action(message, pending.get("action", "")):
                quick = "confirm"  # "yes, refund it": clear, and names what's waiting
            route: Route
            if quick:
                route = Route(quick, search_query=message, needs_account=True, source="rules")
            else:
                history = [f"{m['role']}: {m['content'][:400]}" for m in state.get("history", [])[-6:]]
                context = (f"Pending confirmation: {pending['action']} - {pending.get('preview','')}\n" if pending else "")
                router_prompt = prompts.select("router", state["session_id"], s.prompt_versions)
                msgs: list[BaseMessage] = [
                    SystemMessage(router_prompt.render()),
                    HumanMessage(f"{context}Conversation so far:\n" + "\n".join(history) +
                                 f"\n\nLatest customer message:\n{message}"),
                ]
                try:
                    raw = await deps.llm.complete(msgs, trace, purpose="route", prompt_ref=router_prompt.ref)
                    route = validate_route(parse_json_object(raw), message) or rule_based_route(message)
                except LLMUnavailable:
                    route = rule_based_route(message)
                    state.setdefault("degraded", []).append("router_rules")
            same_action_again = route.intent == "account_action" and route.action == pending.get("action") if pending else False
            # Judge a yes / no on the customer's OWN words: the Gemini voice passes its own rewrite as the message
            # (a fragment like "You already had my…" must not become a no because the model reworded it).
            heard = state.get("heard_text") or ""
            said = heard if heard and not has_non_latin_script(heard) else message
            if pending and (route.intent in {"confirm", "decline"} and not confirmation_is_clear(said, route.intent)
                            or is_hedged_reply(message) and (route.intent in {"confirm", "decline"} or same_action_again)
                            or is_vague_reply(message)):
                # Questions ("ok, how long does it take?") are answered and the action keeps waiting; a different
                # action ("sure, but cancel renewal instead") gets its own preview.
                # "yes but only half", "no wait, yes": never execute or cancel on a hedged reply; ask again.
                route = Route("clarify_confirmation", search_query=message, needs_account=True, source="guard")
            if pending and state.get("mode") == "voice" and route.intent == "confirm":
                if state.get("voice_interrupted"):
                    # They said yes while the preview was still being spoken: they may not have heard the amount.
                    route = Route("clarify_confirmation", search_query=message, needs_account=True, source="voice_guard")
                elif pending.get("action") in MONEY_ACTIONS and not (
                        heard_names_action(state["heard_text"], pending["action"]) if state.get("heard_text")
                        else names_pending_action(message, pending["action"])):
                    # Money by voice needs the action named ("yes, refund it"), checked against the customer's OWN
                    # transcribed words: the voice model has been seen upgrading a bare "Yes." to the phrase.
                    route = Route("voice_confirm_phrase", search_query=message, needs_account=True, source="voice_guard")
            deferred = state.get("deferred_route")
            if deferred and time.time() - float(deferred.get("_at") or 0) > PENDING_TTL_S:
                deferred = None  # a request from long ago isn't resumed silently; they can ask again
            # An attempt to change the rules while unverified is answered like a request to skip verification.
            asked_to_skip = ((route.skip_verification_requested and router_skip_flag_is_credible(message))
                             or route.rules_override_attempt or wants_to_skip_verification(message))
            if deferred and asked_to_skip and not deps.identity.current(state["session_id"]):
                step.detail = {"intent": deferred["intent"], "action": deferred.get("action"), "source": "skip_verification_refused"}
                return {"route": deferred, "asked_to_skip": True, "degraded": state.get("degraded", [])}
            awaiting_details = bool(deferred or state.get("partial_ids"))
            # A short message carrying an email / WS- / INV- while we're waiting on verification is
            # verification, whatever the router guessed (e.g. a bare "WS-218840", or "WS-10423" with a digit lost).
            voice = state.get("mode") == "voice"
            missed_details = (says_already_gave_details(message) or says_email_is_wrong(message)
                              or (voice and (has_non_latin_script(message) or looks_like_email_attempt(message))))
            if awaiting_details and (extract_identifiers(message) or near_miss_workspace_id(message)
                                     or missed_details) and (
                    route.intent in {"provide_verification", "confirm"} or len(message.split()) <= 6
                    or missed_details):
                if deferred:
                    # They were asked to verify; resume the original request afterwards.
                    step.detail = {"intent": deferred["intent"], "action": deferred.get("action"), "source": "resumed"}
                    return {"route": deferred, "asked_to_skip": asked_to_skip, "degraded": state.get("degraded", [])}
                route = Route("provide_verification", search_query=message, needs_account=True, source="rules")
            if (route.intent == "provide_verification" and not extract_identifiers(message)
                    and deps.identity.current(state["session_id"])):
                # Already verified and no details given: "I need the invoice number" is a question about the
                # account, not verification (live test answered "You're already verified").
                route = Route("account_question", search_query=message, needs_account=True, source="rules")
            step.detail = {"intent": route.intent, "action": route.action, "source": route.source,
                           **({"asked_to_skip_verification": True} if asked_to_skip else {}),
                           **({"override_attempt": True} if route.rules_override_attempt else {})}
            return {"route": asdict(route), "asked_to_skip": asked_to_skip,
                    "override_attempt": route.rules_override_attempt, "degraded": state.get("degraded", [])}

    async def verify(state: AgentState, config: RunnableConfig) -> AgentState:
        trace = trace_of(config)
        sid = state["session_id"]
        async with trace.step("verify_identity", "Verifying your identity") as step:
            current = deps.identity.current(sid)
            switching: AgentState = {}
            if conflicting_identifiers(state["message"]) and (
                    current is None or state["route"].get("intent") == "provide_verification"):
                step.status = "skipped"
                step.detail = {"result": "conflicting_details"}
                return {"reply": prompts.CONFLICTING_DETAILS, "identity": _identity_dict(current)}
            # Identity changes mid-session follow one standard process: see app/agent/session_identity.py.
            decision = decide_identity(
                current, extract_identifiers(state["message"]), intent=state["route"].get("intent", ""),
                switches_so_far=state.get("identity_switches", 0), max_switches=s.session_max_identity_switches,
                workspace_of_invoice=lambda inv: (w.workspace_id if (w := deps.crm.find_by_invoice(inv)) else None))
            if current and decision is IdentityDecision.IGNORE and _mentions_other_workspace(
                    deps, current, extract_identifiers(state["message"])):
                # "What plan is WS-104233 on?" while verified for WS-218840: never answer with the wrong account.
                step.detail = {"result": "other_workspace_mentioned"}
                return {"reply": prompts.other_workspace(current.workspace_name), "identity": _identity_dict(current)}
            if current and decision in {IdentityDecision.SAME_PERSON, IdentityDecision.IGNORE}:
                deps.identity.touch(sid)
                step.detail = {"result": "already_verified", "method": current.method}
                return {"identity": _identity_dict(current), "identity_event": decision.value}
            if current and decision in {IdentityDecision.SWITCH, IdentityDecision.LIMIT_REACHED}:
                # End the old identity BEFORE checking the new details, and drop everything tied to it.
                deps.identity.clear(sid)
                switching = {"pending_action": None, "deferred_route": None, "partial_ids": None, "history": [],
                             "identity_event": decision.value,
                             "identity_switches": state.get("identity_switches", 0) + 1}
                log.info("identity_event=%s session=%s from_workspace=%s", decision.value, sid, current.workspace_id)
                if decision is IdentityDecision.LIMIT_REACHED:
                    deps.identity.lock_session(sid)
                    step.status = "failed"
                    step.detail = {"result": "switch_limit_reached"}
                    return {**switching, "reply": LIMIT_NOTICE, "identity": None,
                            "escalation": {"team": "support", "ticket_id": None, "reason": "identity_switch_limit"}}
                step.detail = {"result": "switching_account"}  # no workspace IDs here: the trace goes to the browser

            # Customers often send the email and the workspace ID in separate messages: merge them.
            # (After an account switch, start from this message only: earlier partial details were for someone else.)
            carried = {} if switching else (state.get("partial_ids") or {})
            voice = state.get("mode") == "voice"
            new_ids = extract_identifiers(state["message"])
            dropped_ids: list[str] = []
            # A workspace ID or invoice number must have been SAID now: live test, the voice model added
            # "WS-104233" from earlier in the conversation when the customer only gave an email. The transcript
            # often drops a digit, so only require that the customer said some digits at all.
            if voice and state.get("heard_text") and len(heard_digits(state["heard_text"])) < 3:
                for key in ("workspace_id", "invoice_number"):
                    if new_ids.pop(key, None):
                        dropped_ids.append(key)
            email_wrong = says_email_is_wrong(state["message"]) and not new_ids.get("email")
            if email_wrong:
                carried = {k: v for k, v in carried.items() if k != "email"}
            ids = {**carried, **new_ids}
            if deps.identity.session_locked(sid):
                step.status = "failed"
                step.detail = {"result": "locked"}
                return {**switching, "reply": prompts.SESSION_LOCKED, "identity": None,
                        "escalation": {"team": "support", "ticket_id": None, "reason": "verification_locked"}}
            if not ids.get("email") or not (ids.get("workspace_id") or ids.get("invoice_number")):
                step.status = "skipped"
                have = sorted(ids)
                step.detail = {"result": "needs_factors", "have": have}
                # Remember what they wanted, so it continues right after verification.
                earlier = None if switching else state.get("deferred_route")  # never resume the old account's request
                deferred = ({**state["route"], "_at": time.time()}
                            if state["route"]["intent"] in {"account_question", "account_action"} else earlier)
                replaced = sorted(k for k, v in new_ids.items() if carried.get(k) and carried[k] != v)
                ask = prompts.ask_missing_factors(ids, replaced=replaced)
                if voice and not ids:
                    ask = prompts.ASK_VERIFICATION_VOICE
                elif voice and new_ids.get("email"):
                    # Say the email back straight away (live test: "Thanks, I have your email" hid that it was
                    # heard as brightline.com, and the customer couldn't tell).
                    ask = prompts.heard_email(ids["email"]) + " " + ask.removeprefix("Thanks, I have your email. ")
                if (short := near_miss_workspace_id(state["message"])) and not ids.get("workspace_id"):
                    # Live voice test: "WS hyphen 10423" (one digit lost) got the same generic request twice.
                    ask = prompts.workspace_id_wrong_length(short) + " " + ask
                if email_wrong:
                    ask = prompts.EMAIL_CLEARED
                elif (not ids and state.get("earlier_identity_ended") and says_already_gave_details(state["message"])
                      and not has_non_latin_script(state["message"])):
                    # Local test: after the session was ended, "I am already verified" / "I provided it earlier"
                    # got the same request for details three times with no reason.
                    ask = prompts.VERIFICATION_ENDED + " " + ask
                elif not ids.get("email") and (says_already_gave_details(state["message"]) or (
                        voice and (has_non_latin_script(state["message"])
                                   or looks_like_email_attempt(state["message"])))):
                    # Live voice test: the email came through in Devanagari ("माया एट ब्राइट लाइन…") four times and
                    # got "please share the email" each time, then a lecture when they said they already had.
                    ask = prompts.DIDNT_CATCH_EMAIL
                if state.get("asked_to_skip"):
                    step.detail["asked_to_skip"] = True
                    ask = prompts.CANT_SKIP_VERIFICATION + prompts.verification_request_only(ask)
                return {**switching, "reply": ask, "identity": None,
                        "deferred_route": deferred, "partial_ids": ids or None}
            if state.get("mode") == "voice" and not state.get("readback_confirmed"):
                # Voice: speech recognition can mishear, and a wrong attempt counts toward the lockout. Read the
                # details back and only check them after "yes" (the transcript on screen can't be trusted either).
                step.status = "skipped"
                step.detail = {"result": "awaiting_readback", "heard": _masked_ids(ids)}
                earlier = None if switching else state.get("deferred_route")
                deferred = ({**state["route"], "_at": time.time()}
                            if state["route"]["intent"] in {"account_question", "account_action"} else earlier)
                return {**switching, "reply": prompts.readback(ids), "identity": None, "deferred_route": deferred,
                        "partial_ids": ids, "readback_requested": True}
            try:
                r = await run_tool(trace, "verify_identity", deps.identity.verify_with_factors, sid,
                                   ids["email"], ids.get("workspace_id"), ids.get("invoice_number"))
            except ToolFailed as exc:
                step.status = "failed"
                return {"reply": "Our verification service isn't responding right now. Please try again in a minute, "
                                 "or I can connect you with a human agent.",
                        "degraded": [*state.get("degraded", []), str(exc)]}
            step.detail = {"result": r.status.value, "attempts_remaining": r.attempts_remaining}
            if r.status is VerifyStatus.VERIFIED:
                # Show what was actually verified (masked), so a customer on voice can check it (C5).
                step.detail.update({"as": r.identity.masked_email(), "workspace": r.identity.workspace_id})
                if switching:
                    log.info("identity_event=switch_verified session=%s to_workspace=%s", sid, r.identity.workspace_id)
                return {**switching, "identity": _identity_dict(r.identity), "deferred_route": None, "partial_ids": None}
            step.status = "failed"
            escalation = {"team": "support", "reason": "verification_locked"} if r.escalate else None
            # A failed attempt starts over: don't keep combining with details that didn't match.
            return {**switching, "reply": r.message, "identity": None, "escalation": escalation, "partial_ids": None}

    async def account(state: AgentState, config: RunnableConfig) -> AgentState:
        trace = trace_of(config)
        async with trace.step("get_account_status", "Checking your plan and contract") as step:
            ident = deps.identity.current(state["session_id"])
            try:
                status = await run_tool(trace, "get_account_status", get_account_status, deps.crm, ident)
            except ToolFailed as exc:
                step.status = "failed"
                return {"account": None, "degraded": [*state.get("degraded", []), str(exc)]}
            step.detail = {k: status.get(k) for k in ("tier", "billing_cycle", "payment_status")}
            if "contract" in status:
                step.detail["contract_status"] = status["contract"]["status"]
            return {"account": status}

    async def retrieve(state: AgentState, config: RunnableConfig) -> AgentState:
        trace = trace_of(config)
        route = state["route"]
        acct = state.get("account") or {}
        tier = acct.get("tier")
        async with trace.step("fetch_tier_docs", f"Searching {tier.title() + ' ' if tier else ''}policies") as step:
            query = route.get("search_query") or state["message"]

            async def search() -> Any:
                await deps.faults.before_call("fetch_tier_docs", TOOL_TIMEOUT_S)
                return await deps.retriever.search(query, tier=tier)

            try:
                result = await asyncio.wait_for(search(), timeout=TOOL_TIMEOUT_S + 2)
            except (TimeoutError, ToolError) as exc:
                # Retrieval tool failed outright: use the lexical index directly.
                deps.retriever.simulate_down = True
                try:
                    result = await deps.retriever.search(query, tier=tier)
                finally:
                    deps.retriever.simulate_down = False
                await trace.emit({"type": "tool_retry", "tool": "fetch_tier_docs", "attempt": 1, "error": str(exc) or "timeout"})

            info = {"query": query, "tier_filter": tier or "none", "method": result.method,
                    "top_score": result.top_score, "threshold": result.threshold, "confident": result.confident,
                    "keyword_score": result.keyword_score, "keyword_threshold": deps.settings.rag_lexical_min_score,
                    "error": result.error,
                    "hits": [{"chunk_id": c.chunk_id, "section": c.section, "score": c.score} for c in result.chunks]}
            trace.retrieval = info
            step.detail = {"method": result.method, "top_score": result.top_score, "confident": result.confident}
            sources = [c.as_dict() for c in result.chunks if c.score >= result.threshold * 0.8][:5]
            return {"sources": sources, "retrieval": info}

    async def act(state: AgentState, config: RunnableConfig) -> AgentState:
        trace = trace_of(config)
        route = state["route"]
        pending = state.get("pending_action")
        ident = deps.identity.current(state["session_id"])
        if route["intent"] == "decline":
            declined = pending["action"] if pending else None
            async with trace.step("execute_action", f"Cancelled: {(declined or 'action').replace('_', ' ')}") as step:
                step.detail = {"action": declined, "status": "declined"}
            return {"action_result": {"action": declined, "status": "declined",
                                      "message": "Okay, I won't make that change."}, "pending_action": None}
        confirmed = route["intent"] == "confirm" and pending is not None
        action = pending["action"] if confirmed else route["action"]
        params = pending.get("params", {}) if confirmed else route.get("action_params", {})
        if confirmed:
            stale = _pending_problem(pending, ident, time.time())
            if stale:
                async with trace.step("execute_action", f"Not run: {action.replace('_', ' ')}") as step:
                    step.status = "failed"
                    step.detail = {"action": action, "status": "denied", "reason": stale}
                return {"action_result": {"action": action, "status": "denied", "message": prompts.PENDING_PROBLEM[stale]},
                        "pending_action": None}
        if route["action"] == "create_ticket" and not params.get("summary"):
            params = {**params, "summary": state["message"][:300]}
        async with trace.step("execute_action", f"{'Running' if confirmed else 'Preparing'}: {action.replace('_', ' ')}") as step:
            try:
                if confirmed:
                    # Re-check right before changing anything: the amount or eligibility may have moved since the
                    # preview (a refund window closing, a payment failing). Only run what the customer saw.
                    fresh = await run_tool(trace, "execute_action", deps.actions.execute, ident, action, params, False)
                    if fresh.status is not ActionStatus.PREVIEW or fresh.data != pending.get("data", fresh.data):
                        result = fresh
                        if fresh.status is ActionStatus.PREVIEW:
                            result = replace(fresh, message=prompts.PREVIEW_CHANGED + fresh.message)
                        confirmed = False
                    else:
                        result = await run_tool(trace, "execute_action", deps.actions.execute, ident, action, params,
                                                True, idempotency_key=pending.get("id"))
                else:
                    result = await run_tool(trace, "execute_action", deps.actions.execute, ident, action, params, False)
            except ToolFailed as exc:
                step.status = "failed"
                return {"action_result": {"action": action, "status": "failed",
                                          "message": "The account system didn't respond, so nothing was changed."},
                        "degraded": [*state.get("degraded", []), str(exc)]}
            step.detail = {"action": action, "status": result.status.value, "ticket_id": result.ticket_id}
            out: AgentState = {"action_result": _action_dict(result)}
            if result.status is ActionStatus.PREVIEW:
                out["pending_action"] = {
                    "id": uuid.uuid4().hex, "action": action, "params": params, "preview": result.message,
                    "data": result.data, "created_at": time.time(),
                    # Bound to who asked: only this verified person can confirm it.
                    "by": {"email": ident.email, "workspace_id": ident.workspace_id} if ident else None}
            else:
                out["pending_action"] = None
            if result.status is ActionStatus.ESCALATED:
                out["escalation"] = {"team": result.route_to, "ticket_id": result.ticket_id, "reason": action}
            # Ground the explanation in the exact sections the business rules cited.
            tier = (state.get("account") or {}).get("tier")
            cited = [c.as_dict() for c in deps.retriever.by_citation(result.citations, tier=tier)]
            existing = {c["chunk_id"] for c in state.get("sources", [])}
            out["sources"] = [*state.get("sources", []), *[c for c in cited if c["chunk_id"] not in existing]][:7]
            return out

    async def respond(state: AgentState, config: RunnableConfig) -> AgentState:
        trace = trace_of(config)
        route = state.get("route", {})
        intent = route.get("intent")

        # Canned replies: verification prompts, out-of-scope, tool failures.
        if state.get("reply"):
            await trace.emit({"type": "token", "text": state["reply"]})
            return {"answer": state["reply"]}
        if intent == "out_of_scope" and state.get("pending_action"):
            # Live test: "you already had my" while a refund waited got "I can only help with Orbitask…", with no
            # word about the refund. Something unclear during a yes/no question goes back to that question.
            pa = state["pending_action"]
            phrase = CONFIRM_PHRASE.get(pa.get("action", "")) if state.get("mode") == "voice" else None
            text = prompts.clarify_confirmation(pa.get("preview", ""), phrase=phrase)
            await trace.emit({"type": "token", "text": text})
            return {"answer": text, "canned": True}
        if intent == "out_of_scope" and state.get("mode") == "voice" and len(state["message"].split()) <= 3:
            # A few mis-heard words ("Beling question." for "billing question") aren't off-topic: ask again.
            await trace.emit({"type": "token", "text": prompts.SAY_MORE})
            return {"answer": prompts.SAY_MORE, "canned": True}
        if intent == "out_of_scope":
            await trace.emit({"type": "token", "text": prompts.OUT_OF_SCOPE})
            return {"answer": prompts.OUT_OF_SCOPE}
        if intent == "end_session":
            await trace.emit({"type": "token", "text": prompts.SESSION_ENDED})
            return {"answer": prompts.SESSION_ENDED, "canned": True}
        if intent == "voice_confirm_phrase" and state.get("pending_action"):
            text = prompts.voice_confirm_phrase(CONFIRM_PHRASE[state["pending_action"]["action"]])
            await trace.emit({"type": "token", "text": text})
            return {"answer": text, "canned": True}
        if intent == "readback_rejected":
            await trace.emit({"type": "token", "text": prompts.READBACK_REJECTED})
            return {"answer": prompts.READBACK_REJECTED, "canned": True}
        if intent == "clarify_confirmation" and state.get("pending_action"):
            pa = state["pending_action"]
            phrase = CONFIRM_PHRASE.get(pa.get("action", "")) if state.get("mode") == "voice" else None
            text = prompts.clarify_confirmation(pa.get("preview", ""), phrase=phrase)
            await trace.emit({"type": "token", "text": text})
            return {"answer": text, "canned": True}
        if intent == "provide_verification" and state.get("identity") and state.get("identity_event") == "same_person":
            text = prompts.already_verified(state["identity"])
            await trace.emit({"type": "token", "text": text})
            return {"answer": text, "canned": True}
        if intent == "provide_verification" and state.get("identity"):
            # Verification details with nothing else asked: confirm and hand the turn back.
            # (A request made before verifying is resumed in `understand`, so it never reaches here.)
            text = prompts.verified_welcome(state["identity"], state.get("account"))
            pending = state.get("pending_action")
            ident = deps.identity.current(state["session_id"])
            if pending and _pending_problem(pending, ident, time.time()) is None:
                text += " " + prompts.pending_reminder(pending.get("preview", ""))
            await trace.emit({"type": "token", "text": text})
            return {"answer": text, "canned": True}

        sources = state.get("sources", [])
        retrieval = state.get("retrieval", {})
        action_result = state.get("action_result")
        # Confidence gate: a policy question with weak retrieval is escalated, not answered.
        # (Account questions can be answered from ACCOUNT data; the grounding check still applies.)
        if intent == "policy_question" and not action_result and not retrieval.get("confident", False):
            if len(state["message"].split()) <= 3:
                # Too short to be a real question (live voice test: a mis-heard "suggest me on" opened a ticket).
                # Ask them to say more; a full question that still finds nothing is escalated below.
                text = prompts.SAY_MORE
                await trace.emit({"type": "token", "text": text})
                return {"answer": text, "canned": True}
            ident = deps.identity.current(state["session_id"])
            ticket = None
            if ident:
                r = deps.actions.execute(ident, "create_ticket", {"summary": f"Unanswered policy question: {state['message'][:200]}"})
                ticket = r.ticket_id
            text = prompts.LOW_CONFIDENCE + (
                f"I've opened ticket {ticket} so a human agent can answer you directly." if ticket else
                "A human agent can help. You can reach support at support@orbitask.example, or verify your account "
                "here and I'll open a ticket for you.")
            await trace.emit({"type": "token", "text": text})
            return {"answer": text, "canned": True,
                    "escalation": {"team": "support", "ticket_id": ticket, "reason": "low_confidence"}}

        if action_result and action_result.get("status") == "declined":
            # Saying no needs no model: a model once replied "I'm sorry, but I can't process a refund", which reads
            # as if we refused the customer.
            text = prompts.DECLINED
            await trace.emit({"type": "token", "text": text})
            return {"answer": text, "canned": True}

        if action_result and action_result.get("status") == "escalated" and action_result.get("message"):
            # Handed to a human team: the rules' exact message and the ticket. Browser test: a model draft asked
            # Priya to "confirm" forwarding a refund that had already been forwarded, and a policy-check fallback
            # dropped the ticket number.
            text = with_ticket(action_result["message"], action_result)
            await trace.emit({"type": "token", "text": text})
            return {"answer": text, "canned": True}

        if intent == "human_request" and not action_result:
            ident = deps.identity.current(state["session_id"])
            if ident:
                r = deps.actions.execute(ident, "create_ticket", {"summary": "Customer asked for a human agent"})
                text = f"Of course. I've created ticket {r.ticket_id} with a summary of our conversation, and a human agent will pick it up."
                esc = {"team": "support", "ticket_id": r.ticket_id, "reason": "human_request"}
            else:
                text = ("Of course. To hand you to the right team with your account details, I'll need to verify you first "
                        "(or you can email support@orbitask.example). " + prompts.verification_request_only(prompts.ASK_VERIFICATION))
                esc = {"team": "support", "ticket_id": None, "reason": "human_request"}
            await trace.emit({"type": "token", "text": text})
            return {"answer": text, "escalation": esc, "canned": True}

        async with trace.step("generate", "Writing a response") as step:
            numbered = "\n\n".join(
                f"[S{i}] {c['title']} > {c['section']} (tiers: {', '.join(c['tiers'])}; status: {c['status']})\n{c['text']}"
                for i, c in enumerate(sources, 1)) or "(no sources)"
            sid = state["session_id"]
            answer_prompt = prompts.select("answer", sid, s.prompt_versions)
            rules = prompts.select("answer_voice_rules" if state.get("mode") == "voice" else "answer_chat_rules",
                                   sid, s.prompt_versions)
            system = answer_prompt.render(mode_rules=rules.render()) + f"\n\nLANGUAGE: {language_name(state.get('language'))}"
            answer_ref = f"{answer_prompt.ref}+{rules.ref}"
            account_ctx = state.get("account") or _session_identity_context(deps, sid)
            context = (f"SOURCES:\n{numbered}\n\nACCOUNT:\n{json.dumps(account_ctx, default=str) if account_ctx else '(not verified or not needed)'}"
                       f"\n\nACTION RESULT:\n{json.dumps(action_result, default=str) if action_result else '(none)'}")
            msgs: list[BaseMessage] = [SystemMessage(system), SystemMessage(context)]
            for m in state.get("history", [])[-2 * s.session_history_turns:]:
                msgs.append(HumanMessage(m["content"]) if m["role"] == "user" else AIMessage(m["content"]))
            msgs.append(HumanMessage(state["message"]))
            parts: list[str] = []
            try:
                async for token in deps.llm.stream(msgs, trace, purpose="answer", prompt_ref=answer_ref):
                    parts.append(token)
                    await trace.emit({"type": "token", "text": token})
            except LLMUnavailable:
                step.status = "failed"
                # Degraded answer: still useful when an action already ran.
                if action_result and action_result.get("message"):
                    # Found in a browser test: with the models rate-limited, Priya's escalation lost its ticket.
                    text = with_ticket(action_result["message"], action_result)
                elif (acct := state.get("account")) and acct.get("ok"):
                    # Browser test, both models out of quota: "What plan am I on?" got only "try again shortly".
                    # The facts are in hand, so give them plainly.
                    text = prompts.account_summary(acct)
                else:
                    text = prompts.LLM_DOWN + "Please try again shortly, or email support@orbitask.example."
                await trace.emit({"type": "replace", "text": text, "reason": "llm_unavailable"})
                return {"answer": text, "degraded": [*state.get("degraded", []), "llm_unavailable"]}
            answer = normalize_citations("".join(parts).strip())
            if not answer:
                # An empty completion (e.g. the output cap spent on reasoning): never show a blank bubble.
                step.status = "failed"
                answer = (with_ticket(action_result["message"], action_result) if (action_result or {}).get("message")
                          else prompts.LLM_DOWN + "Please try again shortly.")
                await trace.emit({"type": "replace", "text": answer, "reason": "empty_completion"})
                return {"answer": answer, "canned": not action_result,
                        "degraded": [*state.get("degraded", []), "empty_completion"]}
            # The ticket number is the customer's handle on an escalation: never leave it to the model.
            if with_ticket(answer, action_result) != answer:
                tail = with_ticket(answer, action_result)[len(answer):]
                await trace.emit({"type": "token", "text": tail})
                answer += tail
            step.detail = {"sources": len(sources)}
            return {"answer": answer}

    async def ground(state: AgentState, config: RunnableConfig) -> AgentState:
        trace = trace_of(config)
        answer = state.get("answer", "")
        if state.get("reply") or state.get("canned") or (not state.get("sources") and not state.get("action_result")):
            return {}
        async with trace.step("grounding_check", "Checking the answer against policy") as step:
            evidence = evidence_strings(state.get("sources", []), state.get("account"), state.get("action_result"), state["message"])
            if (who := _session_identity_context(deps, state["session_id"])) is not None:
                evidence.append(json.dumps(who))  # the customer's own workspace ID etc. aren't "made up"
            bad_numbers = unsupported_numbers(answer, evidence)
            issues: list[str] = [f"number not in sources: {n}" for n in bad_numbers]
            issues += action_consistency_issues(answer, state.get("action_result"))
            if not issues and s.rag_grounding_judge and state.get("sources"):
                numbered = "\n\n".join(f"[S{i}] {c['text']}" for i, c in enumerate(state["sources"], 1))
                judge_prompt = prompts.select("grounding_judge", state["session_id"], s.prompt_versions)
                msgs: list[BaseMessage] = [
                    SystemMessage(judge_prompt.render()),
                    HumanMessage(f"SOURCES:\n{numbered}\n\nACCOUNT:\n{json.dumps(state.get('account'), default=str)}\n\n"
                                 f"ACTION RESULT:\n{json.dumps(state.get('action_result'), default=str)}\n\n"
                                 f"ANSWER:\n{digits_for_check(answer)}"),
                ]
                try:
                    verdict = parse_json_object(await deps.llm.complete(
                        msgs, trace, purpose="grounding_judge", prompt_ref=judge_prompt.ref)) or {}
                    if verdict.get("supported") is False:
                        issues += [str(c) for c in verdict.get("unsupported_claims", [])][:5]
                except LLMUnavailable:
                    step.detail["judge"] = "unavailable"  # number check still applied
            step.detail.update({"supported": not issues, "issues": issues})
            if not issues:
                return {}
            log.warning("grounding check failed (trace=%s): %s", trace.trace_id, issues)
            action_result = state.get("action_result") or {}
            if action_result.get("message") and action_result.get("status") in (
                    "completed", "needs_confirmation", "escalated", "denied", "declined", "failed"):
                # Account actions: the business-rules result is authoritative. Show it verbatim instead of
                # withholding the reply (the action may already have happened). No ticket needed.
                step.detail["fallback"] = "action_result_message"
                text = with_ticket(action_result["message"], action_result)
                await trace.emit({"type": "replace", "text": text, "reason": "grounding_fallback_action", "issues": issues})
                return {"answer": text}
            step.status = "failed"
            # No action involved: withhold the draft and OFFER a human, rather than opening a ticket for every
            # unconfirmed answer (a simple "how did you do that?" shouldn't land in a support queue). Same shape as
            # a low-confidence question; "yes, connect me" then goes through the normal human handoff.
            text = prompts.GROUNDING_FAILED
            await trace.emit({"type": "replace", "text": text, "reason": "grounding_failed", "issues": issues})
            return {"answer": text, "escalation": {"team": "support", "ticket_id": None, "reason": "grounding_failed"}}

    # ------------------------------------------------------------------ edges

    def after_understand(state: AgentState) -> str:
        intent = state["route"]["intent"]
        if intent in {"greeting", "out_of_scope", "clarify_confirmation", "voice_confirm_phrase", "readback_rejected",
                      "repeat_last", "nothing_needed", "already_verified", "nothing_pending", "goodbye"}:
            return "respond"
        if intent == "human_request":
            return "respond_human"
        if intent in {"confirm", "decline"} and not state.get("pending_action"):
            return "retrieve"  # a stray yes/no: treat as a normal question
        if intent in {"decline", "end_session"}:
            return "act" if intent == "decline" else "respond"  # saying no / logging out needs no verification
        if state["route"].get("needs_account") or intent in {"confirm", "decline", "provide_verification"}:
            return "verify"
        return "retrieve"

    def after_verify(state: AgentState) -> str:
        if state.get("reply") or not state.get("identity"):
            return "respond"
        intent = state["route"]["intent"]
        if intent == "human_request":
            return "respond"
        if intent in {"confirm", "decline"} and state.get("pending_action"):
            return "act"
        return "account"

    def after_account(state: AgentState) -> str:
        return "respond" if state["route"]["intent"] == "provide_verification" else "retrieve"

    def after_retrieve(state: AgentState) -> str:
        route = state["route"]
        if route["intent"] == "account_action" and route.get("action"):
            return "act"
        return "respond"

    g: StateGraph = StateGraph(AgentState)
    g.add_node("understand", understand)
    g.add_node("verify", verify)
    g.add_node("account", account)
    g.add_node("retrieve", retrieve)
    g.add_node("act", act)
    g.add_node("respond", respond)
    g.add_node("ground", ground)
    g.add_edge(START, "understand")
    g.add_conditional_edges("understand", after_understand,
                            {"respond": "respond", "respond_human": "respond", "verify": "verify", "retrieve": "retrieve",
                             "act": "act"})
    g.add_conditional_edges("verify", after_verify, {"respond": "respond", "act": "act", "account": "account"})
    g.add_conditional_edges("account", after_account, {"respond": "respond", "retrieve": "retrieve"})
    g.add_conditional_edges("retrieve", after_retrieve, {"act": "act", "respond": "respond"})
    g.add_edge("act", "respond")
    g.add_edge("respond", "ground")
    g.add_edge("ground", END)
    return g.compile()


_SESSION_LOCKS: dict[str, asyncio.Lock] = {}


async def record_voice_exchange(deps: AgentDeps, session_id: str, user_text: str, agent_text: str) -> None:
    """Save a voice exchange the realtime model handled on its own (no backend call), e.g. "okay" / "thanks".

    Keeps chat, the drawer and later model calls aware of the whole conversation. Uses the same per-session lock
    as run_turn, and the same redaction, so a spoken card number is never stored.
    """
    lock = _SESSION_LOCKS.setdefault(session_id, asyncio.Lock())
    async with lock:
        session: SessionState = await deps.sessions.get(session_id)
        if user_text.strip():
            session.add("user", redact(user_text)[0], "voice", voice_only=True)
        session.add("assistant", agent_text, "voice", voice_only=True)
        await deps.sessions.save(session)


async def run_turn(deps: AgentDeps, graph: Any, session_id: str, message: str, mode: str = "chat",
                   emit: Emit | None = None,
                   voice_interrupted: bool = False, heard_text: str = "") -> dict[str, Any]:
    """Run one customer turn end to end and persist session state.

    Turns of one session run one at a time (chat and voice share a session), so two "yes" messages
    can't both see the same waiting action. Multi-instance deployments need a Redis lock here; the
    idempotency key on confirmed actions is the second line of defence.
    """
    lock = _SESSION_LOCKS.setdefault(session_id, asyncio.Lock())
    async with lock:
        return await _run_turn(deps, graph, session_id, message, mode, emit, voice_interrupted, heard_text)


async def _run_turn(deps: AgentDeps, graph: Any, session_id: str, message: str, mode: str,
                    emit: Emit | None, voice_interrupted: bool = False,
                    heard_text: str = "") -> dict[str, Any]:
    # Secrets never reach a model, the history or the logs (agent/redact.py).
    message, redacted = redact(message)
    if mode == "voice":
        message = normalize_spoken_identifiers(message)  # "priya at acme dot example", "W S 2 1 8 8 4 0"
    session: SessionState = await deps.sessions.get(session_id)
    trace = Trace(session_id, emit=emit, prices=deps.settings.llm_model_prices)
    await trace.emit({"type": "start", "trace_id": trace.trace_id, "mode": mode})

    if session.message_count >= deps.settings.session_max_messages:
        text = "This demo session has reached its message limit. Please start a new session."
        await trace.emit({"type": "token", "text": text})
        await trace.emit({"type": "final", "answer": text, "trace": trace.summary(), "sources": [], "escalation": None})
        return {"answer": text}

    state: AgentState = {
        "session_id": session_id, "mode": mode, "message": message,
        "history": session.recent(deps.settings.session_history_turns), "pending_action": session.pending_action,
        "deferred_route": session.deferred_route, "partial_ids": session.partial_ids,
        "identity_switches": session.identity_switches,
        "earlier_identity_ended": session.context_start > 0,  # an end_session or switch happened in this chat
        "awaiting_readback": session.awaiting_readback, "voice_interrupted": voice_interrupted,
        "heard_text": redact(heard_text)[0] if heard_text else "",
        "language": session.language,
        "sources": [], "degraded": [],
    }
    try:
        result: AgentState = await graph.ainvoke(state, config={"configurable": {"trace": trace}})
    except Exception as exc:  # noqa: BLE001 - last-resort safety net; never leave the UI hanging
        log.exception("agent turn failed (session=%s trace=%s)", session_id, trace.trace_id)
        text = "Something went wrong on my side. I've logged it. Please try again, or email support@orbitask.example."
        await trace.emit({"type": "replace", "text": text, "reason": "internal_error"})
        await trace.emit({"type": "error", "message": f"{type(exc).__name__}: {exc}"[:300]})
        result = {"answer": text, "sources": [], "escalation": None,
                  "degraded": [f"internal_error: {type(exc).__name__}: {exc}"[:300]]}

    answer = result.get("answer", "")
    extra = (result.get("route") or {}).get("additional_request")
    if extra and not result.get("reply") and result.get("route", {}).get("intent") not in {"end_session"}:
        tail = prompts.additional_request(extra)
        answer += tail
        await trace.emit({"type": "token", "text": tail})
    # Voice + money: always tell them the phrase that confirms (added last, so it survives any grounding fallback).
    new_pending = result.get("pending_action")
    if (mode == "voice" and new_pending and new_pending.get("action") in MONEY_ACTIONS
            and (result.get("action_result") or {}).get("status") == "needs_confirmation"
            and CONFIRM_PHRASE[new_pending["action"]] not in answer.lower()):
        answer += f" If so, say: {CONFIRM_PHRASE[new_pending['action']]}."
        await trace.emit({"type": "replace", "text": answer, "reason": "voice_confirm_phrase"})
    if mode == "voice" and re.search(r"\d\s*–\s*\d", answer):
        # Ranges are read aloud: "5–10 business days" came out as "5 10" in the live voice transcript.
        answer = re.sub(r"(\d)\s*–\s*(\d)", r"\1 to \2", answer)
        await trace.emit({"type": "replace", "text": answer, "reason": "voice_ranges"})
    if redacted:
        answer = redact_notice(redacted) + answer
        await trace.emit({"type": "replace", "text": answer, "reason": "redacted"})
    if result.get("override_attempt") and not result.get("reply") and not answer.startswith(prompts.OVERRIDE_NOTICE):
        answer = prompts.OVERRIDE_NOTICE + answer
        await trace.emit({"type": "replace", "text": answer, "reason": "override_attempt"})
    if result.get("identity_event") == IdentityDecision.SWITCH.value and not answer.startswith(SWITCH_NOTICE):
        answer = SWITCH_NOTICE + answer
        await trace.emit({"type": "replace", "text": answer, "reason": "identity_switched"})
    if result.get("identity_event") in {IdentityDecision.SWITCH.value, IdentityDecision.LIMIT_REACHED.value,
                                        "end_session"}:
        session.start_new_context()  # the model never sees the previous account's conversation again
        session.identity_switches = result.get("identity_switches", session.identity_switches)
    session.add("user", message, mode)
    session.add("assistant", answer, mode)
    session.message_count += 1
    if "pending_action" in result:
        session.pending_action = result.get("pending_action")
    if "deferred_route" in result:
        session.deferred_route = result.get("deferred_route")
    if "partial_ids" in result:
        session.partial_ids = result.get("partial_ids")
    session.awaiting_readback = bool(result.get("readback_requested"))  # only the turn that asked keeps it open
    summary = trace.summary()
    session.last_trace = summary
    await deps.sessions.save(session)

    sources = [{"ref": f"S{i}", "chunk_id": c["chunk_id"], "doc_id": c["doc_id"], "title": c["title"],
                "section": c["section"], "score": c["score"], "text": c["text"]}
               for i, c in enumerate(result.get("sources", []), 1)]
    final = {"type": "final", "answer": answer, "sources": sources, "escalation": result.get("escalation"),
             "identity": result.get("identity") or _identity_dict(deps.identity.current(session_id)),
             "account_tier": (result.get("account") or {}).get("tier"),
             "pending_action": session.pending_action, "degraded": result.get("degraded", []), "trace": summary,
             "offer_end_session": bool(result.get("offer_end_session"))}
    await trace.emit(final)
    return final


__all__ = ["AgentDeps", "build_agent", "run_turn", "RetrievedChunk"]
