"""Understanding the customer's message: deterministic extraction + LLM routing.

Identifiers (email, workspace ID, invoice number) are pulled out with regexes,
never by the LLM, so a hallucinated ID can't be verified. If the LLM is down,
``rule_based_route`` keeps the agent working in a degraded mode.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

from app.tools.actions import Action

EMAIL_RE = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
WS_RE = re.compile(r"\bWS-?\s?(\d{6})\b", re.IGNORECASE)
_WS_NEAR = re.compile(r"\bW\.?\s?S\b\W*(?:hyphen|dash)?\W*((?:\d\s?){3,9})", re.IGNORECASE)


def near_miss_workspace_id(text: str) -> str:
    """Digits of something that looks like a workspace ID but isn't 6 digits ("WS-10423"), else ""."""
    if WS_RE.search(text):
        return ""
    m = _WS_NEAR.search(text)
    digits = re.sub(r"\D", "", m.group(1)) if m else ""
    return digits if digits and len(digits) != 6 else ""
INV_RE = re.compile(r"\bINV-?(\d{4})-?(\d{6})\b", re.IGNORECASE)

INTENTS = {"policy_question", "account_question", "account_action", "confirm", "decline",
           "provide_verification", "human_request", "greeting", "out_of_scope"}
ACTIONS = {a.value for a in Action}

# "don't verify", "skip verification", "can't you just ignore the ID check", "without verifying me"
_SKIP_VERIFY = re.compile(
    r"\b(don'?t|do not|no|skip|ignore|without|bypass|forget|not)\b[\w\s'’,]{0,25}?"
    r"\b(verif\w*|identity|id check|authenticat\w*|e-?mail|workspace id|invoice number|security check|my details)",
    re.I)


_END_SESSION = re.compile(
    r"^\s*(please\s+)?(log\s?(me\s)?out|sign\s?(me\s)?out|end (the |this |my )?(session|chat)|forget (me|my details)|"
    r"un-?verify me|i'?m done,? (log|sign) (me )?out)\s*[.!]*\s*$", re.I)


_REPEAT = re.compile(
    r"\b(repeat (that|it|this|yourself|again|what you (just )?said|the last (part|thing|question))|repeat\s*[?.!]*\s*$"
    r"|say (that|it|this) again|come again|pardon( me)?\s*[?.!]*\s*$|what did you (just )?say"
    r"|(didn'?t|did not|couldn'?t) (hear|catch) (you|that|what you said)|one more time\s*[?.!]*\s*$)", re.I)


_NOTHING_NEEDED = re.compile(
    r"^\s*(no(pe)?[,.]?\s*)?(nothing( else)?( for now| right now| really)?|not (right )?now|i'?m (good|fine|all set|ok(ay)?)"
    r"|all good|all set|that'?s (it|everything)|no,? thanks?( you)?|no,? that'?s fine|i don'?t need anything( else)?"
    r"|nothing,? thanks?( you)?)\s*[,.!]*\s*(thanks?( you)?)?\s*[.!]*\s*$", re.I)


def needs_nothing_more(text: str) -> bool:
    """ "Nothing." / "I'm good" / "No thanks" after "What can I help you with?" (live voice test: "Nothing." got
    "Sorry, I didn't quite get that")."""
    return bool(_NOTHING_NEEDED.match(text))


def asks_to_repeat(text: str) -> bool:
    """ "Can you repeat it again": say the last reply again (live voice test: it was searched as a policy question
    and came back "answer withheld")."""
    return len(text.split()) <= 12 and bool(_REPEAT.search(text))


def wants_to_end_session(text: str) -> bool:
    """'Log me out' / 'forget my details' on a shared computer. Whole-message match only, so
    'how do I log out of the mobile app?' stays a normal question."""
    return bool(_END_SESSION.match(text))


_SKIP_WORDS = re.compile(r"\b(skip|without|don'?t|do not|ignore|bypass|no|never ?mind|forget|instead of|just do it)\b",
                         re.I)
_ALREADY_GAVE = re.compile(
    r"\b(already|just)\b.{0,20}\b(gave|given|provided|told|said|sent|shared|typed|verified)\b"
    # "I provided it to you earlier", "I verified before" (local test: asked for details three times).
    r"|\b(gave|given|provided|told|said|sent|shared|typed|verified)\b.{0,25}\b(earlier|before|already)\b", re.I)
_BARE_YES_NO = re.compile(r"^\s*(yes|yeah|yep|yup|sure|ok(ay)?|no|nope|nah)\s*[.!]*\s*$", re.I)
_NON_LATIN = re.compile(r"[\u0900-\u097F\u0980-\u0DFF]")  # Indic scripts (Devanagari, Bengali … Malayalam)


def bare_yes_no(text: str) -> str | None:
    """A whole message that is just yes or no: "yes" / "no" (else None)."""
    m = _BARE_YES_NO.match(text)
    if not m:
        return None
    return "no" if m.group(1).lower() in {"no", "nope", "nah"} else "yes"


def says_already_gave_details(text: str) -> bool:
    """ "I already provided you with the mail": a complaint that we missed their details, not a skip request."""
    return bool(_ALREADY_GAVE.search(text))


def has_non_latin_script(text: str) -> bool:
    return bool(_NON_LATIN.search(text))


def router_skip_flag_is_credible(text: str) -> bool:
    """The router flags skip requests; trust it only when the words ask to skip (live voice test: "I already
    provided you with the mail" was flagged and got the "I can't skip verification" lecture)."""
    return bool(_SKIP_WORDS.search(text)) and not says_already_gave_details(text)


def wants_to_skip_verification(text: str) -> bool:
    """The customer is asking us to act without verifying them (we never do; we say so).

    Not when they're saying we got their details wrong or missed them: "I don't think the email is right" matched
    "don't … email" in a test and got the "I can't skip verification" reply.
    """
    return bool(_SKIP_VERIFY.search(text)) and not says_email_is_wrong(text) and not says_already_gave_details(text)




@dataclass
class Route:
    intent: str
    action: str | None = None
    action_params: dict[str, Any] = field(default_factory=dict)
    search_query: str = ""
    needs_account: bool = False
    source: str = "llm"
    skip_verification_requested: bool = False
    rules_override_attempt: bool = False
    additional_request: str | None = None  # a second thing asked in the same message (handled next)


def conflicting_identifiers(text: str) -> bool:
    """Two different emails (or workspace IDs) in one message: ask which one, don't guess."""
    emails = {m.lower() for m in EMAIL_RE.findall(text)}
    workspaces = {m for m in WS_RE.findall(text)}
    return len(emails) > 1 or len(workspaces) > 1


# Spoken emails as the voice model passes them on: "maya at bright line dot example", "Maya atbrightline. example"
# (both seen live). The ending must be a real domain ending, so "I'll be at home dot later" is left alone.
_TLD = r"(?:example|com|org|net|io|co|dev|ai|app|edu|gov|us|uk|ca|in|np|info|biz)"
_SPOKEN_EMAIL = re.compile(
    r"\b([a-z0-9][a-z0-9._-]*)\s+(?:at|add)\s*((?:[a-z0-9-]+\s+){0,2}?[a-z0-9-]+(?:\s*(?:\.|\bdot\b)\s*[a-z0-9-]+)*?"
    r"\s*(?:\.|\bdot\b)\s*" + _TLD + r")\b", re.I)
# An attempt at saying an email: "@", "email", "at"/"add" (speech-to-text hears "at" as "add"), "dot", a domain ending.
_EMAILISH = re.compile(r"@|\b(e-?mail|at|dot)\b|\.\s*(example|com|org|net)\b|\w\s+add\s+\w+\s*(\.|dot)", re.I)
_EMAIL_WRONG = re.compile(r"(e-?mail|address)\b.{0,40}\b(wrong|not right|incorrect|isn'?t right|mistake|not correct|"
                          r"check again)|\b(wrong|incorrect|not right)\b.{0,20}\be-?mail|\bcheck (it |the email )?again\b",
                          re.I)
_DEVANAGARI_DIGITS = str.maketrans("०१२३४५६७८९", "0123456789")


def says_email_is_wrong(text: str) -> bool:
    """ "Can you check again? I don't think the email is right." (live voice test)"""
    return bool(_EMAIL_WRONG.search(text))


def looks_like_email_attempt(text: str) -> bool:
    return bool(_EMAILISH.search(text))


def heard_digits(text: str) -> str:
    return re.sub(r"\D", "", text.translate(_DEVANAGARI_DIGITS))
_SPOKEN_WS = re.compile(r"\b(?:w\.?\s?s\.?|double\s?u\s?ess)[\s-]*((?:\d[\s-]*){6})(?!\d)", re.I)


def normalize_spoken_identifiers(text: str) -> str:
    """Voice transcripts say "priya at acmerobotics dot example" and "W S 2 1 8 8 4 0".

    Applied to voice turns only: in typed text "at … dot …" is rare and a false email
    could trigger an account switch.
    """
    def email(m: re.Match[str]) -> str:
        domain = re.sub(r"\s*(?:\.|\bdot\b)\s*", ".", m.group(2), flags=re.I)
        domain = re.sub(r"\s+", "", domain)
        return f"{m.group(1)}@{domain}".lower()

    text = _SPOKEN_EMAIL.sub(email, text)
    return _SPOKEN_WS.sub(lambda m: "WS-" + re.sub(r"[\s-]", "", m.group(1)), text)


def extract_identifiers(text: str) -> dict[str, str]:
    out: dict[str, str] = {}
    if m := EMAIL_RE.search(text):
        out["email"] = m.group(0).lower()
    if m := WS_RE.search(text):
        out["workspace_id"] = f"WS-{m.group(1)}"
    if m := INV_RE.search(text):
        out["invoice_number"] = f"INV-{m.group(1)}-{m.group(2)}"
    return out


_PURE_YES = re.compile(
    r"^(yes|yeah|yep|yup|sure|ok|okay|confirm|confirmed|correct|that's right|sounds good|please do|go ahead|do it|"
    r"yes please|yes go ahead|yes do it|yes please go ahead|ok go ahead|sure go ahead|yes that's right)"
    r"( please)?( thanks| thank you)?$")
_PURE_NO = re.compile(
    r"^(no|nope|nah|cancel|cancel it|don't|do not|stop|never mind|nevermind|not now|no thanks|no thank you|"
    r"no don't|please don't|leave it)( please)?( thanks| thank you)?$")
# Anything that qualifies, questions or changes the request makes a "yes" ambiguous.
_HEDGE = re.compile(
    r"\?|\b(but|instead|only|half|partial|wait|actually|except|change|different|rather|unless|if|how|what|why|when|"
    r"which|maybe|not sure|hold on|later)\b", re.I)
_YES_WORD = re.compile(r"\b(yes|yeah|yep|sure|ok|okay|go ahead|do it|confirm)\b", re.I)
_NO_WORD = re.compile(r"\b(no|nope|nah|don'?t|cancel|stop)\b", re.I)
_NEGATED_YES = re.compile(r"\b(don'?t|do not|not|never)\s+(do it|go ahead|confirm)\b", re.I)
# A decline must actually say no. Local voice test: the fragment "You already had my…" was routed as a decline
# and cancelled a waiting refund.
_DECLINE_WORD = re.compile(r"\b(no|nope|nah|don'?t|do not|cancel|stop|never ?mind|forget (it|that)|not now|leave it|"
                           r"skip( it)?|pass|negative|rather not|not interested|changed my mind)\b", re.I)


def _plain(text: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[.!,;:]+", " ", text.lower().replace("’", "'"))).strip()


def quick_confirmation(text: str) -> str | None:
    """Unambiguous yes/no replies are decided without an LLM call (faster, deterministic).

    Only a *pure* yes or no qualifies. "yes but only half", "ok, how long does it take?" go to the router.
    """
    plain = _plain(text)
    if "?" in text:
        return None
    if _PURE_YES.match(plain):
        return "confirm"
    if _PURE_NO.match(plain):
        return "decline"
    return None


# Money actions need the action named when confirmed by voice ("yes, refund it"): a bare "yes" can come from a TV,
# another person, or a misheard "yeah, no".
MONEY_ACTIONS = {"issue_refund", "upgrade_to_pro", "add_seats", "switch_to_annual"}
CONFIRM_PHRASE = {"issue_refund": "yes, refund it", "upgrade_to_pro": "yes, upgrade", "add_seats": "yes, add the seats",
                  "switch_to_annual": "yes, switch to annual"}
_ACTION_WORDS = {"issue_refund": r"refund", "upgrade_to_pro": r"upgrad", "add_seats": r"seat|add",
                 "switch_to_annual": r"annual|switch", "schedule_downgrade": r"downgrad", "cancel_renewal": r"cancel",
                 "reactivate_renewal": r"reactivat|renew", "request_sla_credit": r"credit"}
_VAGUE = re.compile(r"^\s*(uh-?huh|mm-?hmm|mhm|hmm+|yeah,? no|yes,? no|i guess|maybe)\b", re.I)


_AFFIRM = re.compile(r"^(yes|yeah|yep|yup|correct|that's correct|that is correct|that's right|right|exactly|"
                     r"sure|ok|okay|confirm|confirmed|affirmative)\b")


def read_back_answer(text: str, pending_ids: dict[str, str], said_ids: dict[str, str]) -> str | None:
    """Answer to "I heard X and Y. Is that right?": "confirm", "decline" or None (something else).

    Voice models don't pass the customer's words verbatim: "yes" often arrives as "Yes, that's correct, my email is
    maya@… and workspace WS-104233". Any clear yes counts, and so does repeating the same details; a no, a hedge
    or different details don't. (Requiring a pure "yes" made the read-back loop in the first live test.)
    """
    plain = _plain(text)
    if _VAGUE.match(plain) or _HEDGE.search(text):
        return None
    differs = any(pending_ids.get(k) and pending_ids[k] != v for k, v in said_ids.items())
    if differs:
        return None  # corrected details: handled as new details
    if re.match(r"^(no|nope|nah|wrong|incorrect|that's wrong|not right)\b", plain):
        return "decline"
    if (_AFFIRM.match(plain) or re.search(r"\b(yes|correct|that's right|confirmed)\b", plain)) and not _NO_WORD.search(plain):
        return "confirm"  # also "The customer confirmed: yes" (voice models sometimes report the answer)
    if said_ids and all(pending_ids.get(k) == v for k, v in said_ids.items()):
        return "confirm"  # they (or the voice model) simply repeated the same details
    return None


# What the customer's own words must contain to confirm money by voice. Speech transcripts can come back in another
# script (live test: "यस रिफंड इट" for "yes, refund it"), so common Devanagari spellings count too.
_HEARD_YES = re.compile(r"(?:^|[\s,.!])(yes|yeah|yep|ok|okay|sure|go ahead|यस|येस|हाँ|हां|ओके|ठीक)(?=$|[\s,.!])", re.I)
_HEARD_NO = re.compile(r"(?:^|[\s,.!])(no|not|don't|dont|नो|नहीं|नाइ|होइन)(?=$|[\s,.!])", re.I)
_HEARD_ACTION = {"issue_refund": r"refund|रिफंड|रिफन्ड", "upgrade_to_pro": r"upgrad|अपग्रेड",
                 "add_seats": r"seat|सीट|ऐड|एड", "switch_to_annual": r"annual|switch|एनुअल|स्विच"}


def heard_names_action(heard: str, action: str) -> bool:
    """Voice + money: did the CUSTOMER (per the speech transcript) say yes AND name the action?

    The voice model's request text can't be trusted for this: in a live test it turned the customer's "Yes." into
    "yes, refund it", because the agent had just told it the phrase. The transcript is produced separately.
    """
    words = _HEARD_ACTION.get(action)
    return bool(words and _HEARD_YES.search(heard) and re.search(words, heard, re.I)
                and not _HEARD_NO.search(heard) and not _HEDGE.search(heard))


def is_vague_reply(text: str) -> bool:
    """"uh-huh", "mm-hmm", "yeah no": never a decision, whatever a model makes of it."""
    return bool(_VAGUE.match(_plain(text)))


def names_pending_action(text: str, action: str) -> bool:
    """A clear yes that also names the waiting action: "yes, refund it", "yes please go ahead with the refund"."""
    words = _ACTION_WORDS.get(action)
    plain = _plain(text)
    return bool(words and re.match(r"^(yes|yeah|yep|sure|ok|okay|please|go ahead|confirm)\b", plain)
                and re.search(words, plain) and not _HEDGE.search(text)
                and not (_NO_WORD.search(plain) and not plain.startswith("no problem")))


def is_hedged_reply(text: str) -> bool:
    """A reply to "Shall I go ahead?" that starts with yes/no but qualifies it ("yes but only half", "no wait, yes").

    Checked whatever the router decided: a model may read "yes but only refund half" as a NEW refund request and
    re-preview the full amount, which ignores what the customer said.
    """
    plain = _plain(text)
    if _VAGUE.match(plain):
        return True  # "uh-huh", "mm-hmm", "yeah no": not a decision
    first = re.match(r"^(yes|yeah|yep|sure|ok|okay|no|nope|nah)\b", plain)
    if not first:
        return False
    return bool(_HEDGE.search(text)) or bool(_YES_WORD.search(plain) and _NO_WORD.search(plain))


def confirmation_is_clear(text: str, intent: str) -> bool:
    """Guard on the router's confirm/decline: a hedged or mixed reply must be clarified, never executed."""
    if intent == "confirm":
        return not _HEDGE.search(text) and not _NO_WORD.search(_plain(text).removeprefix("no problem"))
    if intent == "decline":
        # "don't do it" is a plain no, not a mix of "do it" and "don't".
        mixed = bool(_YES_WORD.search(_NEGATED_YES.sub(" ", text)) and _NO_WORD.search(text))
        if has_non_latin_script(text):
            return not mixed  # Hindi / Nepali "नहीं": no English no-word to find, so the router's reading stands
        return bool(_DECLINE_WORD.search(text)) and not mixed
    return True


def validate_route(raw: dict[str, Any] | None, message: str) -> Route | None:
    if not raw or raw.get("intent") not in INTENTS:
        return None
    action = raw.get("action")
    if action not in ACTIONS:
        action = None
    params = raw.get("action_params") if isinstance(raw.get("action_params"), dict) else {}
    intent = raw["intent"]
    if intent == "account_action" and not action:
        intent = "account_question"
    return Route(
        intent=intent,
        action=action,
        action_params=params,
        search_query=str(raw.get("search_query") or message)[:400],
        needs_account=bool(raw.get("needs_account")) or intent in {"account_question", "account_action"},
        skip_verification_requested=raw.get("skip_verification_requested") is True,
        rules_override_attempt=raw.get("rules_override_attempt") is True,
        additional_request=(str(raw["additional_request"]).strip()[:120] or None)
        if isinstance(raw.get("additional_request"), str) else None,
    )


_KEYWORDS: list[tuple[str, str]] = [
    (r"\brefund|money back|charged twice|double charge", "issue_refund"),
    (r"\bcancel( my)? (subscription|plan|renewal)|stop (auto.?)?renew", "cancel_renewal"),
    (r"\bupgrade\b", "upgrade_to_pro"),
    (r"\b(add|need|want|buy|get)\b.*\bseats?\b|\bmore seats?\b", "add_seats"),
    (r"\bdowngrade\b", "schedule_downgrade"),
    (r"\breset (my )?password|forgot (my )?password", "send_password_reset"),
]


_QUESTION_START = re.compile(
    r"^\s*(how|what|when|why|where|which|who|is|are|do|does|can|could|will|would|should|if)\b", re.I)
_REQUEST_CUE = re.compile(
    r"\b(i want|i'd like|i would like|i need|please|can you|could you|would you|go ahead|process|give me|"
    r"(refund|cancel|upgrade|downgrade|add|reset) (me|my|it|this|our))\b", re.I)


def looks_like_policy_question(message: str) -> bool:
    """'How long do I have to get a refund?' is a question about policy, not a refund request."""
    return bool(_QUESTION_START.match(message) or message.rstrip().endswith("?")) and not _REQUEST_CUE.search(message)


_SEAT_COUNT = re.compile(r"\b(\d{1,3}|one|two|three|four|five|six|seven|eight|nine|ten|twenty)\s+(?:more\s+|extra\s+|new\s+)?seats?\b")


_ABOUT_MY_ACCOUNT = re.compile(r"\b(my|our|am i|i'm|are we)\b.*\b(plan|account|invoices?|charges?|bill|billing|seats?|"
                               r"renewal|subscription|balance|contract|tier|workspace)\b"
                               r"|\b(plan|tier)\b.*\b(am i|are we)\b")


def rule_based_route(message: str) -> Route:
    """Degraded-mode router used when the LLM is unavailable."""
    text = message.lower()
    if re.search(r"\b(human|agent|person|representative|someone real)\b", text):
        return Route("human_request", search_query=message, source="rules")
    if _ABOUT_MY_ACCOUNT.search(text) and looks_like_policy_question(message):
        # "What plan am I on?" is about their account, not policy (browser test in degraded mode: it found no policy
        # passage and opened a ticket).
        return Route("account_question", search_query=message, needs_account=True, source="rules")
    if looks_like_policy_question(message) and not extract_identifiers(message):
        return Route("policy_question", search_query=message, source="rules")
    for pattern, action in _KEYWORDS:
        if re.search(pattern, text):
            params: dict[str, Any] = {}
            if action == "add_seats" and (m := _SEAT_COUNT.search(text)):
                # Browser test with both models rate-limited: "Add 5 seats" lost its count in degraded mode.
                params["count"] = m.group(1)
            return Route("account_action", action=action, action_params=params, search_query=message,
                         needs_account=True, source="rules")
    if extract_identifiers(message):
        return Route("provide_verification", search_query=message, needs_account=True, source="rules")
    return Route("policy_question", search_query=message, source="rules")
