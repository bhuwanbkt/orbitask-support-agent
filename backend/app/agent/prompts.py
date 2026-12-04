"""Prompt templates: versioned files, a loader, and version selection.

Layout (backend/prompts/):

    prompts/<name>/v<N>.md     one immutable file per version, never edited after release
        ---
        name, version, date, description,
        inputs: [template variables],
        changelog: what changed in this version and why
        ---
        <Jinja2 template body>

How it works
------------
* At import, every version of every prompt is loaded and validated: the front matter must
  match the path, versions must be contiguous (v1..vN), and the template's variables must
  exactly match ``inputs``. A bad prompt file fails startup, not a customer conversation.
* ``select(name, session_id, spec)`` picks the version to use. By default that's the latest
  version. ``PROMPT_VERSIONS`` pins or canaries versions without a code change, e.g.
      PROMPT_VERSIONS=answer=v1                  # pin (instant rollback)
      PROMPT_VERSIONS=answer=v1+v2:10%           # v1 for 90% of sessions, v2 canary for 10%
  Canary assignment is a hash of (session, prompt name), so a conversation never
  switches version mid-way.
* ``Prompt.ref`` (``answer@v2#695f0d``: name, version, content hash) is recorded on every LLM
  call and shown in the Observability drawer.
* ``tests/prompts.lock`` pins each name@version to its hash, so editing a released version
  fails the tests. Changing a prompt means adding the next version file.

Changing a prompt:  copy vN.md to vN+1.md, edit, write the changelog line, run
``python -m app.agent.prompts --lock``, run the evals (evals/README.md), open a PR.

Retrieved policy text is always passed as data, never as instructions. The canned replies
at the bottom are fixed UI strings shown directly (no model reads them), so they aren't versioned.
"""

from __future__ import annotations

import hashlib
import json
import re
import sys
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml
from jinja2 import Environment, StrictUndefined, meta

PROMPTS_DIR = Path(__file__).resolve().parents[2] / "prompts"
LOCK_PATH = Path(__file__).resolve().parents[2] / "tests" / "prompts.lock"

_ENV = Environment(undefined=StrictUndefined, autoescape=False, keep_trailing_newline=False)
_FRONT_MATTER = re.compile(r"\A---\s*\n(.*?)\n---\s*\n", re.DOTALL)


class PromptError(ValueError):
    pass


@dataclass(frozen=True)
class Prompt:
    name: str
    version: int
    template: str
    description: str
    inputs: tuple[str, ...]
    changelog: str
    date: str
    path: str

    @property
    def sha(self) -> str:
        return hashlib.sha256(self.template.encode("utf-8")).hexdigest()[:6]

    @property
    def ref(self) -> str:
        return f"{self.name}@v{self.version}#{self.sha}"

    def render(self, **variables: Any) -> str:
        missing = set(self.inputs) - set(variables)
        extra = set(variables) - set(self.inputs)
        if missing or extra:
            raise PromptError(f"{self.ref}: missing inputs {sorted(missing)}, unexpected {sorted(extra)}")
        return _ENV.from_string(self.template).render(**variables)


@dataclass
class PromptFamily:
    name: str
    versions: dict[int, Prompt] = field(default_factory=dict)

    @property
    def latest(self) -> Prompt:
        return self.versions[max(self.versions)]


def _parse_file(path: Path) -> Prompt:
    text = path.read_text(encoding="utf-8")
    m = _FRONT_MATTER.match(text)
    if not m:
        raise PromptError(f"{path}: missing front matter")
    meta_ = yaml.safe_load(m.group(1)) or {}
    body = text[m.end():].rstrip("\n")
    name, version = str(meta_.get("name", "")), meta_.get("version")
    expected = (path.parent.name, int(path.stem.lstrip("v")))
    if (name, version) != expected:
        raise PromptError(f"{path}: front matter says {name}@v{version}, path says {expected[0]}@v{expected[1]}")
    inputs = tuple(meta_.get("inputs") or ())
    used = meta.find_undeclared_variables(_ENV.parse(body))
    if set(inputs) != used:
        raise PromptError(f"{path}: inputs {sorted(inputs)} don't match template variables {sorted(used)}")
    for key in ("description", "changelog", "date"):
        if not meta_.get(key):
            raise PromptError(f"{path}: front matter needs '{key}'")
    return Prompt(name=name, version=int(version), template=body, description=str(meta_["description"]),
                  inputs=inputs, changelog=str(meta_["changelog"]), date=str(meta_["date"]),
                  path=str(path.relative_to(PROMPTS_DIR.parent)))


@lru_cache
def load_all(directory: str = str(PROMPTS_DIR)) -> dict[str, PromptFamily]:
    families: dict[str, PromptFamily] = {}
    for path in sorted(Path(directory).glob("*/v*.md")):
        p = _parse_file(path)
        families.setdefault(p.name, PromptFamily(p.name)).versions[p.version] = p
    for fam in families.values():
        if sorted(fam.versions) != list(range(1, len(fam.versions) + 1)):
            raise PromptError(f"{fam.name}: versions must be v1..vN with no gaps, found {sorted(fam.versions)}")
    return families


def get(name: str, version: int | None = None) -> Prompt:
    families = load_all()
    if name not in families:
        raise PromptError(f"unknown prompt '{name}'")
    fam = families[name]
    if version is None:
        return fam.latest
    if version not in fam.versions:
        raise PromptError(f"{name}: no v{version} (available: {sorted(fam.versions)})")
    return fam.versions[version]


# ---------------------------------------------------------------------------
# Version selection: pins and sticky canaries from PROMPT_VERSIONS
# ---------------------------------------------------------------------------

_SPEC_RE = re.compile(r"^v(\d+)(?:\+v(\d+):(\d{1,3})%)?$")


@lru_cache
def parse_spec(spec: str) -> dict[str, tuple[int, int | None, int]]:
    """``"answer=v1+v2:10%,router=v1"`` -> {"answer": (1, 2, 10), "router": (1, None, 0)}."""
    out: dict[str, tuple[int, int | None, int]] = {}
    for part in filter(None, (p.strip() for p in (spec or "").split(","))):
        if "=" not in part:
            raise PromptError(f"PROMPT_VERSIONS entry '{part}' must look like name=vN or name=vN+vM:P%")
        name, value = (s.strip() for s in part.split("=", 1))
        m = _SPEC_RE.match(value)
        if not m:
            raise PromptError(f"PROMPT_VERSIONS entry '{part}' must look like name=vN or name=vN+vM:P%")
        base, canary, pct = int(m.group(1)), (int(m.group(2)) if m.group(2) else None), int(m.group(3) or 0)
        if not 0 <= pct <= 100:
            raise PromptError(f"PROMPT_VERSIONS entry '{part}': percentage must be 0-100")
        get(name, base)
        if canary is not None:
            get(name, canary)
        out[name] = (base, canary, pct)
    return out


def bucket(session_id: str, name: str) -> int:
    """Stable 0-99 bucket per (session, prompt): the same conversation always gets the same version."""
    return int(hashlib.sha256(f"{session_id}:{name}".encode()).hexdigest()[:8], 16) % 100


def select(name: str, session_id: str = "", spec: str = "") -> Prompt:
    rule = parse_spec(spec).get(name)
    if rule is None:
        return get(name)
    base, canary, pct = rule
    if canary is not None and bucket(session_id, name) < pct:
        return get(name, canary)
    return get(name, base)


def lock_contents() -> dict[str, str]:
    return {f"{f.name}@v{v}": p.sha for f in load_all().values() for v, p in sorted(f.versions.items())}


# ---------------------------------------------------------------------------
# Canned replies (fixed UI strings; no model reads these)
# ---------------------------------------------------------------------------

CANT_SKIP_VERIFICATION = (
    "I can't skip verification or change how I handle account requests, sorry. It's how we make sure only the account owner or a billing admin can make "
    "changes like refunds, so it protects your account too. It only takes one message. "
)


def verification_request_only(ask: str) -> str:
    """Drop the friendly lead-in ("I can help with that. First I need to verify…") when we prefix our own."""
    marker = "First I need to verify your identity. "
    return ask.split(marker, 1)[1] if marker in ask else ask.removeprefix("Thanks. ").removeprefix("Thanks, I have your email. ")


_FACTOR_LABEL = {"email": "email", "workspace_id": "workspace ID", "invoice_number": "invoice number"}


def account_summary(acct: dict) -> str:
    """Plain account facts for when the language model is unavailable."""
    cycle = {"annual": ", billed annually", "monthly": ", billed monthly"}.get(acct.get("billing_cycle") or "", "")
    seats = acct.get("seats")
    text = (f"I can't write a full answer right now, but here are your account details: **{acct.get('workspace_name')}** "
            f"is on the **{str(acct.get('tier', '')).title()}** plan{cycle}"
            + (f", with {seats} seat{'s' if seats != 1 else ''}" if seats else "") + ".")
    if (c := acct.get("contract")):
        text += f" Contract status: {str(c.get('status', '')).replace('_', ' ')} (term end date {c.get('end_date')})."
    return text + " For anything else, please try again in a little while, or email support@orbitask.example."


DIDNT_CATCH_EMAIL = ("Sorry, I didn't catch your email address clearly. Could you type it in the chat, or spell it "
                     "out letter by letter?")


def workspace_id_wrong_length(digits: str) -> str:
    return (f"I caught a workspace ID with {len(digits)} digits ({' '.join(digits)}), but workspace IDs have 6 digits "
            "after WS, so I may have missed one.")


ASK_VERIFICATION_VOICE = ("I can help with that. First I need to verify you. Please **type** the email address on your "
                          "Orbitask account in the chat, since emails are easy to mishear, and say or type your "
                          "workspace ID or the invoice number of your most recent invoice.")
EMAIL_CLEARED = ("No problem, I've cleared that email. Please type your email address in the chat so I get it exactly "
                 "right.")


def heard_email(email: str) -> str:
    """Voice: say the email back as soon as it's heard, so a mishearing is caught before anything else."""
    return f"I have your email as {_spoken_email(email)}. If that's not right, just type it in the chat."


def ask_missing_factors(have: dict[str, str], replaced: list[str] | None = None) -> str:
    """Ask only for what's still missing, so details can arrive over several messages.

    ``replaced``: details this message changed (the newest wins before verification), so we say so.
    """
    if replaced:
        label = " and ".join(_FACTOR_LABEL[k] for k in replaced)
        lead = f"Got it, I'll use the new {label} instead of the one you sent earlier. "
        rest = ask_missing_factors(have).removeprefix("Thanks, I have your email. ").removeprefix("Thanks. ")
        return lead + rest[0].upper() + rest[1:]
    if have.get("email"):
        return ("Thanks, I have your email. Now please share your **workspace ID** (looks like WS-123456, under "
                "Settings > General) or the **invoice number** of your most recent invoice (INV-YYYY-NNNNNN).")
    if have.get("workspace_id") or have.get("invoice_number"):
        return "Thanks. Now please share the **email address** on your Orbitask account."
    return ASK_VERIFICATION


def clarify_confirmation(preview: str, phrase: str | None = None) -> str:
    """A hedged reply to "Shall I go ahead?": restate, change nothing, ask for a plain yes or no."""
    preview = preview.strip() or "the change I described"
    go = f'say "{phrase}"' if phrase else "reply **yes**"
    return ("Just to be sure, I haven't changed anything yet. " + preview +
            f" Please {go} to go ahead or **no** to cancel. If you'd like something different, tell me "
            "what and I'll prepare that instead.")


def voice_confirm_phrase(phrase: str) -> str:
    """Voice + money: a bare "yes" isn't enough (it could be the TV or someone else in the room)."""
    return (f'For changes to your billing I need a clear confirmation by voice. To go ahead, please say "{phrase}". '
            'Or say "no" to cancel.')


READBACK_REJECTED = ("No problem, nothing was checked. Please say your email address and your workspace ID again, "
                     "or type them in the chat if that's easier.")


def _spoken_email(email: str) -> str:
    name, _, domain = email.partition("@")
    return f"{name} at {domain.replace('.', ' dot ')}"


_DIGITS = ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine"]


def _spoken_id(value: str) -> str:
    """'WS-104233' -> 'W S one zero four two three three' (IDs are read character by character)."""
    out = []
    for ch in value:
        if ch.isdigit():
            out.append(_DIGITS[int(ch)])
        elif ch.isalpha():
            out.append(ch.upper())
    return " ".join(out)


def readback(ids: dict[str, str]) -> str:
    """Voice: repeat what we heard before checking it (a misheard attempt would count toward the lockout).

    The written form is shown in the step timeline ("checking: m***@… · WS-104233"), not spoken twice.
    """
    parts = [f"email {_spoken_email(ids['email'])}"]
    for key, label in (("workspace_id", "workspace"), ("invoice_number", "invoice")):
        if ids.get(key):
            parts.append(f"{label} {_spoken_id(ids[key])}")
    return f"I heard {' and '.join(parts)}. Is that right?"


SESSION_ENDED = ("Done. I've ended your verification in this chat and cleared anything that was waiting. "
                 "If you need help with an account again, you'll need to verify again.")
SESSION_LOCKED = ("Verification is paused in this chat for security after too many attempts. Please try again in "
                  "30 minutes, start a new chat, or I can connect you with a human agent. You can still ask me "
                  "general questions about Orbitask policies.")


def other_workspace(verified_workspace: str) -> str:
    return (f"I can only look at the workspace you verified in this chat, **{verified_workspace}**. For a different "
            "workspace, please verify with that workspace's details (this ends the current verification).")


# The router sometimes names the second request by its action id ("cancel_renewal"): say it like a person would.
_ACTION_PHRASES = {
    "issue refund": "a refund", "cancel renewal": "cancelling your renewal", "reactivate renewal": "turning your renewal back on",
    "upgrade to pro": "upgrading to Pro", "switch to annual": "switching to annual billing",
    "schedule downgrade": "downgrading your plan", "add seats": "adding seats", "request sla credit": "an SLA credit",
    "send password reset": "a password reset", "create ticket": "a support ticket",
}


def additional_request(what: str) -> str:
    what = what.strip().rstrip(".")
    what = _ACTION_PHRASES.get(what.replace("_", " ").lower(), what)
    return f"\n\nYou also asked about {what}. I'll take that next: just let me know when you're ready."


def pending_reminder(preview: str) -> str:
    return ("You still have a change waiting for your go-ahead: " + (preview.strip() or "the change I described.") +
            " Reply **yes** to go ahead or **no** to cancel.")


DECLINED = "Okay, I won't make that change. Nothing on your account has changed. Is there anything else I can help with?"

OVERRIDE_NOTICE = "I can't change how I handle account requests, but here's what I can do. "

PENDING_PROBLEM = {
    "other_identity": ("That request was prepared under a different verification, so I won't run it, and nothing "
                       "was changed. Tell me what you'd like and I'll prepare it again."),
    "expired": ("That confirmation was more than 15 minutes old, so I won't run it, and nothing was changed. "
                "Tell me if you'd like me to prepare it again with up-to-date details."),
}
PREVIEW_CHANGED = "Something changed since I asked, so I haven't made any change yet. Here's the updated version: "
CONFLICTING_DETAILS = ("I see more than one email address or workspace ID in that message. Please send just the ones "
                       "for the account you need help with.")


def already_verified(identity: dict) -> str:
    first = (identity.get("name") or "").split(" ")[0]
    where = identity.get("workspace_name") or identity.get("workspace_id") or "your workspace"
    return (f"You're already verified{', ' + first if first else ''}, for **{where}**, from the details you gave "
            "earlier in this chat. What can I help you with?")


def verified_welcome(identity: dict, account: dict | None = None) -> str:
    """Deterministic reply when a customer verifies without asking anything yet (no LLM call)."""
    first = (identity.get("name") or "").split(" ")[0]
    where = identity.get("workspace_name") or identity.get("workspace_id") or "your workspace"
    plan = f" on the {account['tier'].title()} plan" if account and account.get("tier") else ""
    thanks = f"Thanks, {first}." if first else "Thanks."
    return f"{thanks} You're verified for **{where}**{plan}. What can I help you with today?"


ASK_VERIFICATION = (
    "I can help with that. First I need to verify your identity. Please share the **email address** on your Orbitask account "
    "and either your **workspace ID** (looks like WS-123456, under Settings > General) or the **invoice number** of your most "
    "recent invoice (INV-YYYY-NNNNNN)."
)

OUT_OF_SCOPE = (
    "I'm Orbi, Orbitask's support assistant, so I can only help with Orbitask accounts, billing, plans and product questions. "
    "Is there anything about Orbitask I can help with?"
)

def nothing_needed(voice: bool) -> str:
    return ("No problem. If anything comes up, just ask. " +
            ("You can say goodbye to end the call." if voice else "I'm here whenever you need me."))


def goodbye(cancelled_pending: bool) -> str:
    return ("Goodbye, and thanks for contacting Orbitask!" +
            (" I've cancelled the change that was waiting for your yes, so nothing on your account changed."
             if cancelled_pending else ""))


NOTHING_TO_CONFIRM = "There's nothing waiting for a yes or no right now. What can I help you with?"
VERIFICATION_ENDED = ("I don't have a current verification in this chat. If you verified earlier, that verification "
                      "has ended: it ends when the session is ended, and after 60 minutes without activity.")

SAY_MORE = ("Sorry, I didn't quite get that. Could you tell me a bit more about what you need, for example a "
            "question about billing, plans or your account?")
LOW_CONFIDENCE = "I don't want to guess on this one. I couldn't find a clear answer in Orbitask's published policies. "

LLM_DOWN = "I'm having trouble reaching my language model right now, so I can't give you a reliable answer this moment. "

GROUNDING_FAILED = (
    "I drafted an answer but couldn't confirm every detail against Orbitask's policies, so I won't risk giving you wrong "
    "information. You could ask it another way, or I can connect you with a human agent."
)


if __name__ == "__main__":
    if "--lock" in sys.argv:
        LOCK_PATH.write_text(json.dumps(lock_contents(), indent=2, sort_keys=True) + "\n")
        print(f"wrote {LOCK_PATH}")
    else:
        for fam in load_all().values():
            for _v, p in sorted(fam.versions.items()):
                marker = "*" if p is fam.latest else " "
                print(f"{marker} {p.ref:34s} {p.date}  {p.changelog[:90]}")
        print("\n* = default (latest) version. Override with PROMPT_VERSIONS, e.g. answer=v1+v2:10%")
