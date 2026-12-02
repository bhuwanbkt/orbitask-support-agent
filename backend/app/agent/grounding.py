"""Grounding checks on a drafted answer.

1. Deterministic: every number in the answer (amounts, days, percentages)
   must appear in the sources, account data, action result or the user's message.
   Cheap, catches the most dangerous hallucinations (wrong refund amounts).
2. LLM judge (optional): a second, temperature-0 pass that lists claims not
   supported by the sources.
"""

from __future__ import annotations

import json
import re
from collections.abc import Iterable
from typing import Any

_NUM_RE = re.compile(r"\$?\d[\d,]*(?:\.\d+)?%?")
# Numbers that are safe without a source: small counts and list markers.
_TRIVIAL = {str(i) for i in range(0, 11)}


def _normalize(token: str) -> str:
    token = token.replace("$", "").replace(",", "").rstrip("%")
    if "." in token:
        token = token.rstrip("0").rstrip(".")
    return token


def numbers_in(text: str) -> set[str]:
    return {_normalize(t) for t in _NUM_RE.findall(text)}


_ALT_CITATION = re.compile(r"\u3010\s*S(\d+)[^\u3011]*\u3011")  # 【S6】 or 【S6†L1-L4】 (gpt-oss style)


_MONEY = re.compile(r"\$(\d[\d,]*(?:\.\d{2})?)")
_HYPHENS = str.maketrans({"\u2010": "-", "\u2011": "-", "\u2012": "-", "\u2212": "-"})
_ZW_CITATION = re.compile(r"\[[\s\u200b-\u200d\u2060\ufeff]*S(\d+)[\s\u200b-\u200d\u2060\ufeff]*\]")
_PSEUDO_CITATION = re.compile(r"\s?(?:\[|\u3010)\s*(?:ACCOUNT|ACTION RESULT|ACTION_RESULT|HISTORY)\s*(?:\]|\u3011)", re.I)


_NUMBER_WORDS = {w: str(i) for i, w in enumerate(
    ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten", "eleven", "twelve", "thirteen", "fourteen", "fifteen", "sixteen", "seventeen", "eighteen", "nineteen", "twenty"])}
_NUMBER_WORD_RE = re.compile(r"\b(" + "|".join(_NUMBER_WORDS) + r")\b", re.I)


def digits_for_check(text: str) -> str:
    """ "five to ten business days" -> "5 to 10 business days", for the grounding judge only.

    Voice answers spell small numbers; the smaller judge model flagged "five to ten" as unsupported because the
    policy says "5–10" (live voice test: a correct answer was withheld).
    """
    return _NUMBER_WORD_RE.sub(lambda m: _NUMBER_WORDS[m.group(1).lower()], text)


def normalize_citations(text: str) -> str:
    """Rewrite model-specific citation styles to the canonical ``[S6]`` the UI renders as chips, and drop
    "citations" of the prompt's own section labels ([ACCOUNT], 【ACCOUNT】), which mean nothing to a customer."""
    # Models often write IDs with typographic hyphens ("TCK‑1001" with U+2011): normalize so IDs match exactly
    # (the ticket-number check, copy/paste, search). En and em dashes are left alone.
    text = text.translate(_HYPHENS)
    text = _ZW_CITATION.sub(lambda m: f"[S{m.group(1)}]", text)  # "[\u200bS4]": invisible characters break the chip
    return _PSEUDO_CITATION.sub("", _ALT_CITATION.sub(lambda m: f"[S{m.group(1)}]", text))


def unsupported_numbers(answer: str, evidence: Iterable[str]) -> list[str]:
    # Citation markers like [S1] are not claims.
    cleaned = re.sub(r"\[S\d+\]", "", normalize_citations(answer))
    allowed: set[str] = set()
    for e in evidence:
        allowed |= numbers_in(e)
    return sorted(n for n in numbers_in(cleaned) - allowed if n not in _TRIVIAL)


def evidence_strings(chunks: list[dict[str, Any]], account: dict[str, Any] | None,
                     action_result: dict[str, Any] | None, user_message: str) -> list[str]:
    out = [c["text"] for c in chunks]
    if account:
        out.append(json.dumps(account, default=str))
    if action_result:
        out.append(json.dumps(action_result, default=str))
    out.append(user_message)
    return out


# Phrases that claim an account action already happened or is happening.
_COMPLETION_CLAIM = re.compile(
    r"\b(i'?m processing|processing (it|the|your)|i'?ve (refunded|issued|processed|cancel+ed|upgraded|added|scheduled|sent)|"
    r"i have (refunded|issued|processed|cancel+ed|upgraded|added|scheduled|sent)|"
    r"(has|have) been (refunded|issued|processed|cancel+ed|upgraded|added|scheduled|sent)|"
    r"is on its way|is being processed|all set|done\b|completed?\b)",
    re.IGNORECASE,
)


def action_consistency_issues(answer: str, action_result: dict[str, Any] | None) -> list[str]:
    """Deterministic check that the reply matches what the action actually did.

    The LLM judge verifies facts against sources; it can't know an action is still
    awaiting confirmation. This rule can: wording must match the action status.
    """
    if not action_result:
        return []
    status = action_result.get("status")
    issues: list[str] = []
    claims_done = bool(_COMPLETION_CLAIM.search(answer))
    if status == "needs_confirmation":
        if claims_done:
            issues.append("says the action is done/underway, but it is awaiting the customer's confirmation")
        if "?" not in answer:
            issues.append("does not ask the customer to confirm")
        # A confirmation question must say what it costs: every amount in the preview must be in the reply
        # (live test: "Shall I add the seats?" with no price). Missing -> the exact preview text is shown instead.
        flat = answer.replace(",", "")
        for amount in _MONEY.findall(str(action_result.get("message", ""))):
            core = amount.replace(",", "").removesuffix(".00")
            if not re.search(rf"(?<![\d.]){re.escape(core)}(?:\.00)?(?![\d])", flat):
                issues.append(f"asks to confirm without stating the amount ${amount}")
    elif status in ("denied", "escalated", "declined", "failed") and claims_done:
        issues.append(f"says the action is done, but its status is {status}")
    return issues
