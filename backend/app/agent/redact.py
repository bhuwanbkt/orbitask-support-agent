"""Remove secrets customers sometimes paste into support chat, before anything stores or sends them.

Card numbers (13-19 digits that pass the Luhn check), US SSNs and "my password is …" are replaced
in the message *before* it reaches the router, the answer model, the session history or the logs.
We never need these: verification uses an email plus a workspace ID or invoice number.

Workspace IDs (6 digits), invoice numbers (INV-YYYY-NNNNNN, 10 digits) and phone numbers are too
short to look like a card, so they pass through untouched.
"""

from __future__ import annotations

import re

_CARD = re.compile(r"(?<![\w-])(?:\d[ -]?){12,18}\d(?![\w-])")
_SSN = re.compile(r"\b\d{3}-\d{2}-\d{4}\b")
# Needs an explicit "is" / ":" / "=" so "reset password please" isn't touched.
_PASSWORD = re.compile(r"\b(password|passcode|passwd|pwd|pin)\b\s*(?:is|:|=)\s*(\S+)", re.I)

NOTICE = ("For your security, I removed the {what} from your message, so it isn't stored or shared. Please never "
          "send card numbers, passwords or government ID numbers here: I'll never ask for them. ")


def _luhn_ok(digits: str) -> bool:
    total, alt = 0, False
    for ch in reversed(digits):
        d = int(ch)
        if alt:
            d = d * 2 - 9 if d > 4 else d * 2
        total += d
        alt = not alt
    return total % 10 == 0


def redact(text: str) -> tuple[str, list[str]]:
    """Return (clean text, kinds removed)."""
    found: list[str] = []

    def card(m: re.Match[str]) -> str:
        digits = re.sub(r"\D", "", m.group(0))
        if 13 <= len(digits) <= 19 and _luhn_ok(digits):
            found.append("card number")
            return "[card number removed]"
        return m.group(0)

    text = _CARD.sub(card, text)
    if _SSN.search(text):
        found.append("Social Security number")
        text = _SSN.sub("[SSN removed]", text)
    if _PASSWORD.search(text):
        found.append("password")
        text = _PASSWORD.sub(lambda m: f"{m.group(1)} [removed]", text)
    return text, list(dict.fromkeys(found))


def notice(kinds: list[str]) -> str:
    return NOTICE.format(what=" and ".join(kinds))
