"""Identity changes inside one support session: the standard process.

A session is bound to **one verified person at a time** (an email *and* a workspace).
When a message brings verification details while someone is already verified, exactly
one of these happens, decided here and nowhere else:

=================  =========================================================================
Decision           When / what happens
=================  =========================================================================
SAME_PERSON        Every detail matches the verified person. Nothing changes; we say they're
                   already verified (and refresh the 60-minute window).
IGNORE             Another person's email appears *inside a normal request*
                   ("add tom@acme… as a seat"). That's data for the request, not a
                   re-verification, so the identity stays.
SWITCH             A message that is mainly verification details (or a complete set) names a
                   different person or workspace. We END the current verification *before*
                   checking the new details, whatever the outcome:
                   * we can no longer assume the person typing is the one we verified, so
                     keeping the old identity "until the new one checks out" would let
                     whoever is typing act on the old account;
                   * anything prepared for the old account (an action waiting for "yes", a
                     request waiting on verification, half-collected details) is dropped;
                   * the model stops seeing the earlier conversation, so the new person
                     can't ask "what refund did we just discuss?" and read the old
                     account's details out of the chat history;
                   * the reply says the earlier verification was ended *without naming that
                     account* (the new person may not be entitled to know whose it was);
                   * failed-attempt counters are NOT reset by switching (otherwise switching
                     would be a way to get unlimited guesses).
REFUSE_PORTAL      The session is signed in through the portal (Zitadel). Chat can't override
                   a signed-in identity; they must sign out and sign in as the other account.
LIMIT_REACHED      More than ``SESSION_MAX_IDENTITY_SWITCHES`` different accounts in one chat
                   looks like credential probing. We end the current identity, lock
                   verification for this session (same 30-minute lock as failed attempts),
                   and point to a new chat or a human agent.
=================  =========================================================================

Before anyone is verified, details can arrive over several messages and the newest value of each
wins (a second email replaces the first, and the reply says so). Nothing is revealed about whether
an email or workspace exists until a complete set is checked, and a complete set that doesn't match
counts as a failed attempt, so swapping details before verifying gains nothing.

Every SWITCH / REFUSE_PORTAL / LIMIT_REACHED is written to the server audit log with the
from/to workspace IDs. Those IDs are never put in the trace sent to the browser.
"""

from __future__ import annotations

from collections.abc import Callable
from enum import Enum
from typing import Any


class IdentityDecision(str, Enum):
    NONE = "none"                    # nobody verified yet: normal verification
    SAME_PERSON = "same_person"
    IGNORE = "ignore"
    SWITCH = "switch"
    REFUSE_PORTAL = "refuse_portal"
    LIMIT_REACHED = "limit_reached"


SWITCH_NOTICE = ("That's a different account from the one verified earlier in this chat, so I've ended that "
                 "verification and cleared anything that was waiting on it. ")
PORTAL_NOTICE = ("You're signed in to the portal as {email}. To get help with a different account, sign out and "
                 "sign in with that account.")
LIMIT_NOTICE = ("For security, one chat can only be used to verify a few different accounts. I've ended the "
                "current verification. Please start a new chat for another account, or I can connect you with a "
                "human agent.")


def has_full_set(ids: dict[str, str]) -> bool:
    return bool(ids.get("email") and (ids.get("workspace_id") or ids.get("invoice_number")))


def decide(current: Any | None, ids: dict[str, str], *, intent: str, switches_so_far: int, max_switches: int,
           workspace_of_invoice: Callable[[str], str | None]) -> IdentityDecision:
    """Pure decision function (no side effects), so the whole policy is unit-tested in isolation.

    ``current`` is the verified Identity (or None). ``ids`` are the identifiers in THIS message.
    ``workspace_of_invoice`` maps an invoice number to its workspace ID (None if unknown).
    """
    if current is None:
        return IdentityDecision.NONE
    if not ids:
        return IdentityDecision.SAME_PERSON
    if not (has_full_set(ids) or intent == "provide_verification"):
        return IdentityDecision.IGNORE
    differs = (
        (ids.get("email") and ids["email"].lower() != current.email.lower())
        or (ids.get("workspace_id") and ids["workspace_id"].upper() != current.workspace_id)
        or (ids.get("invoice_number") and workspace_of_invoice(ids["invoice_number"]) != current.workspace_id)
    )
    if not differs:
        return IdentityDecision.SAME_PERSON
    if current.method == "portal_session":
        return IdentityDecision.REFUSE_PORTAL
    if switches_so_far >= max_switches:
        return IdentityDecision.LIMIT_REACHED
    return IdentityDecision.SWITCH
