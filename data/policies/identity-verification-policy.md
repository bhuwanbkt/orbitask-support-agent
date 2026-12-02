---
doc_id: identity-verification-policy
title: Identity Verification Policy
category: security
tiers: [free, pro, enterprise]
version: "2.1"
effective_date: 2026-11-01
status: current
---

# Identity Verification Policy

Orbitask verifies a customer's identity before discussing account-specific details or taking any action on an account. This protects customers from unauthorized changes.

## When verification is required

Verification is required before:

- Sharing any account-specific information, such as plan, billing history, invoice amounts, contract status, or member lists
- Any account action, such as refunds, cancellations, plan or seat changes, or service credit requests

General questions about Orbitask's policies and features do not require verification.

## Ways to verify

There are two ways a customer can be verified:

1. **Signed in to the Orbitask support portal.** Members who sign in to the support portal with their Orbitask account (including any required two-factor authentication) are **verified automatically** for that session. Their workspace and role are read from their Orbitask account, and they are not asked for additional verification factors.
2. **Verification factors in the conversation.** Customers who are not signed in, such as guest chats, are verified by providing the factors below.

Signing in does not skip role requirements. A signed-in Member still cannot request a refund unless they are an Owner or Billing Admin.

## Verification factors

Customers who are not signed in must provide **both**:

1. The **email address** of their Orbitask user account, and
2. **One** of the following:
   - The **workspace ID**, in the format `WS-` followed by 6 digits (shown under **Settings > General**), or
   - The **invoice number** of the workspace's most recent invoice, in the format `INV-YYYY-NNNNNN`

Free workspaces have no invoices and must use the workspace ID.

## Role requirements for actions

Being verified confirms who the customer is. Actions also require the right role:

| Action | Required role |
|---|---|
| View account status and plan | Any verified member |
| View invoices and billing history | Owner or Billing Admin |
| Refunds, cancellations, plan and seat changes, service credit requests | Owner or Billing Admin |
| Workspace deletion, ownership transfer | Owner only, and handled by a human agent |

If a verified member doesn't have the required role, Orbi explains which role is needed and suggests the member ask their workspace Owner.

## Information Orbitask never requests

Orbitask support, including the AI assistant, will **never** ask for:

- Passwords
- Full credit or debit card numbers or card security codes
- Two-factor authentication codes or backup codes
- Answers to security questions

If someone asking for this information claims to be from Orbitask, the customer should not provide it and should report it to security@orbitask.example.

## Failed verification attempts

- A customer has **3 attempts** to verify in a conversation.
- After 3 failed attempts, assisted actions on that account are locked for **30 minutes**, the Owner is notified by email, and the conversation is handed off to a human agent.
- Orbi does not say which factor was wrong, to avoid helping an unauthorized person guess.

## Session validity

- Verification lasts for the current support session, for up to **60 minutes** of activity.
- A session continues across chat and voice. A customer who verified in chat does not need to verify again after switching to voice in the same session.
- Verification never carries over to a different session or a different account.

## Voice conversations

On voice calls, the same factors apply. Orbi reads back only a masked version of the email address (for example, "j\*\*\*@acme.example") to confirm it heard correctly.

## Changes that need extra verification

Changing a user's account email address, transferring ownership, or removing two-factor authentication always requires additional checks by a human agent, and may include a 24-hour security hold.
