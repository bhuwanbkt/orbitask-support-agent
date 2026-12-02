---
doc_id: account-access-and-security
title: Account Access and Security
category: security
tiers: [free, pro, enterprise]
version: "2.4"
effective_date: 2026-07-01
status: current
---

# Account Access and Security

## Resetting a password

- Use **Forgot password** on the login page. A reset link is sent to the account's email address and expires after **60 minutes**.
- If the email doesn't arrive within 10 minutes, check spam folders and add notifications@orbitask.example to the allowlist.
- The AI assistant can send a password reset link, but only to the email address already on the account. It cannot send a link to a different address or change the account email.

## Workspaces using single sign-on (SSO)
<!-- tiers: enterprise -->

- In Enterprise workspaces with SAML SSO enforced, members sign in through their company identity provider. Orbitask password reset is disabled for these accounts.
- Members who can't sign in through SSO should contact their company IT administrator. Orbitask support cannot bypass SSO.
- Workspace admins can allow a small number of "break-glass" admin accounts to sign in with a password, under **Admin Console > Authentication**.

## Two-factor authentication (2FA)

- 2FA can be turned on under **Profile > Security** using an authenticator app or a hardware security key.
- When 2FA is turned on, the user receives 10 one-time **backup codes**. Each code works once.
- Pro and Enterprise Owners can require 2FA for all members.

### Lost 2FA device

1. Sign in with a backup code, then set up 2FA again on a new device.
2. If no backup codes are available, the user must request 2FA recovery. Recovery is handled by a human agent and requires identity verification and, for non-Owners, approval from a workspace Owner.
3. Approved recovery requests go through a **24-hour security hold** before 2FA is removed. The account's email address is notified when the hold starts.

The AI assistant cannot remove 2FA from an account.

## Account lockout

After **10 failed sign-in attempts**, the account is locked for **15 minutes**. Resetting the password unlocks the account immediately.

## Suspicious activity

- Orbitask emails the user about sign-ins from a new device or location.
- If a user doesn't recognize a sign-in, they should reset their password, review active sessions under **Profile > Security > Sessions**, sign out of all other sessions, and contact support.
- A suspected account compromise is always escalated to the security team, which responds within 4 hours, 24/7.

## Session length

- Web sessions stay signed in for 30 days of activity, unless the user signs out.
- Enterprise admins can set a shorter session length, from 1 hour to 30 days.
