---
doc_id: troubleshooting-notifications
title: Troubleshooting Notifications
category: troubleshooting
tiers: [free, pro, enterprise]
version: "1.4"
effective_date: 2026-02-01
status: current
---

# Troubleshooting Notifications

Orbitask sends notifications in the app, by email, through mobile push, and through connected chat integrations.

## Not receiving email notifications

1. Check **Profile > Notifications** and confirm email notifications are turned on for the events you want.
2. Check whether **Daily digest** is on. Digest mode sends one summary email each morning instead of individual emails.
3. Check spam and junk folders, and add notifications@orbitask.example to your email allowlist.
4. Ask your IT team whether company email filters are blocking Orbitask. Notification emails are sent from mail.orbitask.example.
5. Confirm your account email address is correct under **Profile > Account**.

## Not receiving mobile push notifications

1. Make sure notifications are allowed for the Orbitask app in your phone's system settings.
2. Check the **Do Not Disturb** schedule under **Profile > Notifications > Schedule**. Push notifications are held during that period.
3. Sign out of the mobile app and sign back in to refresh the device registration.
4. Push notifications are not sent to a device while you're actively using Orbitask on the web, to avoid duplicates.

## Not receiving notifications in Slack or Teams

Chat notifications require a connected integration. See the Integrations Guide, including the INT-401 and INT-403 error codes.

## Admin policies
<!-- tiers: enterprise -->

Enterprise admins can turn off certain notification types for the whole workspace, such as email notifications to external domains. If a setting appears locked, it is controlled by your workspace admin.

## Notifications are delayed

- Email notifications are normally delivered within 2 minutes, and push notifications within 30 seconds.
- If notifications are delayed by more than 15 minutes, check status.orbitask.example for incidents.
- If there's no incident, contact support with an example task link and the time the notification was expected.

## Too many notifications

- Unfollow a task or project to stop receiving its updates.
- Turn on **Daily digest** for email.
- Choose "Mentions and assignments only" under **Profile > Notifications**.
