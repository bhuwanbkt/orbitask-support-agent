---
doc_id: integrations-guide
title: Integrations Guide and Troubleshooting
category: troubleshooting
tiers: [free, pro, enterprise]
version: "3.1"
effective_date: 2026-05-15
status: current
---

# Integrations Guide and Troubleshooting

## Available integrations

Orbitask connects with chat tools (Slack, Microsoft Teams), code hosting (GitHub, GitLab), file storage (Google Drive, Dropbox), calendars (Google Calendar, Outlook), and automation tools (Zapier).

## Limits by plan

| | Free | Pro | Enterprise |
|---|---|---|---|
| Connected integrations | 2 | Unlimited | Unlimited |
| Outgoing webhooks | — | Up to 25 per workspace | Unlimited |
| Custom apps (private integrations built with the API) | — | — | Yes |
| Admin approval for new integrations | — | — | Optional, under Admin Console > Integrations |

When a Free workspace reaches 2 integrations, a third can only be connected after disconnecting one, or by upgrading to Pro.

## Connecting an integration

1. Go to **Settings > Integrations** and choose the integration.
2. Sign in to the other service and approve the requested permissions.
3. Choose which projects or channels to connect.

Only Owners and Admins can connect workspace-level integrations. Members can connect personal calendar sync.

## Sync timing

- Chat notifications (Slack, Teams) are sent within 1 minute.
- Code hosting updates (GitHub, GitLab) sync within 5 minutes.
- File storage previews refresh within 5 minutes.
- Calendar sync runs every 15 minutes.

Delays longer than these may point to a connection problem or an incident. Check status.orbitask.example.

## Error codes

| Code | Meaning | How to fix |
|---|---|---|
| INT-401 | The connection's access token expired or was revoked. | Go to **Settings > Integrations**, choose the integration, and select **Reconnect**. |
| INT-403 | The connection is missing a required permission. | Reconnect and approve all requested permissions. In Slack, a Slack workspace admin may need to approve the Orbitask app. In GitHub, an organization owner must grant Orbitask access to the organization. |
| INT-404 | The connected channel, repository, or folder was deleted or renamed. | Edit the integration and choose the new channel, repository, or folder. |
| INT-429 | The other service is rate-limiting Orbitask. | No action needed. Orbitask retries automatically for up to 1 hour. |
| INT-500 | An unexpected error at Orbitask. | Wait 15 minutes and try again. If it continues, contact support with the error code and time. |

## Common problems

### Slack or Teams notifications stopped

1. Check that the integration shows **Connected** under **Settings > Integrations**.
2. Check that the Orbitask app is still installed in the Slack or Teams workspace and added to the channel.
3. If the person who connected the integration left the company or lost access, reconnect it with a current admin account.

### GitHub commits don't link to tasks

- Commit messages must include the task key, for example `ORB-1234`.
- Private repositories need the Orbitask GitHub app installed with access to that repository.
- Commits sync within 5 minutes; older commits made before the connection aren't imported.

### Calendar events don't appear

- Calendar sync runs every 15 minutes and only includes tasks with due dates assigned to the user.
- Personal calendar sync is set per user under **Profile > Calendar**.

## Webhooks
<!-- tiers: pro, enterprise -->

- Webhooks send event data to an HTTPS endpoint the customer controls.
- Failed deliveries are retried up to 10 times over 24 hours with increasing delays. After that, the webhook is paused and the Owner is emailed.
- Each delivery is signed so the receiving server can verify it came from Orbitask.
