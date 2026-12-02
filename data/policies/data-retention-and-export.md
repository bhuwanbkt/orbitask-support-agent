---
doc_id: data-retention-and-export
title: Data Retention and Export
category: data
tiers: [free, pro, enterprise]
version: "2.0"
effective_date: 2026-07-01
status: current
---

# Data Retention and Export

## Retention by plan

| Data | Free | Pro | Enterprise |
|---|---|---|---|
| Deleted items in Trash | 7 days | 30 days | 90 days by default; admins can set 30–365 days |
| Activity history | 30 days | 1 year | Unlimited |
| Audit logs | — | — | 1 year by default; up to 7 years with a custom retention policy |
| System backups | 35 days, rolling | 35 days, rolling | 35 days, rolling |

- Items in Trash can be restored by any member with edit access to the project until the retention period ends. After that they are permanently deleted.
- Backups are used for disaster recovery only. Orbitask cannot restore individual items from backups for customers.

## Custom retention and legal hold
<!-- tiers: enterprise -->

- Enterprise admins can create retention policies that automatically delete content after a set period, or keep it for a minimum period.
- **Legal hold** keeps all content for selected users or projects, overriding deletion by users and retention policies, until the hold is released.
- Retention policies and legal holds are managed under **Admin Console > Data Governance**.

## Exporting data

| Export | Free | Pro | Enterprise |
|---|---|---|---|
| Single project export (CSV) | Yes | Yes | Yes |
| Full workspace export (CSV and JSON, including comments and attachments) | — | Yes | Yes |
| Scheduled automatic exports | — | — | Yes |
| Export through the API | Yes, within rate limits | Yes | Yes |

- Full workspace exports are started by an Owner under **Settings > Data > Export workspace**. Large exports can take up to 24 hours; a download link is emailed when ready and expires after 7 days.
- Exports include projects, tasks, comments, attachments, and member lists. They don't include integration credentials or passwords.

## Data after downgrade, cancellation, or contract end

- **Pro to Free downgrade:** No data is deleted. Projects over the Free limit are archived as read-only, and activity history older than 30 days is hidden but retained for 12 months.
- **Workspace deletion:** See Cancellation and Account Deletion for the 30-day restore window and deletion timeline.
- **Enterprise contract end:** Data is available for export for 30 days, then permanently deleted. See Enterprise Contract Terms.

## Data location

Free and Pro data is stored in the United States. Enterprise customers choose US or EU data residency at contract signature. Moving an existing Enterprise workspace between regions requires a migration arranged through the CSM.
