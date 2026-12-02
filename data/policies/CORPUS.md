# Orbitask Support Policy Corpus

> **Fictional company.** Orbitask, Inc. and every policy, price, address and domain in this folder are invented for this demo project. Domains use the reserved `.example` TLD. This file is **not ingested** into the vector DB; it documents the corpus for developers and reviewers.

## Company fact sheet (single source of truth)

Orbitask is a project management and team collaboration SaaS product.

| | Free | Pro | Enterprise |
|---|---|---|---|
| Price | $0 | $12/user/month (monthly) or $120/user/year (annual) | Custom; list from $24/user/month, billed annually |
| Minimum | — | 1 seat | 50 seats, 12-month term |
| Members | Up to 5 | Up to 250 | Unlimited |
| Active projects | 3 | Unlimited | Unlimited |
| Storage | 2 GB per workspace | 20 GB per paid seat, pooled | Unlimited (fair use) |
| Integrations | 2 | Unlimited | Unlimited + custom apps |
| API rate limit | 100 req/min | 1,000 req/min | 5,000 req/min |
| Activity history | 30 days | 1 year | Unlimited |
| Trash retention | 7 days | 30 days | 90 days default (configurable 30–365) |
| Uptime SLA | None | 99.9% | 99.95% |
| Support | Help Center, community, email (best effort, ~3 business days) | Email (1 business day) + live chat (business hours) | 24/7 P1/P2, phone, named CSM |

- Business hours: Monday–Friday, 7:00 a.m.–7:00 p.m. Central Time (CT), excluding US federal holidays.
- Workspace ID format: `WS-` + 6 digits (e.g. `WS-482913`). Invoice number format: `INV-YYYY-NNNNNN`.
- AI support assistant name: **Orbi**.
- Automated refund limit: $500 per account per rolling 30 days (current policy v3).

## Documents

| File | doc_id | Tiers | Status |
|---|---|---|---|
| plans-and-pricing.md | plans-and-pricing | all | current |
| billing-and-payments.md | billing-and-payments | all | current |
| refund-policy.md | refund-policy | all | current (v3.0, effective 2026-07-01) |
| refund-policy-v2.md | refund-policy-v2 | all | **superseded** (v2.0, 2025-01-15 → 2026-06-30) |
| plan-changes-and-seats.md | plan-changes-and-seats | all | current |
| cancellation-and-account-deletion.md | cancellation-and-account-deletion | all | current |
| service-level-agreement.md | service-level-agreement | all | current |
| support-channels-and-escalation.md | support-channels-and-escalation | all | current |
| identity-verification-policy.md | identity-verification-policy | all | current (v2.1, adds signed-in portal verification) |
| enterprise-contract-terms.md | enterprise-contract-terms | enterprise | current |
| data-retention-and-export.md | data-retention-and-export | all | current |
| account-access-and-security.md | account-access-and-security | all | current |
| privacy-and-security-overview.md | privacy-and-security-overview | all | current |
| integrations-guide.md | integrations-guide | all | current |
| api-and-rate-limits.md | api-and-rate-limits | all | current |
| troubleshooting-notifications.md | troubleshooting-notifications | all | current |
| troubleshooting-performance-and-sync.md | troubleshooting-performance-and-sync | all | current |
| faq.md | faq | all | current |

## Conventions for the ingest pipeline

- **YAML frontmatter** on every doc: `doc_id`, `title`, `category`, `tiers`, `version`, `effective_date`, `status`, and optionally `supersedes` / `superseded_by`.
- **Section-level tier markers**: an HTML comment directly under a heading, e.g. `<!-- tiers: pro -->`, narrows that section (and its subsections) to those tiers. A section without a marker inherits the document's `tiers`.
- Chunk on `##` / `###` headings first, then by token length. Keep the heading path (e.g. `Refund Policy > Pro annual plans`) in each chunk's metadata and prepend it to the chunk text before embedding.
- Superseded docs are ingested with `status: superseded`. Retrieval should exclude them by default and include them only when a charge or event pre-dates the newer version's `effective_date`.

## Deliberate edge cases (for evals and the Loom)

1. **Superseded policy.** v2 gave a 30-day full refund on Pro annual plans; v3 gives 14 days. Charges before 2026-07-01 stay under v2.
2. **Tier leakage.** Enterprise refund and SLA terms differ sharply from Pro. Retrieval without a tier filter will return wrong answers.
3. **Contract status gating.** Enterprise accounts in Grace Period can't add seats; Expired accounts lose the P1 response target.
4. **Approval limits.** Refunds over $500, a second refund within 90 days, and any Enterprise refund must go to a human.
5. **Actions that must escalate**: workspace deletion, ownership transfer, account email change, 2FA removal, data subject requests, legal and security reports.

## Deliberate gaps (should trigger low-confidence escalation)

These topics are intentionally **not** covered anywhere in the corpus:

- Nonprofit, education or startup discounts
- Reseller, partner or affiliate programs
- Cryptocurrency or PayPal payments
- Self-hosted or on-premises deployment
- Mobile app offline mode
- Custom contract terms for government or public-sector buyers
