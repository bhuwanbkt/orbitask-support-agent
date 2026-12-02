---
doc_id: service-level-agreement
title: Service Level Agreement
category: sla
tiers: [free, pro, enterprise]
version: "3.0"
effective_date: 2026-01-01
status: current
---

# Service Level Agreement (SLA)

This SLA describes Orbitask's uptime commitment, service credits, and support response targets. The Free plan is provided "as is" with no uptime commitment or service credits.

## Definitions

- **Monthly Uptime Percentage:** The total minutes in a calendar month, minus minutes of Downtime, divided by the total minutes in that month.
- **Downtime:** A period of more than 5 consecutive minutes during which users cannot log in or load projects, as measured by Orbitask's monitoring and shown on status.orbitask.example.
- **Service Credit:** A percentage of the monthly subscription fee for the affected month, applied to a future invoice.

## Uptime commitments

| Plan | Monthly uptime commitment |
|---|---|
| Free | None |
| Pro | 99.9% |
| Enterprise | 99.95% |

## Service credits

### Pro
<!-- tiers: pro -->

| Monthly Uptime Percentage | Service credit |
|---|---|
| Below 99.9% but at least 99.0% | 10% of the month's fees |
| Below 99.0% | 25% of the month's fees |

For annual Pro plans, the monthly fee is the annual fee divided by 12.

### Enterprise
<!-- tiers: enterprise -->

| Monthly Uptime Percentage | Service credit |
|---|---|
| Below 99.95% but at least 99.9% | 10% of the month's fees |
| Below 99.9% but at least 99.5% | 15% of the month's fees |
| Below 99.5% but at least 99.0% | 25% of the month's fees |
| Below 99.0% | 30% of the month's fees |

Total service credits in any month are capped at 30% of that month's fees.

## Requesting a service credit

- An Owner or Billing Admin must request a credit within **30 days after the end of the affected month**, including the dates and approximate times of the Downtime.
- Credits are applied to the next invoice. They are not paid out as cash, except when the subscription ends with an unused credit balance, in which case the balance is refunded.
- Service credits are the sole and exclusive remedy for failing to meet the uptime commitment.
- The AI assistant can open a service credit request, but credits are reviewed and approved by the billing team.

## Exclusions

Downtime does not include unavailability caused by:

- **Scheduled maintenance**, announced at least 72 hours in advance and performed on Sundays between 1:00 a.m. and 5:00 a.m. CT, up to 4 hours per month. Emergency maintenance without notice counts as Downtime.
- Features labeled beta, preview, or early access.
- Problems with the customer's network, devices, browser, or identity provider.
- Third-party integrations, such as an outage at a connected chat or file-storage service.
- Suspension of the account for non-payment or for violating the Terms of Service.
- Events beyond Orbitask's reasonable control (force majeure).

## Support response targets

### Free
<!-- tiers: free -->

No guaranteed response time. Email support is best effort, with a typical first response in about 3 business days.

### Pro
<!-- tiers: pro -->

| Channel | First response target |
|---|---|
| Email | Within 1 business day |
| Live chat | During business hours (Monday–Friday, 7:00 a.m.–7:00 p.m. CT); typical wait under 10 minutes |

### Enterprise
<!-- tiers: enterprise -->

| Priority | Definition | First response target | Coverage |
|---|---|---|---|
| P1 – Critical | Orbitask is unavailable or unusable for most users | 1 hour | 24/7, phone and email |
| P2 – High | A major feature is broken or severely degraded with no workaround | 4 hours | 24/7 |
| P3 – Normal | A feature is not working as expected and a workaround exists | 1 business day | Business hours |
| P4 – Low | Questions, how-to requests, and feature requests | 2 business days | Business hours |

Response targets measure the time to a first human response, not the time to resolution. The P1 and P2 targets apply only while the Enterprise contract is in Active, Pending Renewal, or Grace Period status.
