---
doc_id: api-and-rate-limits
title: API Access and Rate Limits
category: developer
tiers: [free, pro, enterprise]
version: "2.0"
effective_date: 2026-03-01
status: current
---

# API Access and Rate Limits

## API access

- The Orbitask REST API (v2) is available on all plans.
- Authenticate with a **personal access token**, created under **Profile > Developer > Tokens**, or with OAuth for apps used by multiple workspaces.
- Tokens have the same permissions as the user who created them. Tokens can be set to expire after 30, 90, or 365 days, or never.
- Enterprise admins can restrict who can create tokens and can revoke any token in the workspace.

## Rate limits

Rate limits apply **per workspace**, across all tokens and apps.

| Plan | Requests per minute | Burst allowance |
|---|---|---|
| Free | 100 | Up to 20 requests per second |
| Pro | 1,000 | Up to 50 requests per second |
| Enterprise | 5,000 | Up to 100 requests per second; higher limits available by contract |

When a limit is exceeded, the API returns HTTP **429 Too Many Requests** with a `Retry-After` header giving the number of seconds to wait. Clients should wait at least that long and then retry with exponential backoff.

Each response includes `X-RateLimit-Limit`, `X-RateLimit-Remaining`, and `X-RateLimit-Reset` headers.

## API v1 deprecation

- API v1 is deprecated and will stop working on **March 31, 2027**.
- v1 requests return a `Deprecation` header. Customers should migrate to v2 before the shutdown date.
- The v1-to-v2 migration guide is in the developer documentation.

## Support for API questions

- Free and Pro: API questions are handled by email support.
- Enterprise: API issues follow the normal SLA priority levels. A complete API outage for the workspace counts as P1.
