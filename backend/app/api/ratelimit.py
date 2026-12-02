"""Per-client rate limit for the public demo (protects the LLM quota and budget).

A sliding window per client IP: ``RATE_LIMIT_PER_MINUTE`` and ``RATE_LIMIT_PER_DAY`` (0 disables a
window). The frontend already shows a friendly message on HTTP 429.

In-memory, so each instance counts separately. On Cloud Run with several instances, move the
counters to Redis (INCR + EXPIRE per window) — same interface.
"""

from __future__ import annotations

import time
from collections import deque
from collections.abc import Callable, Mapping

_WINDOWS = (("minute", 60.0), ("day", 86_400.0))


class RateLimiter:
    def __init__(self, per_minute: int, per_day: int, now: Callable[[], float] = time.monotonic) -> None:
        self.limits = {"minute": per_minute, "day": per_day}
        self.now = now
        self._hits: dict[str, deque[float]] = {}

    def allow(self, key: str) -> bool:
        t = self.now()
        hits = self._hits.setdefault(key, deque())
        while hits and t - hits[0] > _WINDOWS[-1][1]:
            hits.popleft()
        for name, span in _WINDOWS:
            limit = self.limits[name]
            if limit and sum(1 for h in hits if t - h <= span) >= limit:
                return False
        hits.append(t)
        if len(self._hits) > 50_000:  # bound memory: drop idle clients
            for k in [k for k, v in self._hits.items() if not v or t - v[-1] > 3600][:10_000]:
                self._hits.pop(k, None)
        return True


def client_key(headers: Mapping[str, str], peer: str | None) -> str:
    """Client IP. Behind Cloud Run / Vercel the first X-Forwarded-For hop is the client."""
    forwarded = headers.get("x-forwarded-for", "")
    return forwarded.split(",")[0].strip() or peer or "unknown"


_limiter: RateLimiter | None = None


def get_limiter(per_minute: int, per_day: int) -> RateLimiter:
    global _limiter
    if _limiter is None or _limiter.limits != {"minute": per_minute, "day": per_day}:
        _limiter = RateLimiter(per_minute, per_day)
    return _limiter
