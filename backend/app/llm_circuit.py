"""Circuit breaker for LLM providers that ask us to back off (kept free of LangChain so it's easy to test)."""

from __future__ import annotations

import re
import time
from collections.abc import Callable

_RETRY_IN = re.compile(r"(?:try again|retry) in\s+(?:(\d+)h)?\s*(?:(\d+)m)?\s*(?:([\d.]+)s)?", re.I)


def retry_after_s(exc: Exception) -> float | None:
    """Seconds the provider asks us to wait ("Please try again in 5m26.5s"), if it says."""
    m = _RETRY_IN.search(str(exc))
    if not m or not any(m.groups()):
        return None
    h, mins, secs = (float(g) if g else 0.0 for g in m.groups())
    return h * 3600 + mins * 60 + secs


class CircuitBreaker:
    """Stops calling a model that told us to go away for a while.

    Retrying a per-day quota (or any 429 asking us to wait > 30 s) only adds seconds to every message, so the
    model is skipped until the provider's retry-after passes and calls go straight to the fallback.
    """

    LONG_WAIT_S = 30.0
    MAX_OPEN_S = 3600.0
    DEFAULT_OPEN_S = 300.0

    def __init__(self, clock: Callable[[], float] = time.monotonic) -> None:
        self.clock = clock
        self._open_until: dict[str, float] = {}

    def trip_if_long(self, model: str, exc: Exception) -> bool:
        text = str(exc).lower()
        wait = retry_after_s(exc)
        # Groq: "tokens per day (TPD)". Gemini: quota IDs like "GenerateRequestsPerDayPerProjectPerModel-FreeTier".
        per_day = "per day" in text or "(tpd)" in text or "(rpd)" in text or "perday" in text
        if not per_day and (wait is None or wait < self.LONG_WAIT_S):
            return False
        self._open_until[model] = self.clock() + min(self.MAX_OPEN_S, wait or self.DEFAULT_OPEN_S)
        return True

    def is_open(self, model: str) -> bool:
        until = self._open_until.get(model)
        if until is None:
            return False
        if self.clock() >= until:
            del self._open_until[model]
            return False
        return True

    def status(self) -> dict[str, int]:
        """Models currently skipped, with seconds left (for /api/health)."""
        now = self.clock()
        return {m: int(u - now) for m, u in self._open_until.items() if u > now}
