"""Failure injection for tools, so resilience can be demonstrated on purpose.

Controlled from the UI's "Simulate failures" panel through the API:
* a per-tool failure rate and extra latency, and
* ``force_next(tool, mode)`` to make the next call fail deterministically (for the Loom).
"""

from __future__ import annotations

import asyncio
import random
import threading
from dataclasses import dataclass, field
from enum import Enum


class FaultMode(str, Enum):
    ERROR = "error"      # upstream returns 5xx
    TIMEOUT = "timeout"  # upstream hangs past the tool timeout
    RATE_LIMIT = "rate_limit"


class ToolError(Exception):
    def __init__(self, tool: str, mode: FaultMode | str, message: str, retryable: bool = True) -> None:
        super().__init__(message)
        self.tool = tool
        self.mode = FaultMode(mode) if isinstance(mode, str) else mode
        self.retryable = retryable


@dataclass
class ToolFaultConfig:
    fail_rate: float = 0.0
    extra_latency_ms: int = 0
    mode: FaultMode = FaultMode.ERROR


@dataclass
class FaultInjector:
    configs: dict[str, ToolFaultConfig] = field(default_factory=dict)
    forced: dict[str, list[FaultMode]] = field(default_factory=dict)
    rng: random.Random = field(default_factory=random.Random)
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    def configure(self, tool: str, fail_rate: float = 0.0, extra_latency_ms: int = 0,
                  mode: FaultMode = FaultMode.ERROR) -> None:
        if not 0.0 <= fail_rate <= 1.0:
            raise ValueError("fail_rate must be between 0 and 1")
        with self._lock:
            self.configs[tool] = ToolFaultConfig(fail_rate, max(0, extra_latency_ms), mode)

    def force_next(self, tool: str, mode: FaultMode = FaultMode.ERROR, times: int = 1) -> None:
        with self._lock:
            self.forced.setdefault(tool, []).extend([mode] * times)

    def reset(self) -> None:
        with self._lock:
            self.configs.clear()
            self.forced.clear()

    async def before_call(self, tool: str, timeout_s: float) -> None:
        """Await at the start of every tool call; raises ``ToolError`` when a fault fires."""
        with self._lock:
            queue = self.forced.get(tool)
            forced_mode = queue.pop(0) if queue else None
            cfg = self.configs.get(tool, ToolFaultConfig())
        if cfg.extra_latency_ms:
            await asyncio.sleep(cfg.extra_latency_ms / 1000)
        mode = forced_mode or (cfg.mode if cfg.fail_rate and self.rng.random() < cfg.fail_rate else None)
        if mode is None:
            return
        if mode is FaultMode.TIMEOUT:
            # Simulate a hang; the caller's timeout turns this into a ToolError.
            await asyncio.sleep(timeout_s + 1)
        if mode is FaultMode.RATE_LIMIT:
            raise ToolError(tool, mode, f"{tool}: upstream rate limit (simulated)")
        raise ToolError(tool, mode, f"{tool}: upstream service error (simulated)")

    def snapshot(self) -> dict[str, dict[str, object]]:
        with self._lock:
            return {
                tool: {"fail_rate": c.fail_rate, "extra_latency_ms": c.extra_latency_ms, "mode": c.mode.value,
                       "forced_pending": [m.value for m in self.forced.get(tool, [])]}
                for tool, c in {**{t: ToolFaultConfig() for t in self.forced}, **self.configs}.items()
            }
