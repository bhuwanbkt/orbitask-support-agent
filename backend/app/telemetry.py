"""Per-turn tracing: steps, LLM calls, tokens, latency and estimated cost.

A ``Trace`` is created for every user turn and passed to every node. Each
record is also pushed to the turn's event emitter, so the observability
drawer updates live while the agent runs.
"""

from __future__ import annotations

import time
import uuid
from collections.abc import Awaitable, Callable
from contextlib import asynccontextmanager
from dataclasses import asdict, dataclass, field
from typing import Any

Emit = Callable[[dict[str, Any]], Awaitable[None]]


async def _noop(_: dict[str, Any]) -> None:
    return None


@dataclass
class LLMCall:
    purpose: str
    model: str
    provider: str
    latency_ms: float
    input_tokens: int
    output_tokens: int
    cost_usd: float
    fallback_used: bool = False
    ttft_ms: float | None = None
    prompt_preview: list[dict[str, str]] = field(default_factory=list)
    error: str | None = None
    prompt_ref: str | None = None  # e.g. "answer@v2#695f0d+answer_chat_rules@v1#aa1606"


@dataclass
class StepRecord:
    id: str
    name: str
    label: str
    status: str
    started_ms: float
    latency_ms: float | None = None
    detail: dict[str, Any] = field(default_factory=dict)


class Trace:
    def __init__(self, session_id: str, emit: Emit | None = None, prices: dict[str, tuple[float, float]] | None = None) -> None:
        self.trace_id = uuid.uuid4().hex[:12]
        self.session_id = session_id
        self.emit = emit or _noop
        self.prices = prices or {}
        self.t0 = time.perf_counter()
        self.steps: list[StepRecord] = []
        self.llm_calls: list[LLMCall] = []
        self.retrieval: dict[str, Any] = {}
        self.ttft_ms: float | None = None

    def elapsed_ms(self) -> float:
        return round((time.perf_counter() - self.t0) * 1000, 1)

    def cost(self, model: str, input_tokens: int, output_tokens: int) -> float:
        p_in, p_out = self.prices.get(model, (0.0, 0.0))
        return round((input_tokens * p_in + output_tokens * p_out) / 1_000_000, 6)

    @asynccontextmanager
    async def step(self, name: str, label: str):  # type: ignore[no-untyped-def]
        rec = StepRecord(id=uuid.uuid4().hex[:8], name=name, label=label, status="running", started_ms=self.elapsed_ms())
        self.steps.append(rec)
        await self.emit({"type": "step", **asdict(rec)})
        start = time.perf_counter()
        try:
            yield rec
        except Exception as exc:
            rec.status = "failed"
            rec.detail.setdefault("error", str(exc)[:300])
            raise
        else:
            if rec.status == "running":
                rec.status = "done"
        finally:
            rec.latency_ms = round((time.perf_counter() - start) * 1000, 1)
            await self.emit({"type": "step", **asdict(rec)})

    async def record_llm(self, call: LLMCall) -> None:
        self.llm_calls.append(call)
        await self.emit({"type": "llm_call", **asdict(call)})

    async def mark_first_token(self) -> None:
        if self.ttft_ms is None:
            self.ttft_ms = self.elapsed_ms()

    def summary(self) -> dict[str, Any]:
        tokens_in = sum(c.input_tokens for c in self.llm_calls)
        tokens_out = sum(c.output_tokens for c in self.llm_calls)
        return {
            "trace_id": self.trace_id,
            "total_ms": self.elapsed_ms(),
            "ttft_ms": self.ttft_ms,
            "input_tokens": tokens_in,
            "output_tokens": tokens_out,
            "cost_usd": round(sum(c.cost_usd for c in self.llm_calls), 6),
            "llm_calls": [asdict(c) for c in self.llm_calls],
            "prompts": sorted({c.prompt_ref for c in self.llm_calls if c.prompt_ref}),
            "steps": [asdict(s) for s in self.steps],
            "retrieval": self.retrieval,
        }
