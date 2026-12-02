"""Chat model access with timeouts, retries, provider fallback and usage tracking.

Both xAI and OpenAI expose OpenAI-compatible chat APIs, so one LangChain
``ChatOpenAI`` class serves both. The resilience policy for every call:

    primary model: timeout -> retry with backoff (rate limits / 5xx / timeouts)
        -> fallback model (same policy)
            -> backup model from another provider (Gemini by default; same policy)
                -> raise LLMUnavailable, which the agent turns into a graceful message

Simple jobs (routing, the grounding check) start on the smaller fallback model instead, so the main model's daily
free quota goes to writing answers (LLM_LIGHT_PURPOSES). A model over its quota is skipped by the circuit breaker.
"""

from __future__ import annotations

import asyncio
import json
import random
import re
import time
from collections.abc import AsyncIterator, Sequence
from dataclasses import dataclass
from typing import Any

from langchain_core.messages import AIMessage, AIMessageChunk, BaseMessage
from langchain_openai import ChatOpenAI

from app.config import Settings
from app.llm_circuit import CircuitBreaker, retry_after_s  # noqa: F401  (re-exported)
from app.telemetry import LLMCall, Trace

PROVIDER_BASE_URLS = {"groq": "https://api.groq.com/openai/v1", "xai": "https://api.x.ai/v1", "openai": None,
                      "gemini": "https://generativelanguage.googleapis.com/v1beta/openai/"}


class LLMUnavailable(RuntimeError):
    """All configured models failed for this call."""


@dataclass(frozen=True)
class ModelSpec:
    provider: str
    model: str
    api_key: str


def _is_retryable(exc: Exception) -> bool:
    text = f"{type(exc).__name__} {exc}".lower()
    return any(s in text for s in ("timeout", "rate", "429", "500", "502", "503", "504", "overloaded", "connection"))


def _preview(messages: Sequence[BaseMessage]) -> list[dict[str, str]]:
    return [{"role": m.type, "content": str(m.content)[:2000]} for m in messages]


def _usage(msg: AIMessage | AIMessageChunk | None) -> tuple[int, int]:
    meta = getattr(msg, "usage_metadata", None) or {}
    return int(meta.get("input_tokens", 0)), int(meta.get("output_tokens", 0))


def _approx_tokens(messages: Sequence[BaseMessage]) -> int:
    return sum(len(str(m.content)) for m in messages) // 4


class LLMGateway:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.chain: list[ModelSpec] = []
        candidates = [(settings.llm_provider, settings.resolved_llm_model)]
        if settings.fallback_enabled:
            candidates.append((settings.llm_fallback_provider, settings.resolved_llm_fallback_model))
        if settings.backup_enabled:
            candidates.append((settings.llm_backup_provider, settings.resolved_llm_backup_model))
        for provider, model in candidates:
            key = settings.api_key(provider) if provider else None
            if provider and model and key and all(s.model != model for s in self.chain):
                self.chain.append(ModelSpec(provider, model, key))
        # Simulated upstream failures for the demo ("primary_timeout", "primary_rate_limit", "provider_down",
        # "all_down"). provider_down fails every model of the main provider (Groq), so the backup provider answers.
        self.simulate: str | None = None
        self.breaker = CircuitBreaker()

    def order(self, purpose: str) -> list[ModelSpec]:
        """The models to try for a job, in order. Light jobs start on the smaller model (see module docstring)."""
        if purpose in self.settings.light_purposes and len(self.chain) > 1 \
                and self.chain[1].provider == self.chain[0].provider:
            return [self.chain[1], self.chain[0], *self.chain[2:]]
        return list(self.chain)

    def _client(self, spec: ModelSpec, temperature: float, streaming: bool) -> ChatOpenAI:
        extra: dict[str, Any] = {}
        if "gpt-oss" in spec.model:
            # Reasoning models: keep thinking short so answers start fast (routing/support don't need more).
            extra["reasoning_effort"] = "low"
        elif spec.provider == "gemini":
            extra["reasoning_effort"] = "low"  # Gemini 3 can't turn thinking off; keep it short
        return ChatOpenAI(
            **extra,
            model=spec.model,
            api_key=spec.api_key,  # type: ignore[arg-type]
            base_url=PROVIDER_BASE_URLS.get(spec.provider),
            temperature=temperature,
            timeout=self.settings.llm_timeout_s,
            max_retries=0,  # retries are handled here so they can be traced
            streaming=streaming,
            stream_usage=True,
            # Caps runaway output (cost, and voice reading a wall of text). Reasoning models count their
            # thinking against this, so it's generous; an empty answer is caught downstream.
            # `max_tokens` is accepted at runtime (LangChain maps it to the alias max_completion_tokens); its type
            # stubs only list the alias. Kept as max_tokens: every provider here understands it.
            max_tokens=self.settings.llm_max_output_tokens,  # type: ignore[call-arg]
        )

    def _maybe_simulate(self, spec: ModelSpec) -> None:
        primary = bool(self.chain) and spec == self.chain[0]
        same_provider = bool(self.chain) and spec.provider == self.chain[0].provider
        if self.simulate == "all_down" or (self.simulate and self.simulate.startswith("primary") and primary) \
                or (self.simulate == "provider_down" and same_provider):
            kind = "rate limit 429" if "rate" in (self.simulate or "") else "timeout"
            raise TimeoutError(f"simulated upstream {kind}")

    async def _attempts(self, index: int) -> AsyncIterator[int]:
        for attempt in range(self.settings.llm_max_retries + 1):
            if attempt:
                await asyncio.sleep(min(4.0, 0.4 * 2 ** (attempt - 1)) + random.random() * 0.2)
            yield attempt

    async def complete(self, messages: Sequence[BaseMessage], trace: Trace, purpose: str,
                       temperature: float = 0.0, prompt_ref: str | None = None) -> str:
        if not self.chain:
            raise LLMUnavailable("No LLM API key configured (set GROQ_API_KEY, GEMINI_API_KEY, XAI_API_KEY or OPENAI_API_KEY).")
        last_error: Exception | None = None
        for index, spec in enumerate(self.order(purpose)):
            if await self._skip_open(spec, index, trace, purpose, prompt_ref):
                continue
            async for _attempt in self._attempts(index):
                start = time.perf_counter()
                try:
                    self._maybe_simulate(spec)
                    msg = await asyncio.wait_for(
                        self._client(spec, temperature, False).ainvoke(list(messages)),
                        timeout=self.settings.llm_timeout_s,
                    )
                    tin, tout = _usage(msg)
                    tin = tin or _approx_tokens(messages)
                    await trace.record_llm(LLMCall(prompt_ref=prompt_ref, purpose=purpose, model=spec.model, provider=spec.provider,
                                                   latency_ms=round((time.perf_counter() - start) * 1000, 1),
                                                   input_tokens=tin, output_tokens=tout,
                                                   cost_usd=trace.cost(spec.model, tin, tout), fallback_used=spec != self.order(purpose)[0],
                                                   prompt_preview=_preview(messages)))
                    return str(msg.content)
                except Exception as exc:  # noqa: BLE001 - every failure is traced and retried or escalated
                    last_error = exc
                    await trace.record_llm(LLMCall(prompt_ref=prompt_ref, purpose=purpose, model=spec.model, provider=spec.provider,
                                                   latency_ms=round((time.perf_counter() - start) * 1000, 1),
                                                   input_tokens=0, output_tokens=0, cost_usd=0.0,
                                                   fallback_used=spec != self.order(purpose)[0], error=f"{type(exc).__name__}: {exc}"[:300]))
                    if not _is_retryable(exc) or self.breaker.trip_if_long(spec.model, exc):
                        break
        raise LLMUnavailable(str(last_error or "all models are rate-limited right now"))

    async def stream(self, messages: Sequence[BaseMessage], trace: Trace, purpose: str,
                     temperature: float = 0.2, prompt_ref: str | None = None) -> AsyncIterator[str]:
        """Stream tokens. A failure before the first token falls back; after it, the error propagates."""
        if not self.chain:
            raise LLMUnavailable("No LLM API key configured (set GROQ_API_KEY, GEMINI_API_KEY, XAI_API_KEY or OPENAI_API_KEY).")
        last_error: Exception | None = None
        for index, spec in enumerate(self.order(purpose)):
            if await self._skip_open(spec, index, trace, purpose, prompt_ref):
                continue
            async for _attempt in self._attempts(index):
                start = time.perf_counter()
                ttft: float | None = None
                final: AIMessageChunk | None = None
                emitted = False
                try:
                    self._maybe_simulate(spec)
                    stream = self._client(spec, temperature, True).astream(list(messages))
                    iterator = stream.__aiter__()
                    while True:
                        try:
                            chunk = await asyncio.wait_for(iterator.__anext__(), timeout=self.settings.llm_timeout_s)
                        except StopAsyncIteration:
                            break
                        final = chunk if final is None else final + chunk  # type: ignore[assignment]
                        text = str(chunk.content or "")
                        if text:
                            if ttft is None:
                                ttft = round((time.perf_counter() - start) * 1000, 1)
                                await trace.mark_first_token()
                            emitted = True
                            yield text
                    tin, tout = _usage(final)
                    tin = tin or _approx_tokens(messages)
                    tout = tout or (len(str(final.content)) // 4 if final else 0)
                    await trace.record_llm(LLMCall(prompt_ref=prompt_ref, purpose=purpose, model=spec.model, provider=spec.provider,
                                                   latency_ms=round((time.perf_counter() - start) * 1000, 1),
                                                   input_tokens=tin, output_tokens=tout,
                                                   cost_usd=trace.cost(spec.model, tin, tout), fallback_used=spec != self.order(purpose)[0],
                                                   ttft_ms=ttft, prompt_preview=_preview(messages)))
                    return
                except Exception as exc:  # noqa: BLE001
                    last_error = exc
                    await trace.record_llm(LLMCall(prompt_ref=prompt_ref, purpose=purpose, model=spec.model, provider=spec.provider,
                                                   latency_ms=round((time.perf_counter() - start) * 1000, 1),
                                                   input_tokens=0, output_tokens=0, cost_usd=0.0,
                                                   fallback_used=spec != self.order(purpose)[0], error=f"{type(exc).__name__}: {exc}"[:300]))
                    if emitted:
                        raise LLMUnavailable(f"stream interrupted: {exc}") from exc
                    if not _is_retryable(exc) or self.breaker.trip_if_long(spec.model, exc):
                        break
        raise LLMUnavailable(str(last_error or "all models are rate-limited right now"))

    async def _skip_open(self, spec: ModelSpec, index: int, trace: Trace, purpose: str,
                         prompt_ref: str | None) -> bool:
        """Skip a model whose circuit is open; record it so the drawer shows why the fallback answered."""
        if not self.breaker.is_open(spec.model):
            return False
        left = self.breaker.status().get(spec.model, 0)
        await trace.record_llm(LLMCall(prompt_ref=prompt_ref, purpose=purpose, model=spec.model, provider=spec.provider,
                                       latency_ms=0.0, input_tokens=0, output_tokens=0, cost_usd=0.0,
                                       fallback_used=spec != self.order(purpose)[0],
                                       error=f"skipped: provider rate limit, retrying this model in {left}s"))
        return True


_JSON_RE = re.compile(r"\{.*\}", re.DOTALL)


def parse_json_object(text: str) -> dict[str, Any] | None:
    """Pull the first JSON object out of a model reply (tolerates code fences and prose)."""
    match = _JSON_RE.search(text or "")
    if not match:
        return None
    try:
        value = json.loads(match.group(0))
    except json.JSONDecodeError:
        return None
    return value if isinstance(value, dict) else None
