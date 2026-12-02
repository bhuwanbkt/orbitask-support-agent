"""Check that every configured chat model answers: ``uv run python -m app.llm_check`` (from backend/).

Sends one tiny request to each model in the chain (main, fallback, backup) and prints whether it answered, how fast,
or the error. Useful after changing providers or model names, and to see which free quotas are used up today.
"""

from __future__ import annotations

import asyncio
import time

from langchain_core.messages import HumanMessage

from app.config import get_settings
from app.llm import LLMGateway


async def main() -> int:
    gateway = LLMGateway(get_settings())
    if not gateway.chain:
        print("No chat model configured: set GROQ_API_KEY (and GEMINI_API_KEY for the backup).")
        return 1
    failures = 0
    for role, spec in zip(("main", "fallback", "backup"), gateway.chain, strict=False):
        start = time.perf_counter()
        try:
            reply = await asyncio.wait_for(
                gateway._client(spec, 0.0, False).ainvoke([HumanMessage("Reply with just: OK")]), timeout=30)
            text = str(reply.content).strip()[:40]
            print(f"OK    {role:8} {spec.provider}/{spec.model}  {round((time.perf_counter() - start) * 1000)} ms  -> {text!r}")
        except Exception as exc:  # noqa: BLE001 - report every failure
            failures += 1
            print(f"FAIL  {role:8} {spec.provider}/{spec.model}  {type(exc).__name__}: {str(exc)[:200]}")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
