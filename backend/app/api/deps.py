"""Application container: builds every dependency once at startup."""

from __future__ import annotations

import asyncio
import logging
from dataclasses import dataclass
from typing import Any

from app.agent.graph import AgentDeps, build_agent
from app.config import Settings
from app.llm import LLMGateway
from app.rag.store import PolicyRetriever
from app.sessions import make_stores
from app.tools.actions import ActionService
from app.tools.crm import CRM
from app.tools.faults import FaultInjector
from app.tools.identity import IdentityService

log = logging.getLogger("orbitask")


@dataclass
class Container:
    deps: AgentDeps
    graph: Any
    retriever_status: dict[str, Any]


def build_container(settings: Settings) -> Container:
    crm = CRM(settings.crm_data_path)
    session_store, verification_store = make_stores(settings.redis_url, settings.session_ttl_s)
    identity = IdentityService(crm, store=verification_store,
                               notify_owner=lambda ws, reason: log.warning("owner notified: %s %s", ws, reason))
    deps = AgentDeps(
        settings=settings,
        llm=LLMGateway(settings),
        retriever=PolicyRetriever(settings),
        crm=crm,
        identity=identity,
        actions=ActionService(crm),
        faults=FaultInjector(),
        sessions=session_store,
    )
    return Container(deps=deps, graph=build_agent(deps), retriever_status={"state": "starting"})


async def warm_retriever(container: Container) -> None:
    """Connect to Qdrant and ingest (in-memory mode) without blocking startup.

    Until this finishes, retrieval uses the BM25 fallback, so the app is usable
    within a second of a cold start.
    """
    retriever = container.deps.retriever
    status = container.retriever_status

    def work() -> None:
        retriever.connect()
        if container.deps.settings.qdrant_url == ":memory:" or not retriever.attach_existing():
            status["points"] = retriever.ingest()

    try:
        await asyncio.to_thread(work)
        status.update(state="ready", method="vector")
    except Exception as exc:  # noqa: BLE001
        log.exception("vector store unavailable; using lexical fallback")
        status.update(state="degraded", method="lexical_fallback", error=f"{type(exc).__name__}: {exc}"[:300])
