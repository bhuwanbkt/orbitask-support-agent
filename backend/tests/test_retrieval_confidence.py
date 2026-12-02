"""Vector-mode confidence needs similarity AND keyword coverage.

The retrieval eval showed off-topic questions ("Do you offer nonprofit
discounts?") reach cosine 0.61-0.74, the same band as covered questions, so
the vector score alone can't gate escalation. These tests pin the two-signal
rule without needing Qdrant or the embedding model: the vector search is
stubbed to return a high-similarity hit.
"""

from __future__ import annotations

import asyncio

import pytest

pytest.importorskip("pydantic_settings")

from app.config import Settings  # noqa: E402
from app.rag.store import PolicyRetriever, RetrievedChunk  # noqa: E402


@pytest.fixture(scope="module")
def retriever() -> PolicyRetriever:
    r = PolicyRetriever(Settings(qdrant_url=":memory:"))
    r.vector_ready = True  # skip connect/ingest; _vector_search is stubbed per test
    return r


def _stub_vector(r: PolicyRetriever, score: float) -> None:
    hit = RetrievedChunk("refund-policy#x", "refund-policy", "Refund policy", "Refunds", "text",
                         score, ["pro"], "current", "2026-01-01")
    r._vector_search = lambda *a, **k: [hit]  # type: ignore[method-assign]


def search(r: PolicyRetriever, q: str, tier: str = "pro"):
    return asyncio.run(r.search(q, tier=tier))


def test_gap_question_rejected_despite_high_similarity(retriever):
    _stub_vector(retriever, 0.74)  # the highest gap similarity seen in the eval
    res = search(retriever, "Do you offer nonprofit discounts?")
    assert res.method == "vector"
    assert res.top_score >= retriever.settings.rag_min_score
    assert res.keyword_score is not None and res.keyword_score < retriever.settings.rag_lexical_min_score
    assert not res.confident


def test_covered_question_passes_both_checks(retriever):
    _stub_vector(retriever, 0.80)
    res = search(retriever, "How long do I have to request a refund on an annual Pro plan?")
    assert res.keyword_score is not None and res.keyword_score >= retriever.settings.rag_lexical_min_score
    assert res.confident


def test_low_similarity_still_rejected(retriever):
    _stub_vector(retriever, 0.40)
    res = search(retriever, "How long do I have to request a refund on an annual Pro plan?")
    assert not res.confident
