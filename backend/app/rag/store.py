"""Vector retrieval over the policy corpus (Qdrant), with a BM25 fallback.

``PolicyRetriever.search`` is the ``fetch_tier_docs`` tool's engine:
* the tier filter is applied **inside** Qdrant (payload index on ``tiers``),
  so an Enterprise chunk can never reach a Pro customer's prompt;
* superseded documents are excluded unless explicitly requested;
* if Qdrant or the embedder fails, it falls back to BM25 and says so, so the
  drawer shows "lexical fallback" and the stricter threshold applies;
* in vector mode, confidence needs two signals to agree: cosine similarity
  >= RAG_MIN_SCORE *and* keyword coverage >= RAG_LEXICAL_MIN_SCORE. The eval
  (evals/datasets/retrieval.jsonl) showed similarity alone can't separate
  off-topic questions (0.61-0.74) from covered ones (0.69-0.93); an off-topic
  question shares the corpus's "billing/plan" vocabulary in meaning but not
  its specific terms ("nonprofit", "bitcoin", "self-host").
"""

from __future__ import annotations

import asyncio
import uuid
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Protocol

from app.config import Settings
from app.rag.chunking import Chunk, _slug, chunk_corpus
from app.rag.lexical import BM25Retriever

_NAMESPACE = uuid.UUID("6f0c5a3e-8a6b-4f5e-9a51-1d2f6c0b7e11")


class Embedder(Protocol):
    dim: int

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]: ...
    def embed_query(self, text: str) -> list[float]: ...


class FastEmbedEmbedder:
    """Local ONNX embeddings (no API key, no per-call cost). Model is downloaded once."""

    def __init__(self, model: str) -> None:
        import os

        from fastembed import TextEmbedding

        # FASTEMBED_CACHE_PATH lets the Docker image ship the model pre-downloaded (no cold-start download).
        self._model = TextEmbedding(model_name=model, cache_dir=os.environ.get("FASTEMBED_CACHE_PATH"))
        self.dim = len(next(iter(self._model.embed(["dimension probe"]))))

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        return [v.tolist() for v in self._model.embed(list(texts))]

    def embed_query(self, text: str) -> list[float]:
        return next(iter(self._model.query_embed(text))).tolist()


class OpenAIEmbedder:
    def __init__(self, model: str, api_key: str) -> None:
        from langchain_openai import OpenAIEmbeddings

        self._emb = OpenAIEmbeddings(model=model, api_key=api_key)  # type: ignore[arg-type]
        self.dim = len(self._emb.embed_query("dimension probe"))

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        return self._emb.embed_documents(list(texts))

    def embed_query(self, text: str) -> list[float]:
        return self._emb.embed_query(text)


def make_embedder(settings: Settings) -> Embedder:
    if settings.rag_embeddings_provider == "openai":
        key = settings.api_key("openai")
        if not key:
            raise RuntimeError("RAG_EMBEDDINGS_PROVIDER=openai requires OPENAI_API_KEY")
        return OpenAIEmbedder(settings.resolved_embeddings_model, key)
    return FastEmbedEmbedder(settings.resolved_embeddings_model)


@dataclass(frozen=True)
class RetrievedChunk:
    chunk_id: str
    doc_id: str
    title: str
    section: str
    text: str
    score: float
    tiers: list[str]
    status: str
    effective_date: str

    def as_dict(self) -> dict[str, Any]:
        return self.__dict__.copy()


@dataclass(frozen=True)
class RetrievalResult:
    chunks: list[RetrievedChunk]
    top_score: float
    threshold: float
    method: str  # "vector" | "lexical_fallback" | "citation"
    confident: bool
    error: str | None = None
    keyword_score: float | None = None  # vector mode: BM25 coverage of the same query (second check)


def _from_chunk(c: Chunk, score: float) -> RetrievedChunk:
    m = c.metadata
    return RetrievedChunk(c.chunk_id, c.doc_id, m["title"], m["section"], c.text, round(score, 4),
                          m["tiers"], m["status"], m["effective_date"])


class PolicyRetriever:
    def __init__(self, settings: Settings, embedder: Embedder | None = None) -> None:
        self.settings = settings
        self.chunks = chunk_corpus(settings.rag_policies_dir, max_tokens=settings.rag_chunk_max_tokens,
                                   overlap_tokens=settings.rag_chunk_overlap_tokens)
        self.by_id = {c.chunk_id: c for c in self.chunks}
        self.lexical = BM25Retriever(self.chunks)
        self.embedder = embedder
        self.client: Any = None
        self.vector_ready = False
        self.simulate_down = False  # failure injection: force the lexical fallback

    # -- setup -------------------------------------------------------------

    def connect(self) -> None:
        from qdrant_client import QdrantClient

        url = self.settings.qdrant_url
        self.client = QdrantClient(":memory:") if url == ":memory:" else QdrantClient(url=url, api_key=self.settings.qdrant_api_key)
        if self.embedder is None:
            self.embedder = make_embedder(self.settings)

    def ingest(self, recreate: bool = False) -> int:
        """Idempotent upsert of every chunk. Point IDs derive from chunk IDs."""
        from qdrant_client import models

        assert self.client is not None and self.embedder is not None
        name = self.settings.qdrant_collection
        exists = self.client.collection_exists(name)
        if exists and recreate:
            self.client.delete_collection(name)
            exists = False
        if not exists:
            self.client.create_collection(name, vectors_config=models.VectorParams(size=self.embedder.dim, distance=models.Distance.COSINE))
            # Payload indexes speed up the tier/status filters on a Qdrant server; the in-process
            # :memory: mode filters without them (and warns if you try), so skip them there.
            if self.settings.qdrant_url != ":memory:":
                for field in ("tiers", "status", "doc_id"):
                    self.client.create_payload_index(name, field_name=field, field_schema=models.PayloadSchemaType.KEYWORD)

        vectors = self.embedder.embed_documents([c.embed_text for c in self.chunks])
        points = [
            models.PointStruct(id=str(uuid.uuid5(_NAMESPACE, c.chunk_id)), vector=v,
                               payload={**c.metadata, "chunk_id": c.chunk_id, "text": c.text})
            for c, v in zip(self.chunks, vectors, strict=True)
        ]
        self.client.upsert(name, points=points, wait=True)
        self.vector_ready = True
        return len(points)

    def attach_existing(self) -> bool:
        """Use an already-ingested collection (production: ingest runs as a separate job)."""
        if self.client is None:
            return False
        name = self.settings.qdrant_collection
        if self.client.collection_exists(name) and self.client.count(name).count >= len(self.chunks):
            self.vector_ready = True
        return self.vector_ready

    # -- search ------------------------------------------------------------

    def _vector_search(self, query: str, tier: str | None, k: int, include_superseded: bool) -> list[RetrievedChunk]:
        from qdrant_client import models

        assert self.client is not None and self.embedder is not None
        must: list[Any] = []
        if tier:
            must.append(models.FieldCondition(key="tiers", match=models.MatchValue(value=tier)))
        if not include_superseded:
            must.append(models.FieldCondition(key="status", match=models.MatchValue(value="current")))
        hits = self.client.query_points(
            self.settings.qdrant_collection,
            query=self.embedder.embed_query(query),
            query_filter=models.Filter(must=must) if must else None,
            limit=k,
            with_payload=True,
        ).points
        out = []
        for h in hits:
            p = h.payload or {}
            out.append(RetrievedChunk(p["chunk_id"], p["doc_id"], p["title"], p["section"], p["text"],
                                      round(float(h.score), 4), p["tiers"], p["status"], p["effective_date"]))
        return out

    async def search(self, query: str, tier: str | None = None, k: int | None = None,
                     include_superseded: bool = False) -> RetrievalResult:
        k = k or self.settings.rag_top_k
        error = None
        if self.vector_ready and not self.simulate_down:
            try:
                chunks = await asyncio.wait_for(
                    asyncio.to_thread(self._vector_search, query, tier, k, include_superseded), timeout=8.0)
                top = chunks[0].score if chunks else 0.0
                thr = self.settings.rag_min_score
                kw = self.keyword_coverage(query, tier, include_superseded)
                confident = top >= thr and kw >= self.settings.rag_lexical_min_score
                return RetrievalResult(chunks, top, thr, "vector", confident, keyword_score=round(kw, 4))
            except Exception as exc:  # noqa: BLE001 - degrade to lexical, never fail the turn
                error = f"{type(exc).__name__}: {exc}"[:300]
        elif self.simulate_down:
            error = "vector store unavailable (simulated)"
        else:
            error = "vector store not ready"
        scored = self.lexical.search(query, tier=tier, k=k, include_superseded=include_superseded)
        chunks = [_from_chunk(s.chunk, s.score) for s in scored]
        top = chunks[0].score if chunks else 0.0
        thr = self.settings.rag_lexical_min_score
        return RetrievalResult(chunks, top, thr, "lexical_fallback", top >= thr, error)

    def keyword_coverage(self, query: str, tier: str | None, include_superseded: bool = False) -> float:
        """Keyword coverage of ``query`` across the top 3 passages (0-1). In-memory and fast, so it runs on
        every vector search. Calibrated with evals/datasets/retrieval.jsonl (covered >= 0.42, gap <= 0.36)."""
        return self.lexical.union_coverage(query, tier=tier, k=3, include_superseded=include_superseded)

    def by_citation(self, citations: Sequence[str], tier: str | None = None) -> list[RetrievedChunk]:
        """Resolve tool citations like ``refund-policy#pro-annual-plans`` to the cited chunks."""
        out: list[RetrievedChunk] = []
        seen: set[str] = set()
        for cite in citations:
            doc_id, _, slug = cite.partition("#")
            for c in self.chunks:
                path = c.metadata["heading_path"]
                if c.doc_id == doc_id and any(_slug(h) == slug for h in path) and c.chunk_id not in seen:
                    if tier and tier not in c.metadata["tiers"]:
                        continue
                    seen.add(c.chunk_id)
                    out.append(_from_chunk(c, 1.0))
        return out
