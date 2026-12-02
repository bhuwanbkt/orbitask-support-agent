"""BM25 keyword retriever over the same chunks as the vector store.

Used as the **fallback** when Qdrant or the embedding service is unavailable
(the drawer shows "retrieval: lexical fallback"), and for offline evals.

Ranking uses BM25, but the reported score is **IDF-weighted term coverage**: the
share of the query's informative vocabulary that the chunk actually contains.
Query terms that never appear in the corpus ("nonprofit", "crypto") get the
maximum IDF, so questions about topics the policies don't cover score low and
trigger escalation. Raw BM25 can't do that, because it only scores the terms it
did find. On the eval questions, covered topics score >= 0.43 and gaps <= 0.36,
hence the default threshold of 0.40.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from collections.abc import Iterable, Sequence
from dataclasses import dataclass

from app.rag.chunking import Chunk

_TOKEN_RE = re.compile(r"[a-z0-9]+")
_STOP = frozenset(
    ["a", "an", "the", "and", "or", "of", "to", "in", "on", "for", "is", "are", "be", "can", "i", "my", "we", "our", "you", "your", "it", "this", "that", "with", "as", "at", "by", "from", "do", "does", "how", "what", "when", "which", "there", "any", "have", "has", "will", "would", "should", "could", "about", "long", "much", "many", "me", "us", "please",
     # Asking-words with no topic of their own. Live test: "What is the pro plan benefit?" opened a ticket because
     # "benefit" isn't in any policy (they say "includes"), and an unseen word weighs heavily in the coverage check.
     "benefit", "benefits", "perk", "perks", "advantage", "advantages", "feature", "features", "include", "includes",
     "included", "including", "offer", "offers", "get", "gets", "tell", "explain", "know", "info", "information",
     "detail", "details", "need", "want"]
)


def tokenize(text: str) -> list[str]:
    return [t for t in _TOKEN_RE.findall(text.lower()) if t not in _STOP]


@dataclass(frozen=True)
class ScoredChunk:
    chunk: Chunk
    score: float


class BM25Retriever:
    def __init__(self, chunks: Sequence[Chunk], k1: float = 1.5, b: float = 0.75) -> None:
        self.chunks = list(chunks)
        self.k1, self.b = k1, b
        self._docs = [Counter(tokenize(c.embed_text)) for c in self.chunks]
        self._lengths = [sum(d.values()) for d in self._docs]
        self._avg = sum(self._lengths) / max(1, len(self._lengths))
        df: Counter[str] = Counter()
        for d in self._docs:
            df.update(d.keys())
        n = len(self._docs)
        self._idf = {t: math.log(1 + (n - f + 0.5) / (f + 0.5)) for t, f in df.items()}
        self._unseen_idf = math.log(1 + (n + 0.5) / 0.5)

    def idf(self, term: str) -> float:
        return self._idf.get(term, self._unseen_idf)

    def coverage(self, terms: set[str], i: int) -> float:
        mass = sum(self.idf(t) for t in terms)
        return sum(self.idf(t) for t in terms if self._docs[i].get(t)) / mass if mass else 0.0

    def _score(self, terms: Iterable[str], i: int) -> float:
        doc, length = self._docs[i], self._lengths[i]
        score = 0.0
        for t in terms:
            tf = doc.get(t)
            if not tf:
                continue
            idf = self._idf.get(t, 0.0)
            score += idf * tf * (self.k1 + 1) / (tf + self.k1 * (1 - self.b + self.b * length / self._avg))
        return score

    def union_coverage(self, query: str, tier: str | None = None, k: int = 3,
                       include_superseded: bool = False) -> float:
        """IDF-weighted share of the query's terms found in ANY of the top-k passages.

        A multi-part question ("refund window, and the SLA, and data export?") is spread over several
        passages, so best-single-passage coverage undersells it; terms no passage contains (e.g.
        "nonprofit") still pull the score down, which keeps gap questions out.
        """
        terms = tokenize(query)
        if not terms:
            return 0.0
        ranked: list[tuple[float, int]] = []
        for i, chunk in enumerate(self.chunks):
            meta = chunk.metadata
            if (tier and tier not in meta["tiers"]) or (not include_superseded and meta["status"] != "current"):
                continue
            s = self._score(terms, i)
            if s > 0:
                ranked.append((s, i))
        ranked.sort(reverse=True)
        top = [i for _, i in ranked[:k]]
        unique = set(terms)
        mass = sum(self.idf(t) for t in unique)
        return sum(self.idf(t) for t in unique if any(self._docs[i].get(t) for i in top)) / mass if mass else 0.0

    def search(self, query: str, tier: str | None = None, k: int = 5,
               include_superseded: bool = False) -> list[ScoredChunk]:
        terms = tokenize(query)
        if not terms:
            return []
        results: list[tuple[float, int]] = []
        for i, chunk in enumerate(self.chunks):
            meta = chunk.metadata
            if tier and tier not in meta["tiers"]:
                continue
            if not include_superseded and meta["status"] != "current":
                continue
            s = self._score(terms, i)
            if s > 0:
                results.append((s, i))
        results.sort(reverse=True)
        unique = set(terms)
        return [ScoredChunk(self.chunks[i], round(self.coverage(unique, i), 4)) for _, i in results[:k]]
