"""CLI: chunk the policy corpus and upsert it into Qdrant.

    python -m app.rag.ingest            # upsert (idempotent)
    python -m app.rag.ingest --recreate # drop and rebuild the collection
    python -m app.rag.ingest --dry-run  # print chunk stats only
"""

from __future__ import annotations

import argparse
from collections import Counter

from app.config import get_settings
from app.rag.chunking import chunk_corpus
from app.rag.store import PolicyRetriever


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--recreate", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    s = get_settings()

    chunks = chunk_corpus(s.rag_policies_dir, max_tokens=s.rag_chunk_max_tokens, overlap_tokens=s.rag_chunk_overlap_tokens)
    sizes = [c.metadata["token_estimate"] for c in chunks]
    print(f"{len(chunks)} chunks from {len({c.doc_id for c in chunks})} documents; "
          f"tokens min/avg/max = {min(sizes)}/{sum(sizes) // len(sizes)}/{max(sizes)}")
    print("chunks per tier:", dict(Counter(t for c in chunks for t in c.metadata["tiers"])))
    if args.dry_run:
        return
    if s.qdrant_url == ":memory:":
        print("QDRANT_URL is ':memory:' - the API ingests automatically at startup. Set QDRANT_URL to ingest into a server.")
        return
    retriever = PolicyRetriever(s)
    retriever.connect()
    n = retriever.ingest(recreate=args.recreate)
    print(f"Upserted {n} points into '{s.qdrant_collection}' at {s.qdrant_url}")


if __name__ == "__main__":
    main()
