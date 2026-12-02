from pathlib import Path

import pytest

from app.rag.chunking import (
    CorpusError,
    approx_token_count,
    chunk_corpus,
    chunk_document,
    load_corpus,
    pack_section,
    parse_document,
    split_sections,
)

CORPUS_DIR = Path(__file__).resolve().parents[2] / "data" / "policies"

SAMPLE = """---
doc_id: sample
title: Sample Policy
category: billing
tiers: [free, pro, enterprise]
version: "1.0"
effective_date: 2026-07-01
status: current
---

# Sample Policy

Intro for everyone.

## Pro section
<!-- tiers: pro -->

Pro-only text.

### Pro subsection

Inherits pro.

## Shared section

Shared text.
"""


def test_parse_frontmatter():
    doc = parse_document(SAMPLE)
    assert doc.doc_id == "sample"
    assert doc.tiers == ("free", "pro", "enterprise")
    assert doc.effective_date.isoformat() == "2026-07-01"
    assert doc.status == "current"


def test_tier_markers_narrow_and_inherit():
    sections = {s.heading_path[-1]: s for s in split_sections(parse_document(SAMPLE))}
    assert sections["Sample Policy"].tiers == ("free", "pro", "enterprise")
    assert sections["Pro section"].tiers == ("pro",)
    assert sections["Pro subsection"].tiers == ("pro",)
    assert sections["Pro subsection"].heading_path == ("Sample Policy", "Pro section", "Pro subsection")
    assert sections["Shared section"].tiers == ("free", "pro", "enterprise")


def test_marker_is_stripped_from_text():
    chunks = chunk_document(parse_document(SAMPLE))
    assert all("<!--" not in c.text for c in chunks)


def test_embed_text_carries_context():
    chunk = next(c for c in chunk_document(parse_document(SAMPLE)) if c.metadata["section"].endswith("Pro section"))
    assert chunk.embed_text.startswith("Document: Sample Policy\nSection: Sample Policy > Pro section")


def test_missing_frontmatter_raises():
    with pytest.raises(CorpusError):
        parse_document("# No frontmatter")


def test_section_tiers_must_be_subset_of_document_tiers():
    bad = SAMPLE.replace("tiers: [free, pro, enterprise]", "tiers: [free]")
    with pytest.raises(CorpusError):
        split_sections(parse_document(bad))


def test_oversized_table_split_keeps_header():
    header = "| Col A | Col B |\n|---|---|"
    rows = "\n".join(f"| row {i} value with some words | another value {i} |" for i in range(60))
    chunks = pack_section(f"{header}\n{rows}", max_tokens=120, overlap_tokens=20)
    assert len(chunks) > 1
    for chunk in chunks:
        assert chunk.startswith("| Col A | Col B |\n|---|---|")
        assert approx_token_count(chunk) <= 120


def test_paragraph_overlap_between_chunks():
    paragraphs = "\n\n".join(f"Paragraph {i} " + "word " * 80 for i in range(6))
    chunks = pack_section(paragraphs, max_tokens=150, overlap_tokens=20)
    assert len(chunks) > 1
    assert chunks[1].startswith("… ")


# --- Real corpus checks -------------------------------------------------------


def test_corpus_loads_and_chunk_ids_are_unique():
    docs = load_corpus(CORPUS_DIR)
    assert len(docs) == 18
    chunks = chunk_corpus(CORPUS_DIR)
    assert len({c.chunk_id for c in chunks}) == len(chunks)


def test_no_chunk_exceeds_budget():
    for chunk in chunk_corpus(CORPUS_DIR, max_tokens=450):
        assert chunk.metadata["token_estimate"] <= 450, chunk.chunk_id


def test_tables_are_never_split_mid_row():
    for chunk in chunk_corpus(CORPUS_DIR):
        for line in chunk.text.splitlines():
            if line.lstrip().startswith("|"):
                assert line.rstrip().endswith("|"), chunk.chunk_id


def test_refund_tiers_are_isolated():
    chunks = [c for c in chunk_corpus(CORPUS_DIR) if c.doc_id == "refund-policy"]
    enterprise = [c for c in chunks if c.metadata["tiers"] == ["enterprise"]]
    pro_annual = [c for c in chunks if "Pro annual plans" in c.metadata["section"]]
    assert enterprise and all("not refundable for convenience" in c.text for c in enterprise)
    assert pro_annual and all(c.metadata["tiers"] == ["pro"] for c in pro_annual)


def test_superseded_doc_is_flagged():
    chunks = [c for c in chunk_corpus(CORPUS_DIR) if c.doc_id == "refund-policy-v2"]
    assert chunks and all(c.metadata["status"] == "superseded" for c in chunks)
    assert all(c.metadata["superseded_by"] == "refund-policy" for c in chunks)


def test_corpus_md_is_not_ingested():
    assert all(c.metadata["source_path"] != "CORPUS.md" for c in chunk_corpus(CORPUS_DIR))


def test_asking_words_do_not_count_as_topics():
    """Live test: "What is the pro plan benefit?" opened a ticket: "benefit" appears in no policy."""
    from app.rag.lexical import tokenize
    assert tokenize("What is the pro plan benefit?") == ["pro", "plan"]
    assert "weather" in tokenize("what's the weather in Paris")             # off-topic words still count
