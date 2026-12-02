"""Heading-aware chunking for the Orbitask policy corpus.

Strategy (see README "Chunking choices"):

1. Parse YAML frontmatter into document-level metadata.
2. Split the body into sections on markdown headings (#, ##, ###), keeping the
   full heading path, e.g. "Refund Policy > Pro annual plans".
3. Read optional ``<!-- tiers: a, b -->`` markers placed directly under a heading.
   A marker narrows that section and its subsections; unmarked sections inherit
   from their parent, and ultimately from the document's ``tiers``.
4. Pack each section's blocks (paragraphs, lists, tables) into chunks of at most
   ``max_tokens``. Blocks are never split mid-way, except oversized tables, which
   are split by rows with the header repeated. Consecutive chunks of the same
   section share ``overlap_tokens`` of trailing text for context.
5. Prepend "Document / Section" context to the text that gets embedded, so a
   chunk like "| 0–14 days | Full refund |" stays meaningful on its own.

The module depends only on PyYAML and the standard library, so ingest can run
anywhere and is fully unit-testable.
"""

from __future__ import annotations

import hashlib
import re
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path
from typing import Any

import yaml

TokenCounter = Callable[[str], int]

VALID_TIERS = frozenset({"free", "pro", "enterprise"})
REQUIRED_FRONTMATTER = ("doc_id", "title", "category", "tiers", "version", "effective_date", "status")

_FRONTMATTER_RE = re.compile(r"\A---\s*\n(.*?)\n---\s*\n", re.DOTALL)
_HEADING_RE = re.compile(r"^(#{1,3})\s+(.+?)\s*$")
_TIER_MARKER_RE = re.compile(r"^<!--\s*tiers:\s*([a-z,\s]+?)\s*-->\s*$")


class CorpusError(ValueError):
    """Raised when a policy document is malformed."""


def approx_token_count(text: str) -> int:
    """Cheap token estimate (~4 characters per token for English prose).

    Good enough for sizing chunks; swap in a real tokenizer via ``token_counter``.
    """
    return max(1, len(text) // 4)


@dataclass(frozen=True)
class PolicyDocument:
    doc_id: str
    title: str
    category: str
    tiers: tuple[str, ...]
    version: str
    effective_date: date
    status: str
    body: str
    source_path: str
    supersedes: str | None = None
    superseded_by: str | None = None


@dataclass(frozen=True)
class Section:
    heading_path: tuple[str, ...]
    tiers: tuple[str, ...]
    body: str


@dataclass(frozen=True)
class Chunk:
    chunk_id: str
    doc_id: str
    text: str
    """Raw chunk text, shown to the LLM and in citations."""
    embed_text: str
    """Text that is embedded: document and section context + ``text``."""
    metadata: dict[str, Any] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Parsing
# ---------------------------------------------------------------------------


def _parse_tiers(raw: Any, where: str) -> tuple[str, ...]:
    if isinstance(raw, str):
        raw = [t.strip() for t in raw.split(",")]
    if not isinstance(raw, (list, tuple)) or not raw:
        raise CorpusError(f"{where}: tiers must be a non-empty list")
    tiers = tuple(str(t).strip().lower() for t in raw if str(t).strip())
    unknown = set(tiers) - VALID_TIERS
    if unknown:
        raise CorpusError(f"{where}: unknown tiers {sorted(unknown)}")
    return tiers


def parse_document(text: str, source_path: str = "<memory>") -> PolicyDocument:
    match = _FRONTMATTER_RE.match(text)
    if not match:
        raise CorpusError(f"{source_path}: missing YAML frontmatter")
    meta = yaml.safe_load(match.group(1)) or {}
    missing = [k for k in REQUIRED_FRONTMATTER if k not in meta]
    if missing:
        raise CorpusError(f"{source_path}: frontmatter missing {missing}")

    eff = meta["effective_date"]
    if isinstance(eff, str):
        eff = date.fromisoformat(eff)
    if not isinstance(eff, date):
        raise CorpusError(f"{source_path}: effective_date must be YYYY-MM-DD")

    status = str(meta["status"])
    if status not in {"current", "superseded"}:
        raise CorpusError(f"{source_path}: status must be 'current' or 'superseded'")

    return PolicyDocument(
        doc_id=str(meta["doc_id"]),
        title=str(meta["title"]),
        category=str(meta["category"]),
        tiers=_parse_tiers(meta["tiers"], source_path),
        version=str(meta["version"]),
        effective_date=eff,
        status=status,
        body=text[match.end():],
        source_path=source_path,
        supersedes=meta.get("supersedes"),
        superseded_by=meta.get("superseded_by"),
    )


def split_sections(doc: PolicyDocument) -> list[Section]:
    """Split a document body into heading-scoped sections.

    Sections with no body text (a heading immediately followed by a subheading)
    are dropped; their heading still appears in descendants' heading paths.
    """
    # Stack entries: (level, title, tiers)
    stack: list[tuple[int, str, tuple[str, ...]]] = []
    sections: list[Section] = []
    buffer: list[str] = []
    expect_marker = False

    def current_tiers() -> tuple[str, ...]:
        return stack[-1][2] if stack else doc.tiers

    def flush() -> None:
        body = "\n".join(buffer).strip()
        buffer.clear()
        if body and stack:
            sections.append(
                Section(
                    heading_path=tuple(title for _, title, _ in stack),
                    tiers=current_tiers(),
                    body=body,
                )
            )

    for line in doc.body.splitlines():
        heading = _HEADING_RE.match(line)
        if heading:
            flush()
            level = len(heading.group(1))
            while stack and stack[-1][0] >= level:
                stack.pop()
            stack.append((level, heading.group(2).strip(), current_tiers()))
            expect_marker = True
            continue

        if expect_marker:
            if not line.strip():
                continue
            marker = _TIER_MARKER_RE.match(line.strip())
            expect_marker = False
            if marker:
                where = f"{doc.source_path} [{stack[-1][1]}]"
                tiers = _parse_tiers(marker.group(1), where)
                outside = set(tiers) - set(doc.tiers)
                if outside:
                    raise CorpusError(f"{where}: section tiers {sorted(outside)} not in document tiers")
                level, title, _ = stack[-1]
                stack[-1] = (level, title, tiers)
                continue

        buffer.append(line)

    flush()
    return sections


# ---------------------------------------------------------------------------
# Chunk packing
# ---------------------------------------------------------------------------


def _split_blocks(body: str) -> list[str]:
    """Split section text into blocks on blank lines, keeping tables and lists whole."""
    blocks: list[str] = []
    current: list[str] = []
    for line in body.splitlines():
        if line.strip():
            current.append(line)
        elif current:
            blocks.append("\n".join(current))
            current = []
    if current:
        blocks.append("\n".join(current))
    return blocks


def _is_table(block: str) -> bool:
    lines = block.splitlines()
    return len(lines) >= 2 and all(line.lstrip().startswith("|") for line in lines)


def _split_table(block: str, max_tokens: int, count: TokenCounter) -> list[str]:
    """Split an oversized table by rows, repeating the header in every piece."""
    lines = block.splitlines()
    header, rows = lines[:2], lines[2:]
    pieces: list[str] = []
    current: list[str] = []
    for row in rows:
        candidate = "\n".join(header + current + [row])
        if current and count(candidate) > max_tokens:
            pieces.append("\n".join(header + current))
            current = []
        current.append(row)
    if current:
        pieces.append("\n".join(header + current))
    return pieces


def _split_long_block(block: str, max_tokens: int, count: TokenCounter) -> list[str]:
    """Last resort for an oversized non-table block: split on sentences/lines."""
    parts = re.split(r"(?<=[.!?])\s+|\n", block)
    pieces: list[str] = []
    current = ""
    for part in parts:
        candidate = f"{current} {part}".strip()
        if current and count(candidate) > max_tokens:
            pieces.append(current)
            current = part
        else:
            current = candidate
    if current:
        pieces.append(current)
    return pieces


def _tail(text: str, tokens: int, count: TokenCounter) -> str:
    """Last ~``tokens`` worth of whole words from ``text`` (used for overlap)."""
    if tokens <= 0:
        return ""
    words = text.split()
    tail: list[str] = []
    for word in reversed(words):
        tail.insert(0, word)
        if count(" ".join(tail)) >= tokens:
            break
    return " ".join(tail)


def pack_section(
    body: str,
    max_tokens: int,
    overlap_tokens: int,
    count: TokenCounter = approx_token_count,
) -> list[str]:
    blocks: list[str] = []
    for block in _split_blocks(body):
        if count(block) <= max_tokens:
            blocks.append(block)
        elif _is_table(block):
            blocks.extend(_split_table(block, max_tokens, count))
        else:
            blocks.extend(_split_long_block(block, max_tokens, count))

    chunks: list[str] = []
    current: list[str] = []
    for block in blocks:
        candidate = "\n\n".join(current + [block])
        if current and count(candidate) > max_tokens:
            chunks.append("\n\n".join(current))
            # Overlap: carry the tail of the previous chunk, unless the next block
            # is a table (tables carry their own header) or overlap would overflow.
            overlap = "" if _is_table(block) else _tail(chunks[-1], overlap_tokens, count)
            current = [f"… {overlap}"] if overlap and count(f"{overlap}\n\n{block}") <= max_tokens else []
        current.append(block)
    if current:
        chunks.append("\n\n".join(current))
    return chunks


def _slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")


def chunk_document(
    doc: PolicyDocument,
    max_tokens: int = 450,
    overlap_tokens: int = 60,
    count: TokenCounter = approx_token_count,
) -> list[Chunk]:
    chunks: list[Chunk] = []
    for section in split_sections(doc):
        # Skip the H1 title itself in the displayed path when there are deeper headings.
        path = section.heading_path
        section_label = " > ".join(path)
        for index, text in enumerate(pack_section(section.body, max_tokens, overlap_tokens, count)):
            chunk_id = f"{doc.doc_id}#{_slug(section_label)}#{index}"
            embed_text = f"Document: {doc.title}\nSection: {section_label}\n\n{text}"
            chunks.append(
                Chunk(
                    chunk_id=chunk_id,
                    doc_id=doc.doc_id,
                    text=text,
                    embed_text=embed_text,
                    metadata={
                        "doc_id": doc.doc_id,
                        "title": doc.title,
                        "category": doc.category,
                        "version": doc.version,
                        "effective_date": doc.effective_date.isoformat(),
                        "status": doc.status,
                        "supersedes": doc.supersedes,
                        "superseded_by": doc.superseded_by,
                        "doc_tiers": list(doc.tiers),
                        "tiers": list(section.tiers),
                        "heading_path": list(path),
                        "section": section_label,
                        "chunk_index": index,
                        "source_path": doc.source_path,
                        "content_hash": hashlib.sha256(embed_text.encode()).hexdigest()[:16],
                        "token_estimate": count(text),
                    },
                )
            )
    return chunks


def load_corpus(
    directory: str | Path,
    exclude: Iterable[str] = ("CORPUS.md", "README.md"),
) -> list[PolicyDocument]:
    directory = Path(directory)
    excluded = set(exclude)
    docs = [
        parse_document(path.read_text(encoding="utf-8"), source_path=path.name)
        for path in sorted(directory.glob("*.md"))
        if path.name not in excluded
    ]
    ids = [d.doc_id for d in docs]
    duplicates = {i for i in ids if ids.count(i) > 1}
    if duplicates:
        raise CorpusError(f"duplicate doc_id(s): {sorted(duplicates)}")
    known = set(ids)
    for d in docs:
        for ref in (d.supersedes, d.superseded_by):
            if ref and ref not in known:
                raise CorpusError(f"{d.source_path}: references unknown doc_id {ref!r}")
    return docs


def chunk_corpus(directory: str | Path, **kwargs: Any) -> list[Chunk]:
    chunks = [c for doc in load_corpus(directory) for c in chunk_document(doc, **kwargs)]
    ids = [c.chunk_id for c in chunks]
    if len(ids) != len(set(ids)):
        raise CorpusError("chunk ids are not unique")
    return chunks
