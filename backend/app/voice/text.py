"""Text shaping for speech output."""

from __future__ import annotations

import re

_SENTENCE_RE = re.compile(r"(?<=[.!?])\s+")


def split_for_speech(text: str, max_chars: int = 220) -> list[str]:
    """Sentence chunks small enough for low-latency TTS. Strips markdown and citations."""
    clean = re.sub(r"\[S\d+\]", "", text)
    clean = re.sub(r"[*_`#>]", "", clean)
    clean = re.sub(r"^\s*[-•]\s+", "", clean, flags=re.MULTILINE)
    clean = re.sub(r"\s+", " ", clean).strip()
    chunks: list[str] = []
    for sentence in _SENTENCE_RE.split(clean):
        sentence = sentence.strip()
        if not sentence:
            continue
        while len(sentence) > max_chars:
            cut = sentence.rfind(",", 0, max_chars)
            cut = cut if cut > 40 else max_chars
            chunks.append(sentence[: cut + 1].strip())
            sentence = sentence[cut + 1:].strip()
        if chunks and len(chunks[-1]) + len(sentence) < 80:
            chunks[-1] = f"{chunks[-1]} {sentence}"  # merge very short sentences
        else:
            chunks.append(sentence)
    return chunks
