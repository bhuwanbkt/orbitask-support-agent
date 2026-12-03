#!/usr/bin/env python3
"""Migrate .env to the standardized naming scheme.

    python3 scripts/migrate_env.py          # from the repo root

Scheme: <VENDOR>_API_KEY, <AREA>_PROVIDER, optional <AREA>_MODEL (blank = provider default).

* Renames keys from both earlier naming schemes, keeping values.
* Collapses per-provider voice settings (VOICE_GEMINI_MODEL, VOICE_XAI_VOICE, ...) into
  VOICE_MODEL / VOICE_NAME / VOICE_STT_MODEL for the selected VOICE_PROVIDER.
* Blanks model values that equal the provider default (they're automatic now), and models
  that belong to a different provider than the one selected.
* Writes a backup to .env.bak first. Never prints secret values.
"""

from __future__ import annotations

import re
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "backend"))
try:
    from app.config import PROVIDER_DEFAULTS  # type: ignore[import-not-found]
except Exception:  # noqa: BLE001 - backend deps not installed; fall back to a static copy
    PROVIDER_DEFAULTS = {
        "llm": {"groq": {"model": "openai/gpt-oss-120b"}, "openai": {"model": "gpt-4.1-mini"},
                "xai": {"model": "grok-4-fast-non-reasoning"}},
        "llm_fallback": {"groq": {"model": "openai/gpt-oss-20b"}, "openai": {"model": "gpt-4.1-nano"},
                         "xai": {"model": "grok-3-mini"}},
        "voice": {"gemini": {"model": "gemini-2.5-flash-native-audio-preview-12-2025", "name": "Kore"},
                  "openai": {"model": "gpt-realtime-2.1-mini", "name": "alloy"},
                  "xai": {"model": "grok-voice-latest", "name": "Ara"},
                  "groq": {"model": "canopylabs/orpheus-v1-english", "name": "hannah",
                           "stt_model": "whisper-large-v3-turbo"}},
        "rag_embeddings": {"fastembed": {"model": "BAAI/bge-small-en-v1.5"},
                           "openai": {"model": "text-embedding-3-small"}},
    }

SIMPLE = {
    "ENV": "APP_ENV", "LOG_LEVEL": "APP_LOG_LEVEL", "CORS_ORIGINS": "APP_CORS_ORIGINS", "ADMIN_TOKEN": "APP_ADMIN_TOKEN",
    "MODEL_PRICES": "LLM_MODEL_PRICES",
    "MAX_VOICE_MINUTES_PER_SESSION": "VOICE_MAX_MINUTES_PER_SESSION",
    "EMBEDDINGS_PROVIDER": "RAG_EMBEDDINGS_PROVIDER", "EMBEDDINGS_MODEL": "RAG_EMBEDDINGS_MODEL",
    "RETRIEVAL_K": "RAG_TOP_K", "RETRIEVAL_MIN_SCORE": "RAG_MIN_SCORE", "LEXICAL_MIN_SCORE": "RAG_LEXICAL_MIN_SCORE",
    "CHUNK_MAX_TOKENS": "RAG_CHUNK_MAX_TOKENS", "CHUNK_OVERLAP_TOKENS": "RAG_CHUNK_OVERLAP_TOKENS",
    "GROUNDING_JUDGE": "RAG_GROUNDING_JUDGE", "HISTORY_TURNS": "SESSION_HISTORY_TURNS",
    "MAX_MESSAGES_PER_SESSION": "SESSION_MAX_MESSAGES",
}
# Per-provider voice keys from earlier schemes -> (provider, slot)
VOICE_SPECIFIC = {
    "VOICE_GEMINI_MODEL": ("gemini", "model"), "GEMINI_LIVE_MODEL": ("gemini", "model"),
    "VOICE_GEMINI_VOICE": ("gemini", "name"), "GEMINI_VOICE": ("gemini", "name"),
    "VOICE_GROQ_TTS_MODEL": ("groq", "model"), "GROQ_TTS_MODEL": ("groq", "model"),
    "VOICE_GROQ_TTS_VOICE": ("groq", "name"), "GROQ_TTS_VOICE": ("groq", "name"),
    "VOICE_GROQ_STT_MODEL": ("groq", "stt_model"), "GROQ_STT_MODEL": ("groq", "stt_model"),
    "VOICE_XAI_MODEL": ("xai", "model"), "VOICE_XAI_VOICE": ("xai", "name"),
    "VOICE_OPENAI_MODEL": ("openai", "model"), "VOICE_OPENAI_VOICE": ("openai", "name"),
}
SLOT_VAR = {"model": "VOICE_MODEL", "name": "VOICE_NAME", "stt_model": "VOICE_STT_MODEL"}
REMOVED = {"ZITADEL_SERVICE_TOKEN", "ZITADEL_ISSUER", "ZITADEL_AUDIENCE"}
KEY_RE = re.compile(r"^(\s*(?:export\s+)?)([A-Z_][A-Z0-9_]*)\s*=(.*)$")


def clean(raw: str) -> str:
    return raw.split(" #")[0].strip().strip('"').strip("'")


def owner_of(model: str, area: str) -> str | None:
    for provider, d in PROVIDER_DEFAULTS[area].items():
        if model in d.values():
            return provider
    return None


def main() -> int:
    env = Path(".env")
    if not env.exists():
        print("No .env in the current folder. Run this from the repo root.")
        return 1
    lines = env.read_text(encoding="utf-8").splitlines()
    values = {m.group(2): clean(m.group(3)) for ln in lines if (m := KEY_RE.match(ln))}
    voice_provider = (values.get("VOICE_PROVIDER") or "gemini").lower()
    # The very first scheme used VOICE_MODEL / VOICE_NAME for xAI realtime.
    legacy_xai_voice = "VOICE_GEMINI_MODEL" not in values and values.get("VOICE_MODEL", "").startswith("grok-voice")

    shutil.copyfile(env, ".env.bak")
    out: list[str] = []
    seen: set[str] = set()
    notes: list[str] = []
    voice_slots: dict[str, str] = {}

    for line in lines:
        m = KEY_RE.match(line)
        if not m:
            out.append(line)
            continue
        prefix, key, raw = m.groups()
        value = clean(raw)
        if key in REMOVED:
            notes.append(f"removed {key} (no longer used)")
            continue
        if legacy_xai_voice and key in ("VOICE_MODEL", "VOICE_NAME"):
            key = {"VOICE_MODEL": "VOICE_XAI_MODEL", "VOICE_NAME": "VOICE_XAI_VOICE"}[key]
        if key in VOICE_SPECIFIC:
            provider, slot = VOICE_SPECIFIC[key]
            if provider == voice_provider and value and value != PROVIDER_DEFAULTS["voice"][provider].get(slot):
                voice_slots[slot] = value
            notes.append(f"{key} -> " + (f"{SLOT_VAR[slot]}" if provider == voice_provider else "dropped (other provider)"))
            continue
        new = SIMPLE.get(key, key)
        if new != key:
            notes.append(f"{key} -> {new}")
        if new in seen:
            continue
        seen.add(new)
        out.append(f"{prefix}{new}={raw}")

    # Insert collapsed voice settings right after VOICE_PROVIDER.
    voice_lines = [f"{SLOT_VAR[s]}={voice_slots.get(s, '')}" for s in ("model", "name", "stt_model") if SLOT_VAR[s] not in seen]
    if voice_lines:
        idx = next((i for i, ln in enumerate(out) if ln.startswith("VOICE_PROVIDER=")), len(out) - 1)
        out[idx + 1:idx + 1] = voice_lines

    # Blank model values that equal the provider default or belong to another provider.
    checks = [("LLM_MODEL", "llm", values.get("LLM_PROVIDER", "groq")),
              ("LLM_FALLBACK_MODEL", "llm_fallback", values.get("LLM_FALLBACK_PROVIDER", "groq")),
              ("RAG_EMBEDDINGS_MODEL", "rag_embeddings", values.get("RAG_EMBEDDINGS_PROVIDER", "fastembed"))]
    for var, area, provider in checks:
        for i, ln in enumerate(out):
            m = KEY_RE.match(ln)
            if not m or m.group(2) != var:
                continue
            value = clean(m.group(3))
            default = PROVIDER_DEFAULTS[area].get(provider.lower(), {}).get("model")
            other = owner_of(value, area) if value else None
            if value and (value == default or (other and other != provider.lower())):
                why = "provider default, now automatic" if value == default else f"belongs to {other}, not {provider}"
                out[i] = f"{var}="
                notes.append(f"{var}: cleared ({why})")

    env.write_text("\n".join(out).rstrip("\n") + "\n", encoding="utf-8")
    print("Backed up to .env.bak. Changes:")
    for n in notes or ["(none needed)"]:
        print(f"  {n}")

    final = {m.group(2): clean(m.group(3)) for ln in out if (m := KEY_RE.match(ln))}
    print("\nSelected providers and their keys:")
    needed = {"LLM_PROVIDER": final.get("LLM_PROVIDER", "groq"),
              "LLM_FALLBACK_PROVIDER": final.get("LLM_FALLBACK_PROVIDER", "groq") or "none",
              "VOICE_PROVIDER": final.get("VOICE_PROVIDER", "gemini"),
              "RAG_EMBEDDINGS_PROVIDER": final.get("RAG_EMBEDDINGS_PROVIDER", "fastembed")}
    keys = {"groq": "GROQ_API_KEY", "gemini": "GEMINI_API_KEY", "openai": "OPENAI_API_KEY", "xai": "XAI_API_KEY"}
    for var, provider in needed.items():
        env_key = keys.get(provider.lower())
        if provider.lower() == "none":
            print(f"  {var}=none: disabled")
            continue
        status = "no key needed" if not env_key else (f"{env_key} set" if final.get(env_key) else f"{env_key} EMPTY")
        print(f"  {var}={provider}: {status}")
    print("\nNew settings and comments are in .env.example; copy any you want into .env.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
