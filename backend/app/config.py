"""Runtime configuration, read from environment variables (see .env.example).

Naming rules
------------
* ``<VENDOR>_API_KEY``: one secret per vendor (GROQ_API_KEY, GEMINI_API_KEY,
  OPENAI_API_KEY, XAI_API_KEY). These are the names the vendors' own SDKs read,
  and one key is reused by every area that selects that vendor.
* ``<AREA>_PROVIDER``: which vendor an area uses (LLM, LLM_FALLBACK, VOICE, RAG_EMBEDDINGS).
* ``<AREA>_MODEL`` (and ``VOICE_NAME``): optional. Blank means the recommended
  default for the chosen provider, from ``PROVIDER_DEFAULTS`` below. Switching
  provider therefore never requires looking up model names.
* Everything else: ``AREA_SETTING``. Durations end in ``_S``.

``Settings.check()`` validates the combination at startup: unknown providers and
selected providers without a key are reported clearly (and fatal when APP_ENV=prod).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

REPO_ROOT = Path(__file__).resolve().parents[2]

# Which API key each provider needs (None = runs locally, no key).
PROVIDER_KEYS: dict[str, str | None] = {
    "groq": "GROQ_API_KEY",
    "gemini": "GEMINI_API_KEY",
    "openai": "OPENAI_API_KEY",
    "xai": "XAI_API_KEY",
    "deepgram": "DEEPGRAM_API_KEY",
    "fastembed": None,
}

# Voice options the app's picker can choose per call: id -> (provider, model or None for the default).
VOICE_OPTIONS: dict[str, tuple[str, str | None]] = {
    "deepgram": ("deepgram", None),
    "gemini": ("gemini", "gemini-3.1-flash-live-preview"),  # named: VOICE_MODEL in .env mustn't change it
}

# Recommended defaults per area and provider. Model names change; update them here only.
PROVIDER_DEFAULTS: dict[str, dict[str, dict[str, str]]] = {
    "llm": {
        # Groq retired the Llama 3.x models on 2026-08-16; these are its recommended replacements.
        "groq": {"model": "openai/gpt-oss-120b"},
        "openai": {"model": "gpt-4.1-mini"},
        "xai": {"model": "grok-4-fast-non-reasoning"},
    },
    # Smaller/cheaper models with their own rate-limit pools.
    "llm_fallback": {
        "groq": {"model": "openai/gpt-oss-20b"},
        "openai": {"model": "gpt-4.1-nano"},
        "xai": {"model": "grok-3-mini"},
    },
    # A third model from a DIFFERENT provider, with its own free quota, used when both above are unavailable.
    "llm_backup": {
        "gemini": {"model": "gemini-3.1-flash-lite"},  # 2.5 models were retired (404)
        "groq": {"model": "openai/gpt-oss-20b"},
        "openai": {"model": "gpt-4.1-nano"},
        "xai": {"model": "grok-3-mini"},
    },
    "voice": {
        # 3.1 Live heard accented English, names and IDs much better than 2.5 in the live tests.
        "gemini": {"model": "gemini-3.1-flash-live-preview", "name": "Kore"},
        # Deepgram: streaming Nova-3 speech-to-text -> the agent -> Aura-2 voice (app/voice/deepgram_pipeline.py).
        "deepgram": {"model": "aura-2-thalia-en", "name": "thalia", "stt_model": "nova-3"},
    },
    "rag_embeddings": {
        "fastembed": {"model": "BAAI/bge-small-en-v1.5"},
        "openai": {"model": "text-embedding-3-small"},
    },
}


@dataclass
class ConfigReport:
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.errors


class Settings(BaseSettings):
    # One .env at the repo root (next to .env.example), found by absolute path so it works
    # from any working directory. Real environment variables (Cloud Run, CI) take precedence.
    model_config = SettingsConfigDict(env_file=REPO_ROOT / ".env", env_file_encoding="utf-8", extra="ignore")

    # --- APP -------------------------------------------------------------------
    app_env: str = "dev"  # dev | prod. In prod, config errors stop startup and failure injection needs a token
    app_log_level: str = "INFO"
    app_cors_origins: list[str] = ["http://localhost:3000"]
    app_admin_token: str | None = None  # protects /api/admin/faults when set

    # --- <VENDOR>_API_KEY ----------------------------------------------------------
    groq_api_key: str | None = None
    gemini_api_key: str | None = None
    deepgram_api_key: str | None = None  # optional: the Deepgram voice option (Nova-3 + Aura-2)
    openai_api_key: str | None = None
    xai_api_key: str | None = None

    # --- LLM -------------------------------------------------------------------------
    llm_provider: str = "groq"
    llm_model: str | None = None
    llm_fallback_provider: str | None = "groq"  # blank/"none" disables the fallback
    llm_fallback_model: str | None = None
    llm_backup_provider: str | None = "gemini"  # third model, another provider; blank/"none" disables it
    llm_backup_model: str | None = None
    # Simple jobs that start on the smaller (fallback) model to save the main model's daily quota. The main model
    # still answers them if the small one is unavailable. Blank = every job starts on the main model.
    llm_light_purposes: str = "route,grounding_judge"
    llm_timeout_s: float = 20.0
    # Ask Gemini to transcribe the customer's speech in the language chosen in the app. Accepted by the setup, but
    # the native-audio model still transcribed an English speaker's "Maya" in Devanagari in a live test, so the
    # agent does not rely on it (emails are typed or read back, money can be confirmed by button).
    voice_transcription_language: bool = True
    voice_barge_in: Literal["high", "medium", "low"] = "medium"  # how readily talking interrupts Orbi (Gemini)
    # Prompt version pins / sticky canaries, e.g. "answer=v1" or "answer=v1+v2:10%". Blank = latest of each.
    prompt_versions: str = ""
    llm_max_output_tokens: int = 1500
    llm_max_retries: int = 2
    # USD per 1M tokens (input, output), for the drawer's cost estimate. PLACEHOLDERS:
    # confirm against each provider's pricing page before quoting costs (Groq free tier is $0).
    llm_model_prices: dict[str, tuple[float, float]] = Field(default_factory=lambda: {
        "openai/gpt-oss-120b": (0.15, 0.75),
        "openai/gpt-oss-20b": (0.10, 0.50),
        "gpt-4.1-mini": (0.40, 1.60),
        "gpt-4.1-nano": (0.10, 0.40),
        "grok-4-fast-non-reasoning": (0.20, 0.50),
        "gemini-3.1-flash-lite": (0.25, 1.50),
    })

    # --- VOICE -------------------------------------------------------------------------
    voice_provider: str = "deepgram"
    voice_model: str | None = None
    voice_name: str | None = None
    voice_stt_model: str | None = None  # Deepgram's speech-to-text model
    voice_max_minutes_per_session: int = 10

    # --- RAG -----------------------------------------------------------------------------
    rag_embeddings_provider: str = "fastembed"
    rag_embeddings_model: str | None = None
    rag_top_k: int = 5
    rag_min_score: float = 0.55          # cosine threshold for vector search
    rag_lexical_min_score: float = 0.40  # BM25 fallback: IDF-weighted term coverage (see rag/lexical.py)
    rag_chunk_max_tokens: int = 450
    rag_chunk_overlap_tokens: int = 60
    rag_grounding_judge: bool = True     # second LLM pass that checks answer claims against sources
    rag_policies_dir: Path = REPO_ROOT / "data" / "policies"

    # --- QDRANT ----------------------------------------------------------------------------
    qdrant_url: str = ":memory:"  # ":memory:" = in-process for local dev; Qdrant Cloud URL in production
    qdrant_api_key: str | None = None
    qdrant_collection: str = "orbitask_policies"

    # --- REDIS / SESSION ---------------------------------------------------------------------
    redis_url: str | None = None  # unset -> in-memory (single instance only)
    session_ttl_s: int = 6 * 3600
    session_history_turns: int = 12
    session_max_messages: int = 60
    session_max_identity_switches: int = 2  # different accounts one chat may switch to (probing guard)
    rate_limit_per_minute: int = 20  # chat messages / voice connects per client IP (0 = off)
    rate_limit_per_day: int = 300

    # --- ZITADEL (portal sign-in) --------------------------------------------------------------
    zitadel_issuer: str | None = None    # e.g. https://your-instance.zitadel.cloud
    zitadel_audience: str | None = None  # the frontend app's client ID

    # --- CRM (mock data) ---------------------------------------------------------------------------
    crm_data_path: Path = REPO_ROOT / "data" / "mock" / "customers.json"

    # ------------------------------------------------------------------ resolution

    def api_key(self, provider: str | None) -> str | None:
        """The key for a provider, from its <VENDOR>_API_KEY variable."""
        env = PROVIDER_KEYS.get((provider or "").lower())
        return getattr(self, env.lower(), None) if env else None

    @staticmethod
    def _default(area: str, provider: str | None, key: str = "model") -> str | None:
        return PROVIDER_DEFAULTS.get(area, {}).get((provider or "").lower(), {}).get(key)

    def voice_providers_available(self) -> list[str]:
        """Voice providers this server has a key for (the app lets the tester pick one per call)."""
        return [o for o, (p, _) in VOICE_OPTIONS.items() if self.api_key(p)]

    def for_voice(self, option: str) -> Settings:
        """These settings for a voice option from the picker (VOICE_MODEL/VOICE_NAME apply to VOICE_PROVIDER's
        default option only)."""
        provider, model = VOICE_OPTIONS.get(option, (option, None))
        if provider == self.voice_provider.lower() and model is None:
            return self
        # VOICE_STT_MODEL belongs to VOICE_PROVIDER: another provider gets its own default (live test: Deepgram was
        # sent another provider's speech-to-text model and every request failed with 400).
        same = provider == self.voice_provider.lower()
        update: dict = {"voice_provider": provider, "voice_model": model, "voice_name": None,
                        "voice_stt_model": self.voice_stt_model if same else None}
        return self.model_copy(update=update)

    @property
    def backup_enabled(self) -> bool:
        return bool(self.llm_backup_provider) and self.llm_backup_provider.lower() != "none"

    @property
    def resolved_llm_backup_model(self) -> str | None:
        if not self.backup_enabled:
            return None
        return self.llm_backup_model or self._default("llm_backup", self.llm_backup_provider)

    @property
    def light_purposes(self) -> set[str]:
        return {p.strip() for p in self.llm_light_purposes.split(",") if p.strip()}

    @property
    def fallback_enabled(self) -> bool:
        return bool(self.llm_fallback_provider) and self.llm_fallback_provider.lower() != "none"

    @property
    def resolved_llm_model(self) -> str:
        return self.llm_model or self._default("llm", self.llm_provider) or ""

    @property
    def resolved_llm_fallback_model(self) -> str | None:
        if not self.fallback_enabled:
            return None
        return self.llm_fallback_model or self._default("llm_fallback", self.llm_fallback_provider)

    @property
    def resolved_voice_model(self) -> str:
        return self.voice_model or self._default("voice", self.voice_provider) or ""

    @property
    def resolved_voice_name(self) -> str:
        return self.voice_name or self._default("voice", self.voice_provider, "name") or ""

    @property
    def resolved_voice_stt_model(self) -> str:
        return self.voice_stt_model or self._default("voice", self.voice_provider, "stt_model") or ""

    @property
    def resolved_embeddings_model(self) -> str:
        return self.rag_embeddings_model or self._default("rag_embeddings", self.rag_embeddings_provider) or ""

    # ------------------------------------------------------------------ validation

    def check(self) -> ConfigReport:
        """Validate provider choices and their keys. Errors break a feature; warnings degrade one."""
        r = ConfigReport()

        def need(area: str, var: str, provider: str | None, required: bool, effect: str) -> None:
            p = (provider or "").lower()
            if p not in PROVIDER_DEFAULTS[area]:
                r.errors.append(f"{var}={provider!r} is not supported. Use one of: {', '.join(PROVIDER_DEFAULTS[area])}.")
                return
            env = PROVIDER_KEYS[p]
            if env and not self.api_key(p):
                (r.errors if required else r.warnings).append(f"{var}={p} but {env} is empty: {effect}.")

        need("llm", "LLM_PROVIDER", self.llm_provider, True, "chat runs in degraded keyword-only mode")
        if self.fallback_enabled:
            need("llm_fallback", "LLM_FALLBACK_PROVIDER", self.llm_fallback_provider, False, "no backup model")
            if (self.llm_fallback_provider or "").lower() == self.llm_provider.lower() \
                    and self.resolved_llm_fallback_model == self.resolved_llm_model:
                r.warnings.append("LLM fallback model is the same as the main model: no real fallback.")
        if self.backup_enabled and "llm_backup_provider" in self.model_fields_set:
            # The default backup (Gemini) is an optional extra: only warn about its key if it was chosen explicitly.
            need("llm_backup", "LLM_BACKUP_PROVIDER", self.llm_backup_provider, False, "no third backup model")
        need("voice", "VOICE_PROVIDER", self.voice_provider, False, "voice mode is unavailable (chat still works)")
        need("rag_embeddings", "RAG_EMBEDDINGS_PROVIDER", self.rag_embeddings_provider, True,
             "vector search is unavailable (keyword fallback only)")
        try:
            from app.agent.prompts import parse_spec

            parse_spec(self.prompt_versions)
        except Exception as exc:  # noqa: BLE001
            r.errors.append(f"PROMPT_VERSIONS is invalid: {exc}")
        if self.app_env == "prod" and not self.app_admin_token:
            r.warnings.append("APP_ENV=prod without APP_ADMIN_TOKEN: failure injection is disabled.")
        if self.qdrant_url != ":memory:" and not self.qdrant_api_key and "localhost" not in self.qdrant_url:
            r.warnings.append("QDRANT_URL points to a remote server but QDRANT_API_KEY is empty.")
        return r


@lru_cache
def get_settings() -> Settings:
    return Settings()
