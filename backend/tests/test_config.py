import pytest

pytest.importorskip("pydantic_settings")

from app.config import PROVIDER_DEFAULTS, Settings  # noqa: E402


def make(**kw) -> Settings:
    # _env_file=None: tests must not read the developer's real .env
    return Settings(_env_file=None, **kw)


def test_blank_models_resolve_to_provider_defaults():
    s = make(llm_provider="openai", voice_provider="gemini")
    assert s.resolved_llm_model == PROVIDER_DEFAULTS["llm"]["openai"]["model"]
    assert s.resolved_voice_model == PROVIDER_DEFAULTS["voice"]["gemini"]["model"]
    assert s.resolved_voice_name == PROVIDER_DEFAULTS["voice"]["gemini"]["name"]


def test_explicit_model_wins():
    s = make(llm_provider="groq", llm_model="qwen/qwen3.6-27b")
    assert s.resolved_llm_model == "qwen/qwen3.6-27b"


def test_one_vendor_key_serves_chat_and_search():
    s = make(openai_api_key="sk-x", deepgram_api_key="d", llm_provider="openai", rag_embeddings_provider="openai",
             llm_fallback_provider="openai")
    assert s.check().ok and not s.check().warnings


def test_missing_key_for_selected_llm_is_an_error():
    r = make(llm_provider="openai", groq_api_key="g").check()
    assert any("LLM_PROVIDER=openai but OPENAI_API_KEY is empty" in e for e in r.errors)


def test_missing_voice_key_is_a_warning_not_an_error():
    r = make(groq_api_key="g", voice_provider="gemini").check()
    assert r.ok
    assert any("VOICE_PROVIDER=gemini but GEMINI_API_KEY is empty" in w for w in r.warnings)


def test_unknown_provider_is_rejected():
    r = make(groq_api_key="g", voice_provider="elevenlabs").check()
    assert any("VOICE_PROVIDER='elevenlabs' is not supported" in e for e in r.errors)


def test_fallback_can_be_disabled():
    s = make(groq_api_key="g", llm_fallback_provider="none")
    assert not s.fallback_enabled and s.resolved_llm_fallback_model is None


def test_same_model_fallback_is_flagged():
    r = make(groq_api_key="g", llm_model="openai/gpt-oss-20b").check()
    assert any("same as the main model" in w for w in r.warnings)


def test_fastembed_needs_no_key():
    assert make(groq_api_key="g", gemini_api_key="x").check().ok


def test_backup_key_warning_only_when_backup_chosen_explicitly():
    assert not any("LLM_BACKUP" in w for w in make(groq_api_key="g").check().warnings)  # default backup: skipped
    s = make(groq_api_key="g", llm_backup_provider="gemini")    # chosen on purpose: say the key is missing
    assert any("GEMINI_API_KEY is empty" in w for w in s.check().warnings)


def test_each_call_can_use_another_voice_provider():
    s = make(groq_api_key="g", gemini_api_key="m", deepgram_api_key="d", voice_name="Kore")
    assert s.voice_provider == "deepgram"                              # the default voice
    assert s.voice_providers_available() == ["deepgram", "gemini"]
    gm = s.for_voice("gemini")  # the picker's Gemini option always pins 3.1 (VOICE_MODEL in .env can't change it)
    assert gm.resolved_voice_model == "gemini-3.1-flash-live-preview" and gm.resolved_voice_name == "Kore"


def test_removed_voice_providers_are_rejected():
    for gone in ("groq", "openai", "xai"):
        assert any(f"VOICE_PROVIDER='{gone}' is not supported" in e for e in make(voice_provider=gone).check().errors)


def test_deepgram_voice_option_needs_its_key():
    assert "deepgram" not in make(groq_api_key="g").voice_providers_available()
    d = make(groq_api_key="g", deepgram_api_key="d").for_voice("deepgram")
    assert (d.resolved_voice_model, d.resolved_voice_stt_model) == ("aura-2-thalia-en", "nova-3")


def test_speech_model_setting_belongs_to_its_provider():
    s = make(gemini_api_key="m", deepgram_api_key="d", voice_provider="gemini", voice_stt_model="whisper-large-v3-turbo")
    assert s.for_voice("deepgram").resolved_voice_stt_model == "nova-3"


def test_picker_option_wins_over_voice_model_in_env():
    s = make(gemini_api_key="m", voice_model="gemini-2.5-flash-native-audio-preview-12-2025")
    assert s.for_voice("gemini").resolved_voice_model == "gemini-3.1-flash-live-preview"
