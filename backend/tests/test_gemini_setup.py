import pytest

pytest.importorskip("langgraph")

from app.voice.gemini_live import setup_message  # noqa: E402


def test_setup_message_shape():
    msg = setup_message("gemini-3.1-flash-live-preview", "Kore", "Be brief.")
    setup = msg["setup"]
    assert setup["model"] == "models/gemini-3.1-flash-live-preview"
    assert setup["generationConfig"]["responseModalities"] == ["AUDIO"]
    assert setup["generationConfig"]["speechConfig"]["voiceConfig"]["prebuiltVoiceConfig"]["voiceName"] == "Kore"
    assert setup["systemInstruction"]["parts"][0]["text"] == "Be brief."
    fn = setup["tools"][0]["functionDeclarations"][0]
    assert fn["name"] == "support_backend" and fn["parameters"]["required"] == ["request"]
    assert "inputAudioTranscription" in setup and "outputAudioTranscription" in setup


def test_model_prefix_not_doubled():
    assert setup_message("models/x", "Kore", "")["setup"]["model"] == "models/x"


def test_transcript_segments_get_a_space():
    from app.voice.gemini_live import spaced
    assert "Let me verify that." + spaced("Let me verify that.", "Thanks, Maya") == "Let me verify that. Thanks, Maya"
    assert spaced("Hel", "lo") == "lo"            # mid-word chunk: untouched
    assert spaced("Done.", " Next") == " Next"    # already spaced
    assert spaced("", "Hi") == "Hi"


def test_setup_declares_end_call_and_nudges_are_text_turns():
    from app.voice.gemini_live import client_text, setup_message
    names = [f["name"] for f in setup_message("m", "Kore", "x")["setup"]["tools"][0]["functionDeclarations"]]
    assert names == ["support_backend", "end_call"]
    msg = client_text("(hello)")
    assert msg["clientContent"]["turnComplete"] is True
    assert msg["clientContent"]["turns"][0]["parts"][0]["text"] == "(hello)"


def test_transcription_language_comes_from_the_setting():
    """Live tests: an English speaker saying "Maya" was transcribed in Devanagari when Gemini guessed."""
    assert setup_message("m", "Kore", "x", "en-US")["setup"]["inputAudioTranscription"] == {"languageCodes": ["en-US"]}
    assert setup_message("m", "Kore", "x")["setup"]["inputAudioTranscription"] == {}


def test_barge_in_is_high_by_default():
    """Live test: with LOW start-of-speech sensitivity, talking over Orbi didn't interrupt it."""
    def aad(m):
        return m["setup"]["realtimeInputConfig"]["automaticActivityDetection"]

    def vad(m):
        return aad(m)["startOfSpeechSensitivity"]
    assert vad(setup_message("m", "Kore", "x")) == "START_SENSITIVITY_HIGH"          # medium (default)
    assert aad(setup_message("m", "Kore", "x"))["prefixPaddingMs"] == 300
    assert "prefixPaddingMs" not in aad(setup_message("m", "Kore", "x", barge_in="high"))
    assert vad(setup_message("m", "Kore", "x", barge_in="low")) == "START_SENSITIVITY_LOW"
