import numpy as np

from app.voice.audio import SAMPLE_RATE, EnergyVAD, pcm16_to_wav, resample, wav_to_pcm16
from app.voice.text import split_for_speech

FRAME = SAMPLE_RATE // 10  # 100 ms


def tone(seconds: float, amp: float = 0.3, rate: int = SAMPLE_RATE) -> np.ndarray:
    t = np.arange(int(seconds * rate)) / rate
    return (np.sin(2 * np.pi * 220 * t) * amp * 32767).astype(np.int16)


def silence(seconds: float) -> np.ndarray:
    return (np.random.default_rng(0).normal(0, 30, int(seconds * SAMPLE_RATE))).astype(np.int16)


def frames(samples: np.ndarray):
    for i in range(0, len(samples), FRAME):
        yield samples[i:i + FRAME]


def test_wav_roundtrip_and_resample():
    audio = tone(0.5, rate=48000)
    out = wav_to_pcm16(pcm16_to_wav(audio, rate=48000), target_rate=SAMPLE_RATE)
    assert abs(len(out) - SAMPLE_RATE // 2) <= 1


def test_wav_with_streamed_header_size():
    wav = bytearray(pcm16_to_wav(tone(0.2)))
    data_pos = wav.find(b"data")
    wav[data_pos + 4:data_pos + 8] = (0xFFFFFFFF).to_bytes(4, "little")  # streamed WAVs often do this
    assert len(wav_to_pcm16(bytes(wav))) == len(tone(0.2))


def test_resample_identity():
    a = tone(0.1)
    assert np.array_equal(resample(a, SAMPLE_RATE, SAMPLE_RATE), a)


def test_vad_detects_one_utterance():
    vad = EnergyVAD()
    events = []
    for f in frames(np.concatenate([silence(1.0), tone(1.2), silence(1.0)])):
        event, utt = vad.process(f)
        if event:
            events.append((event, None if utt is None else len(utt)))
    assert [e for e, _ in events] == ["start", "end"]
    assert events[1][1] >= SAMPLE_RATE * 1.2  # includes pre-roll and the speech


def test_vad_ignores_noise():
    vad = EnergyVAD()
    assert all(vad.process(f)[0] is None for f in frames(silence(3.0)))


def test_vad_barge_in_needs_louder_and_longer_speech():
    quiet_voice = tone(0.25, amp=0.03)  # echo-level audio while the agent talks
    vad = EnergyVAD()
    for f in frames(silence(1.0)):
        vad.process(f)
    assert all(vad.process(f, agent_speaking=True)[0] is None for f in frames(quiet_voice))


def test_split_for_speech_strips_markup_and_chunks():
    text = "You can get a **full refund** within 14 days [S1]. After that:\n- prorated up to 60 days [S2]\nNeed anything else?"
    chunks = split_for_speech(text)
    joined = " ".join(chunks)
    assert "[S1]" not in joined and "**" not in joined
    assert "14 days" in joined and all(len(c) <= 220 for c in chunks)
