"""Audio helpers for the voice pipelines: PCM16 <-> WAV, resampling, energy VAD (batch fallback listening)."""

from __future__ import annotations

import base64
import io
import struct
import wave
from dataclasses import dataclass, field

import numpy as np

SAMPLE_RATE = 24000  # browser <-> server audio is always 24 kHz mono PCM16


def b64_to_pcm16(data: str) -> np.ndarray:
    return np.frombuffer(base64.b64decode(data), dtype="<i2")


def pcm16_to_b64(samples: np.ndarray) -> str:
    return base64.b64encode(samples.astype("<i2").tobytes()).decode("ascii")


def pcm16_to_wav(samples: np.ndarray, rate: int = SAMPLE_RATE) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(samples.astype("<i2").tobytes())
    return buf.getvalue()


def wav_to_pcm16(data: bytes, target_rate: int = SAMPLE_RATE) -> np.ndarray:
    """Parse a WAV (tolerating streamed headers with bogus sizes), downmix to mono, resample."""
    if data[:4] != b"RIFF" or data[8:12] != b"WAVE":
        raise ValueError("not a WAV file")
    pos, rate, channels, bits, fmt = 12, None, 1, 16, 1
    pcm = b""
    while pos + 8 <= len(data):
        cid, size = data[pos:pos + 4], struct.unpack("<I", data[pos + 4:pos + 8])[0]
        body_start = pos + 8
        if cid == b"fmt ":
            fmt, channels, rate = struct.unpack("<HHI", data[body_start:body_start + 8])
            bits = struct.unpack("<H", data[body_start + 14:body_start + 16])[0]
        elif cid == b"data":
            end = len(data) if size in (0, 0xFFFFFFFF) or body_start + size > len(data) else body_start + size
            pcm = data[body_start:end]
            break
        pos = body_start + size + (size % 2)
    if rate is None:
        raise ValueError("WAV missing fmt chunk")
    if fmt == 3 and bits == 32:
        samples = np.frombuffer(pcm[: len(pcm) // 4 * 4], dtype="<f4")
        samples = (np.clip(samples, -1, 1) * 32767).astype(np.int16)
    elif bits == 16:
        samples = np.frombuffer(pcm[: len(pcm) // 2 * 2], dtype="<i2")
    else:
        raise ValueError(f"unsupported WAV format: fmt={fmt} bits={bits}")
    if channels > 1:
        samples = samples[: len(samples) // channels * channels].reshape(-1, channels).mean(axis=1).astype(np.int16)
    return resample(samples, rate, target_rate)


def resample(samples: np.ndarray, src_rate: int, dst_rate: int) -> np.ndarray:
    if src_rate == dst_rate or len(samples) == 0:
        return samples.astype(np.int16)
    n_out = int(round(len(samples) * dst_rate / src_rate))
    x_old = np.linspace(0.0, 1.0, num=len(samples), endpoint=False)
    x_new = np.linspace(0.0, 1.0, num=n_out, endpoint=False)
    return np.interp(x_new, x_old, samples.astype(np.float32)).astype(np.int16)


def rms(samples: np.ndarray) -> float:
    if len(samples) == 0:
        return 0.0
    f = samples.astype(np.float32) / 32768.0
    return float(np.sqrt(np.mean(f * f)))


@dataclass
class EnergyVAD:
    """Adaptive energy voice-activity detector working on ~100 ms frames.

    * Tracks the background noise floor while nobody is speaking.
    * Speech starts after ``start_frames`` loud frames in a row; it ends after
      ``end_frames`` quiet frames (about 700 ms), which closes the utterance.
    * While the agent is talking, the start bar is raised (``agent_speaking=True``)
      so leftover echo from the speakers doesn't count as the customer interrupting.
    """

    min_threshold: float = 0.018
    floor_multiplier: float = 3.0
    barge_in_multiplier: float = 2.0  # extra factor while the agent is speaking
    start_frames: int = 2
    barge_in_frames: int = 3
    end_frames: int = 7
    preroll_frames: int = 3
    max_frames: int = 300  # 30 s
    noise_floor: float = 0.006
    speaking: bool = False
    _loud: int = 0
    _quiet: int = 0
    _buffer: list[np.ndarray] = field(default_factory=list)
    _preroll: list[np.ndarray] = field(default_factory=list)

    def threshold(self, agent_speaking: bool) -> float:
        base = max(self.min_threshold, self.noise_floor * self.floor_multiplier)
        return base * (self.barge_in_multiplier if agent_speaking else 1.0)

    def process(self, frame: np.ndarray, agent_speaking: bool = False) -> tuple[str | None, np.ndarray | None]:
        """Feed one frame. Returns (event, utterance): event is "start", "end" or None."""
        level = rms(frame)
        if not self.speaking:
            thr = self.threshold(agent_speaking)
            self._preroll = (self._preroll + [frame])[-self.preroll_frames:]
            if level > thr:
                self._loud += 1
                needed = self.barge_in_frames if agent_speaking else self.start_frames
                if self._loud >= needed:
                    self.speaking, self._quiet = True, 0
                    self._buffer = list(self._preroll)
                    return "start", None
            else:
                self._loud = 0
                self.noise_floor = 0.95 * self.noise_floor + 0.05 * level
            return None, None

        self._buffer.append(frame)
        if level < self.threshold(False) * 0.7:
            self._quiet += 1
        else:
            self._quiet = 0
        if self._quiet >= self.end_frames or len(self._buffer) >= self.max_frames:
            utterance = np.concatenate(self._buffer) if self._buffer else np.zeros(0, dtype=np.int16)
            self.speaking, self._loud, self._quiet, self._buffer = False, 0, 0, []
            return "end", utterance
        return None, None
