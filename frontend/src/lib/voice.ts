import { WS_URL } from "./api";
import type { AgentEvent, VoiceTurn, VoiceUsage } from "./types";

/**
 * Browser side of the voice relay.
 *
 * Mic -> AudioWorklet (24 kHz mono) -> PCM16 -> base64 -> WebSocket -> backend (Deepgram or Gemini Live).
 * Reply audio -> PCM16 -> scheduled AudioBufferSources (gapless playback); if the server's text-to-speech is
 * unavailable it sends `speak_text` and the browser's own voice reads it.
 *
 * Barge-in: when the server signals `interrupt` (the provider's VAD heard the
 * customer), playback stops immediately, the queue is flushed, and we report
 * how many milliseconds of the assistant's reply were actually heard, so the
 * server can truncate the model's memory of that reply.
 */

const SAMPLE_RATE = 24000;
const CHUNK_SAMPLES = 2400; // 100 ms per upload

export type VoiceStatus = "idle" | "connecting" | "listening" | "agent_speaking" | "thinking" | "error";

export interface VoiceCallbacks {
  onStatus: (status: VoiceStatus, detail?: string) => void;
  onUserTranscript: (text: string) => void;
  onAgentTranscriptDelta: (text: string, itemId?: string) => void;
  onAgentTranscriptDone: (text: string, itemId?: string, voice?: VoiceTurn) => void;
  /** Gemini token usage and call time so far (for the drawer). */
  onVoiceUsage?: (usage: VoiceUsage) => void;
  onInterrupted: () => void;
  onToolStart: (request: string) => void;
  onToolDone: () => void;
  onAgentEvent: (event: AgentEvent) => void;
  onError: (message: string, fallbackToChat: boolean) => void;
  /** The server ended the call (goodbye, silence, time limit); playback finishes first. */
  onEnded?: (message: string | null, reason: string) => void;
  /** Short notices during the call ("About 30 seconds of voice time left"). */
  onNotice?: (message: string) => void;
  /** The provider is closing the connection; reconnect once (the session lives on the server). */
  onReconnect?: () => void;
}

function floatToPcm16Base64(samples: Float32Array): string {
  const buf = new ArrayBuffer(samples.length * 2);
  const view = new DataView(buf);
  for (let i = 0; i < samples.length; i++) {
    const s = Math.max(-1, Math.min(1, samples[i]));
    view.setInt16(i * 2, s < 0 ? s * 0x8000 : s * 0x7fff, true);
  }
  const bytes = new Uint8Array(buf);
  let binary = "";
  for (let i = 0; i < bytes.length; i += 0x8000) {
    binary += String.fromCharCode(...bytes.subarray(i, i + 0x8000));
  }
  return btoa(binary);
}

function pcm16Base64ToFloat(b64: string): Float32Array<ArrayBuffer> {
  const binary = atob(b64);
  const bytes = new Uint8Array(binary.length);
  for (let i = 0; i < binary.length; i++) bytes[i] = binary.charCodeAt(i);
  const view = new DataView(bytes.buffer);
  const out = new Float32Array(bytes.length / 2);
  for (let i = 0; i < out.length; i++) out[i] = view.getInt16(i * 2, true) / 0x8000;
  return out;
}

export class VoiceClient {
  private ws: WebSocket | null = null;
  private ctx: AudioContext | null = null;
  private stream: MediaStream | null = null;
  private worklet: AudioWorkletNode | null = null;
  private pending: Float32Array[] = [];
  private pendingLen = 0;
  private nextPlayTime = 0;
  private sources = new Set<AudioBufferSourceNode>();
  private currentItem: { id: string; startedAt: number; scheduledMs: number } | null = null;
  private outputGain: GainNode | null = null;
  private lastActivity = 0;
  micAnalyser: AnalyserNode | null = null;
  outAnalyser: AnalyserNode | null = null;

  constructor(
    private sessionId: string,
    private cb: VoiceCallbacks,
    private token?: string | null,
    private language: string = "en",
    private provider: string | null = null,
  ) {}

  async start(): Promise<void> {
    this.cb.onStatus("connecting");
    this.stream = await navigator.mediaDevices.getUserMedia({
      audio: { echoCancellation: true, noiseSuppression: true, autoGainControl: true, channelCount: 1 },
    });
    this.ctx = new AudioContext({ sampleRate: SAMPLE_RATE });
    await this.ctx.audioWorklet.addModule("/pcm-recorder-worklet.js");

    const mic = this.ctx.createMediaStreamSource(this.stream);
    this.micAnalyser = this.ctx.createAnalyser();
    this.micAnalyser.fftSize = 1024;
    mic.connect(this.micAnalyser);

    this.worklet = new AudioWorkletNode(this.ctx, "pcm-recorder");
    mic.connect(this.worklet);
    this.worklet.port.onmessage = (e: MessageEvent<Float32Array>) => this.onMicFrame(e.data);

    this.outputGain = this.ctx.createGain();
    this.outAnalyser = this.ctx.createAnalyser();
    this.outAnalyser.fftSize = 1024;
    this.outputGain.connect(this.outAnalyser);
    this.outAnalyser.connect(this.ctx.destination);

    await new Promise<void>((resolve, reject) => {
      const ws = new WebSocket(`${WS_URL}/api/voice/${this.sessionId}`);
      this.ws = ws;
      ws.onopen = () => {
        ws.send(JSON.stringify({
          type: "start",
          token: this.token ?? undefined,
          language: this.language,
          provider: this.provider ?? undefined,
        }));
      };
      ws.onmessage = (e) => {
        const msg = JSON.parse(e.data as string);
        if (msg.type === "ready") resolve();
        this.onServerMessage(msg);
      };
      ws.onerror = () => reject(new Error("Voice connection failed"));
      ws.onclose = () => {
        if (this.ending) return; // let the goodbye finish playing; drainThenStop() cleans up
        this.cb.onStatus("idle");
        this.cleanupAudio();
      };
    });
    this.cb.onStatus("listening");
  }

  private onMicFrame(frame: Float32Array) {
    if (!this.ws || this.ws.readyState !== WebSocket.OPEN) return;
    // The browser's built-in voice (used when the provider's text-to-speech is out of quota) isn't removed by the
    // mic's echo cancellation, and the server can't tell when it finishes: live test, the mic picked it up as the
    // customer. While it speaks, the mic is muted (no interrupting in this fallback, but no echo turns either).
    if (typeof window !== "undefined" && window.speechSynthesis?.speaking) {
      this.pending = [];
      this.pendingLen = 0;
      return;
    }
    this.pending.push(frame);
    this.pendingLen += frame.length;
    if (this.pendingLen < CHUNK_SAMPLES) return;
    const merged = new Float32Array(this.pendingLen);
    let offset = 0;
    for (const f of this.pending) {
      merged.set(f, offset);
      offset += f.length;
    }
    this.pending = [];
    this.pendingLen = 0;
    this.ws.send(JSON.stringify({ type: "audio", data: floatToPcm16Base64(merged) }));
  }

  private onServerMessage(msg: Record<string, any>) {
    switch (msg.type) {
      case "audio":
        this.playChunk(msg.data as string, msg.item_id as string | undefined);
        break;
      case "interrupt":
        this.handleInterrupt();
        break;
      case "speak_text":
        this.speakWithBrowser(msg.text as string);
        break;
      case "user_transcript":
        if (msg.text) this.cb.onUserTranscript(msg.text);
        break;
      case "agent_transcript_delta":
        this.cb.onAgentTranscriptDelta(msg.text, msg.item_id);
        break;
      case "agent_transcript_done":
        this.cb.onAgentTranscriptDone(msg.text, msg.item_id, msg.voice as VoiceTurn | undefined);
        break;
      case "voice_usage":
        this.cb.onVoiceUsage?.(msg as unknown as VoiceUsage);
        break;
      case "tool_start":
        this.cb.onStatus("thinking");
        this.cb.onToolStart(msg.request ?? "");
        break;
      case "tool_done":
        this.cb.onToolDone();
        break;
      case "agent_event":
        this.cb.onAgentEvent(msg.event as AgentEvent);
        break;
      case "error":
        this.cb.onError(msg.message ?? "Voice error", msg.fallback === "chat");
        break;
      case "closed":
        this.cb.onStatus("idle");
        break;
      case "end":
        this.ending = true;
        this.worklet?.disconnect(); // stop sending mic audio right away
        this.cb.onEnded?.(msg.message ?? null, msg.reason ?? "ended");
        this.drainThenStop();
        break;
      case "notice":
        if (msg.message) this.cb.onNotice?.(msg.message);
        break;
      case "reconnect":
        this.cb.onReconnect?.();
        break;
    }
  }

  private playChunk(b64: string, itemId?: string) {
    if (!this.ctx || !this.outputGain || !b64) return;
    const samples = pcm16Base64ToFloat(b64);
    const buffer = this.ctx.createBuffer(1, samples.length, SAMPLE_RATE);
    buffer.copyToChannel(samples, 0);
    const src = this.ctx.createBufferSource();
    src.buffer = buffer;
    src.connect(this.outputGain);
    const startAt = Math.max(this.ctx.currentTime + 0.02, this.nextPlayTime);
    src.start(startAt);
    this.nextPlayTime = startAt + buffer.duration;
    if (itemId && (!this.currentItem || this.currentItem.id !== itemId)) {
      this.currentItem = { id: itemId, startedAt: startAt, scheduledMs: 0 };
    }
    if (this.currentItem) this.currentItem.scheduledMs += buffer.duration * 1000;
    this.sources.add(src);
    this.cb.onStatus("agent_speaking");
    src.onended = () => {
      this.sources.delete(src);
      if (this.sources.size === 0) this.cb.onStatus("listening");
    };
  }

  /** Free fallback when server-side TTS is rate-limited: the browser's built-in speech synthesis. */
  private speakWithBrowser(text: string) {
    if (typeof window === "undefined" || !("speechSynthesis" in window) || !text) return;
    const utterance = new SpeechSynthesisUtterance(text);
    utterance.rate = 1.05;
    const voices = window.speechSynthesis.getVoices();
    const preferred = voices.find((v) => v.lang.startsWith("en") && /natural|samantha|google us english|aria|jenny/i.test(v.name))
      ?? voices.find((v) => v.lang.startsWith("en"));
    if (preferred) utterance.voice = preferred;
    utterance.onstart = () => this.cb.onStatus("agent_speaking");
    utterance.onend = () => {
      if (!window.speechSynthesis.speaking) this.cb.onStatus("listening");
    };
    window.speechSynthesis.speak(utterance);
  }

  /** The Stop button: cut Orbi off now (the only way to interrupt the browser's fallback voice). */
  stopSpeaking() {
    this.handleInterrupt();
    if (typeof window !== "undefined" && "speechSynthesis" in window) window.speechSynthesis.cancel();
    try {
      if (this.ws?.readyState === WebSocket.OPEN) this.ws.send(JSON.stringify({ type: "stop_speaking" }));
    } catch {
      /* socket closing */
    }
  }

  private handleInterrupt() {
    if (typeof window !== "undefined" && "speechSynthesis" in window && window.speechSynthesis.speaking) {
      window.speechSynthesis.cancel();
      this.cb.onInterrupted();
    }
    if (!this.ctx) return;
    const wasSpeaking = this.sources.size > 0;
    for (const s of this.sources) {
      try {
        s.stop();
      } catch {
        /* already stopped */
      }
    }
    this.sources.clear();
    if (wasSpeaking && this.currentItem && this.ws?.readyState === WebSocket.OPEN) {
      const heardMs = Math.max(0, Math.min(this.currentItem.scheduledMs, (this.ctx.currentTime - this.currentItem.startedAt) * 1000));
      this.ws.send(JSON.stringify({ type: "truncate", item_id: this.currentItem.id, audio_end_ms: Math.round(heardMs) }));
      this.cb.onInterrupted();
    }
    this.currentItem = null;
    this.nextPlayTime = this.ctx.currentTime;
    this.cb.onStatus("listening");
  }

  private ending = false;

  /** Finish playing what's queued (the goodbye), then hang up. Gives up after 8 s. */
  private drainThenStop() {
    const until = Date.now() + 8000;
    const tick = () => {
      if (this.sources.size === 0 || Date.now() > until) this.stop();
      else setTimeout(tick, 200);
    };
    tick();
  }

  /** Tell the relay the customer is active (typing in chat), so it doesn't ask "are you still there?". */
  activity() {
    if (Date.now() - this.lastActivity < 3000) return; // called on every keystroke: at most one ping per 3 s
    this.lastActivity = Date.now();
    try {
      if (this.ws?.readyState === WebSocket.OPEN) this.ws.send(JSON.stringify({ type: "activity" }));
    } catch {
      /* socket closing */
    }
  }

  /** A chat turn happened during the call: share the agent's reply (not what was typed) with the voice model. */
  chatTurn(answer: string, pendingAction: string | null = null) {
    try {
      if (this.ws?.readyState === WebSocket.OPEN)
        this.ws.send(JSON.stringify({ type: "chat_turn", answer, pending_action: pendingAction }));
    } catch {
      /* socket closing */
    }
  }

  stop() {
    try {
      this.ws?.send(JSON.stringify({ type: "stop" }));
    } catch {
      /* socket already closed */
    }
    this.ws?.close();
    this.ws = null;
    this.cleanupAudio();
    this.cb.onStatus("idle");
  }

  private cleanupAudio() {
    if (typeof window !== "undefined" && "speechSynthesis" in window) window.speechSynthesis.cancel();
    for (const s of this.sources) {
      try {
        s.stop();
      } catch {
        /* noop */
      }
    }
    this.sources.clear();
    this.worklet?.disconnect();
    this.stream?.getTracks().forEach((t) => t.stop());
    if (this.ctx && this.ctx.state !== "closed") void this.ctx.close();
    this.worklet = null;
    this.stream = null;
    this.ctx = null;
    this.micAnalyser = null;
    this.outAnalyser = null;
  }
}
