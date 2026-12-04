"use client";

import { useCallback, useEffect, useRef, useState } from "react";

import { createSession, endSession, getHealth, streamChat } from "@/lib/api";
import type { AgentEvent, ChatMessage, Health, Identity, Mode, VoiceUsage } from "@/lib/types";
import { VoiceClient, type VoiceStatus } from "@/lib/voice";

const SESSION_KEY = "orbitask.session_id";
const LANGUAGE_KEY = "orbitask.language";
const VOICE_PROVIDER_KEY = "orbitask.voice_provider";

const uid = () => Math.random().toString(36).slice(2, 10);
/** A verified chat with no activity for this long is signed out and replaced by a fresh session. */
const VERIFIED_IDLE_MS = 10 * 60 * 1000;

function blankAssistant(mode: Mode): ChatMessage {
  return {
    id: uid(), role: "assistant", text: "", mode, status: "streaming", steps: [], retries: [], llmCalls: [],
    sources: [], escalation: null, pending: null, trace: null, degraded: [],
  };
}

/** Applies one agent event to an assistant message (shared by chat and voice). */
const norm = (t: string) => t.toLowerCase().replace(/[^a-z0-9]+/g, " ").trim();

function applyEvent(msg: ChatMessage, event: AgentEvent, appendTokens: boolean): ChatMessage {
  switch (event.type) {
    case "step": {
      const steps = msg.steps.filter((s) => s.id !== event.id);
      return { ...msg, steps: [...steps, event].sort((a, b) => a.started_ms - b.started_ms) };
    }
    case "tool_retry":
      return { ...msg, retries: [...msg.retries, { tool: event.tool, attempt: event.attempt, error: event.error }] };
    case "llm_call":
      return { ...msg, llmCalls: [...msg.llmCalls, event] };
    case "token":
      return appendTokens ? { ...msg, text: msg.text + event.text } : msg;
    case "replace":
      return appendTokens ? { ...msg, text: event.text, replacedReason: event.reason } : { ...msg, replacedReason: event.reason };
    case "final":
      return {
        ...msg,
        text: appendTokens ? event.answer || msg.text : msg.text,
        status: "done",
        sources: event.sources,
        escalation: event.escalation,
        pending: event.pending_action,
        trace: event.trace,
        degraded: event.degraded ?? [],
      };
    case "error":
      return { ...msg, degraded: [...msg.degraded, event.message] };
    default:
      return msg;
  }
}

export function useSupportSession() {
  const [sessionId, setSessionId] = useState<string | null>(null);
  // Reply language: a setting (English by default), never guessed from the voice. Remembered in this browser.
  const [language, setLanguageState] = useState<string>("en");
  useEffect(() => {
    try {
      const saved = window.localStorage.getItem(LANGUAGE_KEY);
      if (saved) setLanguageState(saved);
    } catch {
      /* storage unavailable: keep English */
    }
  }, []);
  // Voice provider for the next call (only those the server has keys for). Remembered in this browser.
  const [voiceProvider, setVoiceProviderState] = useState<string | null>(null);
  useEffect(() => {
    try {
      const saved = window.localStorage.getItem(VOICE_PROVIDER_KEY);
      if (saved) setVoiceProviderState(saved);
    } catch {
      /* storage unavailable: server default */
    }
  }, []);
  const setVoiceProvider = useCallback((p: string) => {
    setVoiceProviderState(p);
    try {
      window.localStorage.setItem(VOICE_PROVIDER_KEY, p);
    } catch {
      /* not remembered, still applied */
    }
  }, []);
  const setLanguage = useCallback((code: string) => {
    setLanguageState(code);
    try {
      window.localStorage.setItem(LANGUAGE_KEY, code);
    } catch {
      /* not remembered, still applied */
    }
  }, []);
  const [messages, setMessages] = useState<ChatMessage[]>([]);
  const [busy, setBusy] = useState(false);
  const [health, setHealth] = useState<Health | null>(null);
  const [backendState, setBackendState] = useState<"waking" | "ready" | "down">("waking");
  const [identity, setIdentity] = useState<Identity | null>(null);
  const [tier, setTier] = useState<string | null>(null);
  const [voiceStatus, setVoiceStatus] = useState<VoiceStatus>("idle");
  const [voiceNote, setVoiceNote] = useState<string | null>(null);
  // After a call ends: offer to end the session (sign out, fresh chat) or keep chatting.
  const [offerEndSession, setOfferEndSession] = useState(false);
  const [voiceUsage, setVoiceUsage] = useState<VoiceUsage | null>(null);
  const voiceRef = useRef<VoiceClient | null>(null);
  const reconnected = useRef(false); // auto-reconnect voice at most once per page
  const startVoiceRef = useRef<(() => Promise<void>) | null>(null);
  const resetSessionRef = useRef<(() => void) | null>(null);
  const lastActivity = useRef(Date.now());
  const markActive = useCallback(() => {
    lastActivity.current = Date.now();
  }, []);
  const voiceAssistantId = useRef<string | null>(null);
  const lastInterruptedId = useRef<string | null>(null);
  // A reply to a message typed during a call: the bubble that Orbi's next spoken reply belongs to (one bubble per
  // turn, showing what she says; live test: the written reply and the spoken one appeared as two bubbles).
  // keepText: a preview waiting for a yes keeps its written details; the spoken line only points to them.
  const spokenTarget = useRef<{ id: string; keepText: boolean; item: string | null } | null>(null);
  // The line Orbi just said for a typed turn. Live Gemini test: the same line then came again as its own bubble.
  const lastTypedReply = useRef<{ text: string; at: number } | null>(null);
  const abortRef = useRef<AbortController | null>(null);

  // Warm-up ping: wakes a cold Cloud Run instance while the visitor reads the page.
  useEffect(() => {
    let cancelled = false;
    const ping = async (attempt: number) => {
      try {
        const h = await getHealth();
        if (cancelled) return;
        setHealth(h);
        setBackendState("ready");
        if (h.retrieval.state === "starting") setTimeout(() => ping(0), 4000);
      } catch {
        if (cancelled) return;
        if (attempt < 6) setTimeout(() => ping(attempt + 1), 2000 * (attempt + 1));
        else setBackendState("down");
      }
    };
    void ping(0);
    return () => {
      cancelled = true;
    };
  }, []);

  useEffect(() => {
    const existing = typeof window !== "undefined" ? window.localStorage.getItem(SESSION_KEY) : null;
    if (existing) {
      setSessionId(existing);
      return;
    }
    createSession()
      .then(({ session_id }) => {
        window.localStorage.setItem(SESSION_KEY, session_id);
        setSessionId(session_id);
      })
      .catch(() => {
        const local = `local-${uid()}${uid()}`;
        window.localStorage.setItem(SESSION_KEY, local);
        setSessionId(local);
      });
  }, []);

  const patch = useCallback((id: string, fn: (m: ChatMessage) => ChatMessage) => {
    setMessages((prev) => prev.map((m) => (m.id === id ? fn(m) : m)));
  }, []);

  const send = useCallback(
    async (text: string) => {
      if (!sessionId || !text.trim() || busy) return;
      lastActivity.current = Date.now();
      const inCall = !!voiceRef.current;
      if (inCall) {
        voiceRef.current!.activity(); // typed during a call: not silence
        voiceRef.current!.stopSpeaking(); // typing interrupts Orbi, the same as speaking does
      }
      const user: ChatMessage = { ...blankAssistant("chat"), id: uid(), role: "user", text, status: "done" };
      const assistant: ChatMessage = { ...blankAssistant("chat"), spokenOnly: inCall };
      setMessages((prev) => [...prev, user, assistant]);
      setBusy(true);
      const controller = new AbortController();
      abortRef.current = controller;
      try {
        await streamChat({ sessionId, message: text, mode: "chat", language }, (event) => {
          if (event.type === "final") {
            // The server reports who is verified after every turn: also clears the badge after "log me out".
            setIdentity(event.identity ?? null);
            if (!event.identity) setTier(null);
            else if (event.account_tier) setTier(event.account_tier);
            if (event.offer_end_session) setOfferEndSession(true);
            // Typed during a call: tell the voice model what the agent replied, so it doesn't contradict it
            // (live test: "I don't see your email" right after the customer typed it).
            if (inCall && voiceRef.current) {
              const keepText = !!event.pending_action;
              spokenTarget.current = { id: assistant.id, keepText, item: null };
              if (keepText) patch(assistant.id, (m) => ({ ...m, spokenOnly: false }));
              // If Orbi doesn't speak within 8 s (call dropped, voice busy), show the written reply after all.
              setTimeout(() => {
                patch(assistant.id, (m) => (m.spokenOnly ? { ...m, spokenOnly: false } : m));
                if (spokenTarget.current?.id === assistant.id) spokenTarget.current = null;
              }, 8000);
            } else if (inCall) {
              patch(assistant.id, (m) => ({ ...m, spokenOnly: false })); // the call ended meanwhile
            }
            voiceRef.current?.chatTurn(event.answer, event.pending_action?.action ?? null);
          }
          patch(assistant.id, (m) => applyEvent(m, event, true));
        }, controller.signal);
      } catch (err) {
        const reason = err instanceof Error ? err.message : "network";
        patch(assistant.id, (m) => ({
          ...m,
          status: "error",
          text:
            m.text ||
            (reason === "rate_limited"
              ? "We're getting a lot of requests right now. Please try again in a few seconds."
              : "I couldn't reach the support service. Check your connection and try again."),
        }));
      } finally {
        patch(assistant.id, (m) => (m.status === "streaming" ? { ...m, status: "done" } : m));
        setBusy(false);
      }
    },
    [busy, patch, sessionId, language],
  );

  const resetSession = useCallback(() => {
    voiceRef.current?.stop();
    voiceRef.current = null;
    voiceAssistantId.current = null;
    setVoiceStatus("idle");
    setVoiceNote(null);
    setOfferEndSession(false);
    if (sessionId) void endSession(sessionId).catch(() => {}); // sign out on the server, not just in this tab
    window.localStorage.removeItem(SESSION_KEY);
    setMessages([]);
    setIdentity(null);
    setTier(null);
    createSession()
      .then(({ session_id }) => {
        window.localStorage.setItem(SESSION_KEY, session_id);
        setSessionId(session_id);
      })
      .catch(() => {
        const local = `local-${uid()}${uid()}`;
        window.localStorage.setItem(SESSION_KEY, local);
        setSessionId(local);
      });
  }, [sessionId]);

  // Another tab started a new session: follow it, so no tab keeps using the old (possibly verified) session.
  useEffect(() => {
    const onStorage = (e: StorageEvent) => {
      if (e.key !== SESSION_KEY || !e.newValue || e.newValue === sessionId) return;
      voiceRef.current?.stop();
      voiceRef.current = null;
      voiceAssistantId.current = null;
      setVoiceStatus("idle");
      setVoiceNote(null);
      setOfferEndSession(false);
      setMessages([]);
      setIdentity(null);
      setTier(null);
      setSessionId(e.newValue);
    };
    window.addEventListener("storage", onStorage);
    return () => window.removeEventListener("storage", onStorage);
  }, [sessionId]);

  const keepChatting = useCallback(() => {
    lastActivity.current = Date.now();
    setOfferEndSession(false);
    setVoiceNote(null);
  }, []);

  // A verified session left idle (no typing, messages or call) is signed out, like the voice silence timeout.
  useEffect(() => {
    if (!identity) return;
    lastActivity.current = Date.now();
    const timer = window.setInterval(() => {
      if (voiceRef.current || busy) {
        lastActivity.current = Date.now(); // a call or a reply in progress counts as activity
        return;
      }
      if (Date.now() - lastActivity.current > VERIFIED_IDLE_MS) {
        resetSessionRef.current?.();
        setVoiceNote("This session was closed after 10 minutes without activity, for your security. Verify again to continue.");
      }
    }, 15_000);
    return () => window.clearInterval(timer);
  }, [identity, busy]);

  // ------------------------------------------------------------------ voice

  const ensureVoiceAssistant = useCallback(() => {
    if (voiceAssistantId.current) return voiceAssistantId.current;
    const msg = blankAssistant("voice");
    voiceAssistantId.current = msg.id;
    setMessages((prev) => [...prev, msg]);
    return msg.id;
  }, []);

  const startVoice = useCallback(async () => {
    if (!sessionId || voiceRef.current) return;
    setVoiceNote(null);
    setOfferEndSession(false);
    const client = new VoiceClient(sessionId, {
      onStatus: (s) => setVoiceStatus(s),
      onUserTranscript: (text) => {
        voiceAssistantId.current = null;
        setMessages((prev) => {
          const u: ChatMessage = { ...blankAssistant("voice"), id: uid(), role: "user", text, status: "done" };
          // Keep the transcript in spoken order: insert before an in-progress assistant voice bubble.
          const last = prev[prev.length - 1];
          if (last && last.role === "assistant" && last.mode === "voice" && last.status === "streaming" && !last.text) {
            return [...prev.slice(0, -1), u, last];
          }
          return [...prev, u];
        });
      },
      onAgentTranscriptDelta: (text, itemId) => {
        const target = spokenTarget.current;
        if (target && (target.item === null || target.item === itemId)) {
          // Orbi is saying the reply to what they typed: it goes into that turn's bubble, replacing the written text.
          const first = target.item === null;
          target.item = itemId ?? "";
          lastInterruptedId.current = null;
          if (!target.keepText)
            patch(target.id, (m) => ({ ...m, spokenOnly: false, text: (first ? "" : m.text) + text.replace(/^\s+/, first ? "" : " ") }));
          return;
        }
        lastInterruptedId.current = null; // a new reply has started
        const id = ensureVoiceAssistant();
        patch(id, (m) => ({ ...m, text: m.text + text }));
      },
      onAgentTranscriptDone: (text, itemId, voice) => {
        const target = spokenTarget.current;
        if (target && target.item !== null && target.item === (itemId ?? "")) {
          spokenTarget.current = null;
          lastTypedReply.current = { text: norm(text), at: Date.now() };
          patch(target.id, (m) => ({
            ...m, spokenOnly: false, status: "done", voice: voice ?? m.voice,
            text: target.keepText ? m.text : text.trim() || m.text,
          }));
          return;
        }
        // The relay sends "done" right after "interrupt" for the same reply: finish that bubble, don't open a new
        // one (live test: every interrupted reply appeared twice).
        const interrupted = !voiceAssistantId.current ? lastInterruptedId.current : null;
        lastInterruptedId.current = null;
        if (interrupted) {
          patch(interrupted, (m) => ({ ...m, voice: voice ?? m.voice }));
          return;
        }
        const id = ensureVoiceAssistant();
        const prev = lastTypedReply.current;
        if (prev && Date.now() - prev.at < 20000 && norm(text) === prev.text) {
          // The typed turn's bubble already shows this line: don't show it twice.
          lastTypedReply.current = null;
          setMessages((all) => all.filter((m) => m.id !== id));
          voiceAssistantId.current = null;
          return;
        }
        if (/^[\s\p{P}]*$/u.test(text)) {
          // A silent acknowledgement ("Right." / "Wait" got just "."): nothing to show (live test). A bubble with
          // agent steps stays, since the steps are worth seeing.
          setMessages((prev) =>
            prev.filter((m) => m.id !== id || !!m.trace || m.text.replace(/[\p{P}\s]/gu, "") !== ""),
          );
        }
        patch(id, (m) => {
          // Gemini's transcript of its own speech occasionally loses a stretch (live test: a reply began
          // mid-sentence with "cycle, so…"). If it's clearly incomplete, show the agent's answer instead.
          const spoken = text || m.text;
          const partial = !!m.agentAnswer && spoken.length < m.agentAnswer.length * 0.7;
          return { ...m, text: partial ? m.agentAnswer! : spoken, status: "done", voice: voice ?? m.voice };
        });
        voiceAssistantId.current = null;
      },
      onInterrupted: () => {
        const id = voiceAssistantId.current;
        if (id) patch(id, (m) => ({ ...m, interrupted: true, status: "done" }));
        lastInterruptedId.current = id;
        voiceAssistantId.current = null;
      },
      onToolStart: () => {
        ensureVoiceAssistant();
      },
      onToolDone: () => {},
      onAgentEvent: (event) => {
        const id = ensureVoiceAssistant();
        if (event.type === "final") {
          if (event.identity) setIdentity(event.identity);
          if (event.account_tier) setTier(event.account_tier);
        }
        // Spoken text comes from the voice transcript; keep steps, sources and trace from the agent.
        patch(id, (m) => {
          const next = applyEvent(m, event, false);
          return event.type === "final" ? { ...next, status: "streaming", agentAnswer: event.answer } : next;
        });
      },
      onEnded: (message, reason) => {
        const target = spokenTarget.current;
        spokenTarget.current = null;
        if (target) patch(target.id, (m) => ({ ...m, spokenOnly: false })); // show the written reply
        setVoiceNote(message ?? (reason === "goodbye" ? "Call ended. You can keep going in chat." : "Call ended."));
        if (reason === "silence") {
          // Nobody answered "are you still there?": they've probably walked away. Sign out and start fresh,
          // so the next person at this screen can't use the verified session.
          voiceRef.current = null;
          voiceAssistantId.current = null;
          window.setTimeout(() => {
            resetSessionRef.current?.();
            setVoiceNote("The call ended after no response, so this session was closed for your security. Verify again to continue.");
          }, 2500); // let the last words finish playing first
          return;
        }
        if (reason === "goodbye" || reason === "time_limit") setOfferEndSession(true);
        voiceRef.current = null; // the client finishes playing the goodbye, then closes itself
        voiceAssistantId.current = null;
      },
      onNotice: (message) => setVoiceNote(message),
      onVoiceUsage: (usage) => setVoiceUsage(usage),
      onReconnect: () => {
        voiceRef.current?.stop();
        voiceRef.current = null;
        voiceAssistantId.current = null;
        if (reconnected.current) {
          setVoiceNote("Voice disconnected. You can keep going in chat, or start voice again.");
          return;
        }
        reconnected.current = true;
        setVoiceNote("Reconnecting voice…");
        void startVoiceRef.current?.();
      },
      onError: (message, fallback) => {
        setVoiceNote(fallback ? `${message}` : message);
        if (fallback) {
          voiceRef.current?.stop();
          voiceRef.current = null;
        }
      },
    }, language, voiceProvider);
    voiceRef.current = client;
    try {
      await client.start();
    } catch (err) {
      voiceRef.current = null;
      setVoiceStatus("error");
      setVoiceNote(
        err instanceof DOMException && err.name === "NotAllowedError"
          ? "Microphone permission was denied. You can keep going in chat."
          : "Voice couldn't start. You can keep going in chat; your conversation is saved.",
      );
    }
  }, [ensureVoiceAssistant, patch, sessionId, language, voiceProvider]);

  startVoiceRef.current = startVoice;
  resetSessionRef.current = resetSession;

  const stopVoice = useCallback(() => {
    // The customer hung up: offer to end the session too.
    if (voiceRef.current) setOfferEndSession(true);
    voiceRef.current?.stop();
    voiceRef.current = null;
    voiceAssistantId.current = null;
    setVoiceStatus("idle");
  }, []);

  useEffect(() => () => voiceRef.current?.stop(), []);

  return {
    sessionId, messages, busy, send, resetSession, health, backendState, identity, tier,
    voiceStatus, voiceNote, voiceUsage, startVoice, stopVoice, voiceClient: voiceRef, language, setLanguage,
    voiceProvider, setVoiceProvider, offerEndSession, keepChatting, markActive,
  };
}
