"use client";

import { useEffect, useMemo, useRef, useState } from "react";

import { FaultPanel } from "@/components/FaultPanel";
import { MessageBubble } from "@/components/MessageBubble";
import { ObservabilityDrawer } from "@/components/ObservabilityDrawer";
import { PersonaPanel } from "@/components/PersonaPanel";
import { Waveform } from "@/components/Waveform";
import { useSupportSession } from "@/hooks/useSupportSession";

const SUGGESTIONS = [
  "How long do I have to get a full refund on an annual Pro plan?",
  "I want a refund for my subscription",
  "Do you offer nonprofit discounts?",
  "We need 5 more seats on our Enterprise workspace",
];

const VOICE_LABEL: Record<string, string> = {
  idle: "Voice off",
  connecting: "Connecting…",
  listening: "Listening: speak any time",
  agent_speaking: "Orbi is speaking. Talk to interrupt",
  thinking: "Checking your account and policies…",
  error: "Voice unavailable",
};

const PROVIDER_LABEL: Record<string, string> = {
  gemini: "Gemini 3.1 Live",
  deepgram: "Deepgram (streaming)",
};

export default function Home() {
  const s = useSupportSession();
  const [input, setInput] = useState("");
  const [drawerOpen, setDrawerOpen] = useState(true);
  const [inspectId, setInspectId] = useState<string | null>(null);
  const [highlight, setHighlight] = useState<string | null>(null);
  const [personasOpen, setPersonasOpen] = useState(false);
  const [faultsOpen, setFaultsOpen] = useState(false);
  const scroller = useRef<HTMLDivElement | null>(null);
  const voiceOn = s.voiceStatus !== "idle" && s.voiceStatus !== "error";

  useEffect(() => {
    scroller.current?.scrollTo({ top: scroller.current.scrollHeight, behavior: "smooth" });
  }, [s.messages]);

  const assistantMsgs = s.messages.filter((m) => m.role === "assistant");
  const inspected = useMemo(
    () =>
      s.messages.find((m) => m.id === inspectId) ??
      // Default to the latest reply that has something to inspect: in voice the very last bubble is often a short
      // reply the voice model gave on its own ("Goodbye!"), which has no agent trace.
      [...assistantMsgs].reverse().find((m) => m.trace) ??
      [...assistantMsgs].reverse().find((m) => m.voice) ??
      assistantMsgs[assistantMsgs.length - 1] ??
      null,
    [assistantMsgs, inspectId, s.messages],
  );
  const totals = useMemo(() => {
    const traces = assistantMsgs.map((m) => m.trace).filter(Boolean);
    return {
      turns: traces.length,
      tokens: traces.reduce((n, t) => n + (t!.input_tokens + t!.output_tokens), 0),
      cost: traces.reduce((n, t) => n + t!.cost_usd, 0),
    };
  }, [assistantMsgs]);

  const submit = () => {
    const text = input.trim();
    if (!text) return;
    setInput("");
    setInspectId(null);
    void s.send(text);
  };

  const statusDot =
    s.backendState === "ready" ? "bg-teal-500" : s.backendState === "waking" ? "animate-pulse bg-amber-400" : "bg-red-500";

  return (
    <div className="flex h-dvh bg-stone-50 text-stone-900">
      <div className="relative flex min-w-0 flex-1 flex-col">
        {/* Header */}
        <header className="flex h-14 shrink-0 items-center justify-between border-b border-stone-200 bg-white px-4">
          <div className="flex items-center gap-3">
            <div className="flex h-8 w-8 items-center justify-center rounded-lg bg-teal-700 font-semibold text-white">O</div>
            <div>
              <div className="text-sm font-semibold leading-tight">Orbitask Support</div>
              <div className="flex items-center gap-1.5 text-xs text-stone-500">
                <span className={`inline-block h-2 w-2 rounded-full ${statusDot}`} />
                {s.backendState === "ready"
                  ? s.health?.retrieval.state === "ready"
                    ? "Online"
                    : "Online · warming up search"
                  : s.backendState === "waking"
                    ? "Waking up the server…"
                    : "Server unreachable"}
                {s.identity && (
                  <span className="ml-2 rounded-full bg-teal-50 px-2 py-0.5 text-teal-700">
                    ✓ {s.identity.name} · {s.identity.workspace_name}
                    {s.tier ? ` · ${s.tier}` : ""}
                  </span>
                )}
              </div>
            </div>
          </div>
          <nav className="flex items-center gap-1.5 text-sm">
            {(s.health?.voice?.available?.length ?? 0) > 1 && (
              <label className="flex items-center gap-1 rounded-md px-2 py-1.5 text-stone-600" title="Voice provider for the next call">
                <span aria-hidden>🎙</span>
                <span className="sr-only">Voice provider</span>
                <select value={s.voiceProvider ?? s.health?.voice?.provider ?? ""}
                  onChange={(e) => s.setVoiceProvider(e.target.value)}
                  disabled={s.voiceStatus !== "idle" && s.voiceStatus !== "error"}
                  className="bg-transparent text-sm outline-none disabled:opacity-50">
                  {s.health?.voice?.available?.map((p) => (
                    <option key={p} value={p}>{PROVIDER_LABEL[p] ?? p}</option>
                  ))}
                </select>
              </label>
            )}
            <label className="flex items-center gap-1 rounded-md px-2 py-1.5 text-stone-600" title="Reply language for chat and voice">
              <span aria-hidden>🌐</span>
              <span className="sr-only">Reply language</span>
              <select value={s.language} onChange={(e) => s.setLanguage(e.target.value)}
                disabled={s.voiceStatus !== "idle" && s.voiceStatus !== "error"}
                className="bg-transparent text-sm outline-none disabled:opacity-50">
                <option value="en">English</option>
                <option value="hi">हिन्दी (Hindi)</option>
                <option value="ne">नेपाली (Nepali)</option>
                <option value="es">Español</option>
              </select>
            </label>
            <button onClick={() => { setPersonasOpen(!personasOpen); setFaultsOpen(false); }}
              className="rounded-md px-2.5 py-1.5 text-stone-600 hover:bg-stone-100">Demo customers</button>
            <button onClick={() => { setFaultsOpen(!faultsOpen); setPersonasOpen(false); }}
              className="rounded-md px-2.5 py-1.5 text-stone-600 hover:bg-stone-100">Simulate failures</button>
            <button onClick={s.resetSession} className="rounded-md px-2.5 py-1.5 text-stone-600 hover:bg-stone-100">New session</button>
            <button onClick={() => setDrawerOpen(!drawerOpen)}
              className={`rounded-md px-2.5 py-1.5 ${drawerOpen ? "bg-stone-900 text-white" : "text-stone-600 hover:bg-stone-100"}`}>
              Observability
            </button>
          </nav>
        </header>

        <PersonaPanel open={personasOpen} onClose={() => setPersonasOpen(false)} onUse={(t) => setInput(t)} />
        <FaultPanel open={faultsOpen} onClose={() => setFaultsOpen(false)} />

        {/* Conversation */}
        <div ref={scroller} className="flex-1 overflow-y-auto">
          <div className="mx-auto max-w-3xl space-y-5 px-4 py-6">
            {s.messages.length === 0 && (
              <div className="pt-10 text-center">
                <h1 className="text-2xl font-semibold tracking-tight">Hi, I'm Orbi.</h1>
                <p className="mx-auto mt-2 max-w-md text-stone-500">
                  Ask about billing, refunds, plans or your contract by chat or voice. For account changes I'll verify
                  you first. Try a demo customer from the top bar.
                </p>
                <div className="mx-auto mt-6 grid max-w-xl gap-2 sm:grid-cols-2">
                  {SUGGESTIONS.map((q) => (
                    <button key={q} onClick={() => setInput(q)}
                      className="rounded-xl border border-stone-200 bg-white px-3 py-2.5 text-left text-sm text-stone-700 hover:border-teal-500">
                      {q}
                    </button>
                  ))}
                </div>
              </div>
            )}
            {s.messages.map((m, i) => (
              <MessageBubble
                key={m.id}
                msg={m}
                onConfirm={
                  m.role === "assistant" && m.pending && !s.busy &&
                  !s.messages.slice(i + 1).some((later) => later.role === "user")
                    ? (text) => void s.send(text)
                    : undefined
                }
                onInspect={() => { setInspectId(m.id); setDrawerOpen(true); }}
                onCite={(ref) => {
                  setInspectId(m.id);
                  setHighlight(ref);
                  setDrawerOpen(true);
                  setTimeout(() => document.getElementById(`src-${ref}`)?.scrollIntoView({ behavior: "smooth", block: "center" }), 50);
                }}
              />
            ))}
          </div>
        </div>

        {/* Composer + voice */}
        <div className="shrink-0 border-t border-stone-200 bg-white">
          <div className="mx-auto max-w-3xl px-4 py-3">
            {(voiceOn || s.voiceNote || s.offerEndSession) && (
              <div className="mb-2 rounded-xl border border-stone-200 bg-stone-50 px-3 py-2">
                <div className="flex items-center justify-between text-xs text-stone-500">
                  <span className="flex items-center gap-2">
                    {(voiceOn || s.voiceNote) && VOICE_LABEL[s.voiceStatus]}
                    {s.voiceStatus === "agent_speaking" && (
                      <button onClick={() => s.voiceClient.current?.stopSpeaking()}
                        className="rounded-full border border-stone-300 bg-white px-2 py-0.5 text-[11px] text-stone-700 hover:bg-stone-100">
                        ■ Stop
                      </button>
                    )}
                  </span>
                  {s.voiceNote && <span className="text-amber-700">{s.voiceNote}</span>}
                </div>
                {s.offerEndSession && !voiceOn && (
                  <div className="mt-2 flex flex-wrap items-center gap-2 border-t border-stone-200 pt-2 text-xs text-stone-600">
                    <span className="mr-auto">End this session? You&apos;ll be signed out and the chat will be cleared.</span>
                    <button onClick={s.resetSession}
                      className="rounded-md bg-teal-700 px-2.5 py-1 font-medium text-white hover:bg-teal-800">
                      End session
                    </button>
                    <button onClick={s.keepChatting}
                      className="rounded-md border border-stone-300 bg-white px-2.5 py-1 text-stone-700 hover:bg-stone-100">
                      Keep chatting
                    </button>
                  </div>
                )}
                {voiceOn && (
                  <Waveform
                    mic={s.voiceClient.current?.micAnalyser ?? null}
                    out={s.voiceClient.current?.outAnalyser ?? null}
                    active={s.voiceStatus === "listening" || s.voiceStatus === "agent_speaking"}
                  />
                )}
              </div>
            )}
            <div className="flex items-end gap-2">
              <textarea
                value={input}
                onChange={(e) => {
                  setInput(e.target.value);
                  s.markActive();
                  s.voiceClient.current?.activity(); // typing during a call isn't silence
                }}
                onKeyDown={(e) => {
                  if (e.key === "Enter" && !e.shiftKey) {
                    e.preventDefault();
                    submit();
                  }
                }}
                rows={1}
                placeholder={voiceOn ? "Voice is on. You can still type." : "Ask Orbi anything about your Orbitask account…"}
                className="max-h-40 min-h-[44px] flex-1 resize-none rounded-xl border border-stone-200 px-3 py-2.5 text-[15px] outline-none focus:border-teal-600"
              />
              <button
                onClick={voiceOn ? s.stopVoice : s.startVoice}
                className={`h-11 rounded-xl px-3 text-sm font-medium ${
                  voiceOn ? "bg-red-50 text-red-700 ring-1 ring-red-200" : "bg-stone-100 text-stone-700 hover:bg-stone-200"
                }`}
                aria-pressed={voiceOn}
                title="Real-time voice with interruption support"
              >
                {voiceOn ? "■ End voice" : "🎙 Voice"}
              </button>
              <button onClick={submit} disabled={s.busy || !input.trim()}
                className="h-11 rounded-xl bg-teal-700 px-4 text-sm font-medium text-white hover:bg-teal-800 disabled:opacity-40">
                Send
              </button>
            </div>
            <p className="mt-1.5 text-[11px] text-stone-400">
              Demo app with fictional data. Answers come from Orbitask's published policies; account actions always ask you to confirm.
            </p>
          </div>
        </div>
      </div>

      <ObservabilityDrawer
        open={drawerOpen}
        onClose={() => setDrawerOpen(false)}
        message={inspected}
        highlightRef={highlight}
        sessionTotals={totals}
        voiceUsage={s.voiceUsage}
      />
    </div>
  );
}
