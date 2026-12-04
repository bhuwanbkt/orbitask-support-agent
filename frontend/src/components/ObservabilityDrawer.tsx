"use client";

import { type ReactNode, useState } from "react";

import type { ChatMessage, VoiceUsage } from "@/lib/types";
import { StepTimeline } from "./StepTimeline";

function fmtSeconds(total: number): string {
  const m = Math.floor(total / 60);
  const s = Math.round(total % 60);
  return `${m}:${String(s).padStart(2, "0")}`;
}

function Stat({ label, value }: { label: string; value: string }) {
  return (
    <div className="rounded-lg bg-stone-50 px-3 py-2">
      <div className="text-[11px] uppercase tracking-wide text-stone-400">{label}</div>
      <div className="text-sm font-semibold tabular-nums text-stone-800">{value}</div>
    </div>
  );
}

function Section({ title, children, defaultOpen = true }: { title: string; children: ReactNode; defaultOpen?: boolean }) {
  const [open, setOpen] = useState(defaultOpen);
  return (
    <section className="border-t border-stone-100 py-3">
      <button onClick={() => setOpen(!open)} className="flex w-full items-center justify-between text-left text-xs font-semibold uppercase tracking-wide text-stone-500">
        {title}
        <span className="text-stone-400">{open ? "−" : "+"}</span>
      </button>
      {open && <div className="mt-2">{children}</div>}
    </section>
  );
}

export function ObservabilityDrawer({
  open, onClose, message, highlightRef, sessionTotals, voiceUsage,
}: {
  open: boolean;
  onClose: () => void;
  message: ChatMessage | null;
  highlightRef: string | null;
  sessionTotals: { turns: number; tokens: number; cost: number };
  voiceUsage?: VoiceUsage | null;
}) {
  const voice = message?.voice ?? null;
  const trace = message?.trace ?? null;
  const calls = trace?.llm_calls ?? message?.llmCalls ?? [];
  const retrieval = trace?.retrieval ?? {};
  return (
    <aside
      className={`fixed inset-y-0 right-0 z-30 w-full max-w-[440px] transform border-l border-stone-200 bg-white shadow-xl transition-transform duration-200 lg:static lg:z-auto lg:shadow-none ${
        open ? "translate-x-0" : "translate-x-full lg:hidden"
      }`}
      aria-label="Observability"
    >
      <div className="flex h-14 items-center justify-between border-b border-stone-200 px-4">
        <div>
          <div className="text-sm font-semibold text-stone-900">Observability</div>
          <div className="text-xs text-stone-400">{trace ? `trace ${trace.trace_id}` : voice ? "voice turn (no agent call)" : "Select a reply to inspect"}</div>
        </div>
        <button onClick={onClose} className="rounded-md px-2 py-1 text-stone-500 hover:bg-stone-100" aria-label="Close drawer">✕</button>
      </div>

      <div className="h-[calc(100%-3.5rem)] overflow-y-auto px-4 pb-8">
        <div className="grid grid-cols-2 gap-2 pt-3">
          <Stat label="Total latency" value={trace ? `${Math.round(trace.total_ms)} ms` : "—"} />
          <Stat label="Time to first token" value={trace?.ttft_ms ? `${Math.round(trace.ttft_ms)} ms` : "—"} />
          <Stat label="Tokens in / out" value={trace ? `${trace.input_tokens} / ${trace.output_tokens}` : "—"} />
          <Stat label="Est. cost" value={trace ? `$${trace.cost_usd.toFixed(5)}` : "—"} />
        </div>
        <p className="mt-2 text-[11px] text-stone-400">
          Session: {sessionTotals.turns} turns · {sessionTotals.tokens.toLocaleString()} tokens · ${sessionTotals.cost.toFixed(4)}
          {voiceUsage && (
            <>
              {" "}· Voice: {voiceUsage.total_tokens.toLocaleString()} tokens · {fmtSeconds(voiceUsage.call_seconds)} of{" "}
              {fmtSeconds(voiceUsage.budget_seconds)}
            </>
          )}
        </p>

        {voice && (
          <Section title="Voice">
            <dl className="grid grid-cols-[auto,1fr] gap-x-3 gap-y-1 text-xs">
              <dt className="text-stone-500">Handled by</dt>
              <dd className="text-stone-800">
                {voice.handled_by === "agent"
                  ? "Orbitask agent (via the voice model's support_backend call)"
                  : voice.handled_by === "nudge"
                    ? "Voice model's silence check (\"are you still there?\"), no agent call"
                    : "Voice model alone (no agent call, so no trace)"}
              </dd>
              {voice.heard && (
                <>
                  <dt className="text-stone-500">You said</dt>
                  <dd className="break-words font-mono text-[11px] text-stone-800">{voice.heard}</dd>
                </>
              )}
              {message?.agentAnswer && (
                <>
                  <dt className="text-stone-500">Agent answer</dt>
                  <dd className="break-words text-[11px] text-stone-800">{message.agentAnswer}</dd>
                </>
              )}
              {voice.request && (
                <>
                  <dt className="text-stone-500">Agent received</dt>
                  <dd className="break-words font-mono text-[11px] text-stone-800">{voice.request}</dd>
                </>
              )}
              <dt className="text-stone-500">Voice latency</dt>
              <dd className="text-stone-800">
                {voice.response_ms != null ? `${voice.response_ms} ms (end of your speech → first audio)` : "—"}
              </dd>
              {voice.tool_ms != null && (
                <>
                  <dt className="text-stone-500">Agent time</dt>
                  <dd className="text-stone-800">{voice.tool_ms} ms</dd>
                </>
              )}
              <dt className="text-stone-500">Interrupted</dt>
              <dd className="text-stone-800">{voice.interrupted ? "yes (you talked over it)" : "no"}</dd>
            </dl>
            {voiceUsage && (
              <p className="mt-2 text-[11px] text-stone-400">
                {voiceUsage.model} · {voiceUsage.prompt_tokens.toLocaleString()} in / {voiceUsage.response_tokens.toLocaleString()} out
                tokens this call (audio included). Free tier: $0.
              </p>
            )}
          </Section>
        )}

        {message && !trace && voice && (
          <p className="mt-4 rounded-lg bg-stone-50 p-3 text-xs text-stone-600">
            The voice model said this on its own (a greeting, goodbye, silence check or short reply), so the agent
            didn&apos;t run and there are no steps, sources or LLM calls to show. Click <b>inspect</b> on an earlier
            reply to see an agent turn.
          </p>
        )}

        {message && (trace || !voice) && (
          <>
            <Section title="Steps">
              <StepTimeline steps={message.steps} retries={message.retries} />
              {message.retries.length > 0 && (
                <ul className="mt-2 space-y-1 text-xs text-amber-700">
                  {message.retries.map((r, i) => (
                    <li key={i}>↻ {r.tool} retry {r.attempt}: {r.error}</li>
                  ))}
                </ul>
              )}
            </Section>

            {(() => {
              const g = message.steps.find((st) => st.name === "grounding_check");
              const issues = (g?.detail?.issues as string[] | undefined) ?? [];
              if (!g) return null;
              return (
                <Section title="Grounding check">
                  <p className={`text-xs ${issues.length ? "text-amber-800" : "text-teal-700"}`}>
                    {issues.length
                      ? g.detail?.fallback
                        ? "The model's wording didn't pass, so the exact business-rule result was shown instead."
                        : "Answer withheld; the customer was offered a human (no ticket opened). Unsupported claims:"
                      : "Every number and claim matched the sources."}
                  </p>
                  {issues.length > 0 && (
                    <ul className="mt-1.5 list-disc space-y-1 pl-4 text-xs text-stone-600">
                      {issues.map((i, k) => <li key={k}>{i}</li>)}
                    </ul>
                  )}
                </Section>
              );
            })()}

            <Section title="Retrieval">
              {retrieval.method ? (
                <div className="space-y-2 text-xs text-stone-600">
                  <div className="flex flex-wrap gap-1.5">
                    <span className="rounded bg-stone-100 px-1.5 py-0.5">{retrieval.method === "vector" ? "Qdrant vector" : "BM25 fallback"}</span>
                    <span className="rounded bg-stone-100 px-1.5 py-0.5">tier filter: {retrieval.tier_filter}</span>
                    {(() => {
                      // Confidence needs both checks: similarity (or BM25 coverage in fallback) and keyword coverage.
                      const pass = (score?: number | null, bar?: number) =>
                        score != null && bar != null && score >= bar ? "bg-teal-50 text-teal-700" : "bg-amber-50 text-amber-800";
                      const vector = retrieval.method === "vector";
                      return (
                        <>
                          <span className={`rounded px-1.5 py-0.5 ${pass(retrieval.top_score, retrieval.threshold)}`}>
                            {vector ? "similarity" : "keyword"} {retrieval.top_score?.toFixed(2)} / {retrieval.threshold?.toFixed(2)}
                          </span>
                          {vector && retrieval.keyword_score != null && (
                            <span className={`rounded px-1.5 py-0.5 ${pass(retrieval.keyword_score, retrieval.keyword_threshold)}`}>
                              keyword {retrieval.keyword_score.toFixed(2)} / {retrieval.keyword_threshold?.toFixed(2)}
                            </span>
                          )}
                          <span className={`rounded px-1.5 py-0.5 font-medium ${retrieval.confident ? "bg-teal-50 text-teal-700" : "bg-amber-50 text-amber-800"}`}>
                            {retrieval.confident ? "confident" : "not confident: no guessing"}
                          </span>
                        </>
                      );
                    })()}
                  </div>
                  <div className="text-stone-400">query: “{retrieval.query}”</div>
                  {retrieval.error && <div className="text-amber-700">vector store: {retrieval.error}</div>}
                </div>
              ) : (
                <p className="text-xs text-stone-400">
                  {message.sources.length > 0
                    ? "No policy search this turn. These are the exact policy sections the business rules cited for this action."
                    : "No policy search this turn."}
                </p>
              )}
              {message.sources.length > 0 && (
                <ul className="mt-3 space-y-2">
                  {message.sources.map((s) => (
                    <li
                      key={s.chunk_id}
                      id={`src-${s.ref}`}
                      className={`rounded-lg border p-2.5 text-xs ${highlightRef === s.ref ? "border-teal-400 bg-teal-50/50" : "border-stone-200"}`}
                    >
                      <div className="flex items-center justify-between gap-2">
                        <span className="font-semibold text-stone-800">{s.ref} · {s.section}</span>
                        <span className="tabular-nums text-stone-400">{retrieval.method ? s.score.toFixed(3) : "cited by rule"}</span>
                      </div>
                      <div className="text-[11px] text-stone-400">{s.doc_id}</div>
                      <p className="mt-1.5 line-clamp-6 whitespace-pre-wrap text-stone-600">{s.text}</p>
                    </li>
                  ))}
                </ul>
              )}
            </Section>

            <Section title={`LLM calls (${calls.length})`}>
              <ul className="space-y-2">
                {calls.map((c, i) => (
                  <li key={i} className="rounded-lg border border-stone-200 p-2.5 text-xs">
                    <div className="flex items-center justify-between">
                      <span className="font-semibold text-stone-800">{c.purpose}</span>
                      <span className="tabular-nums text-stone-400">{Math.round(c.latency_ms)} ms</span>
                    </div>
                    <div className="mt-0.5 text-stone-500">
                      {c.provider}/{c.model}
                      {c.fallback_used && <span className="ml-1 rounded bg-amber-50 px-1 text-amber-800">fallback</span>}
                    </div>
                    {c.prompt_ref && (
                      <div className="mt-0.5 font-mono text-[11px] text-indigo-700" title="prompt name@version#content-hash">
                        prompt {c.prompt_ref}
                      </div>
                    )}
                    <div className="mt-0.5 tabular-nums text-stone-500">
                      {c.input_tokens} in · {c.output_tokens} out · ${c.cost_usd.toFixed(5)}
                      {c.ttft_ms ? ` · TTFT ${Math.round(c.ttft_ms)} ms` : ""}
                    </div>
                    {c.error && <div className="mt-1 text-amber-700">{c.error}</div>}
                    {c.prompt_preview.length > 0 && (
                      <details className="mt-1.5">
                        <summary className="cursor-pointer text-teal-700">Prompt trace</summary>
                        <div className="mt-1 space-y-1.5">
                          {c.prompt_preview.map((p, j) => (
                            <div key={j}>
                              <div className="text-[10px] uppercase text-stone-400">{p.role}</div>
                              <pre className="max-h-48 overflow-auto whitespace-pre-wrap rounded bg-stone-50 p-1.5 text-[11px] text-stone-700">{p.content}</pre>
                            </div>
                          ))}
                        </div>
                      </details>
                    )}
                  </li>
                ))}
              </ul>
            </Section>

            {message.degraded.length > 0 && (
              <Section title="Degraded paths">
                <ul className="space-y-1 text-xs text-amber-800">
                  {message.degraded.map((d, i) => <li key={i}>{d}</li>)}
                </ul>
              </Section>
            )}
          </>
        )}
      </div>
    </aside>
  );
}
