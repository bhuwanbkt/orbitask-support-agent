"use client";

import { Fragment, type ReactNode } from "react";

import type { ChatMessage } from "@/lib/types";
import { StepTimeline } from "./StepTimeline";

/** Minimal, safe markdown: **bold**, line breaks, "- " lists and [S1] / 【S1】 citation chips. No HTML injection. */
function renderText(text: string, onCite: (ref: string) => void): ReactNode {
  const lines = text.split("\n");
  const out: ReactNode[] = [];
  let list: ReactNode[] = [];
  const inline = (line: string, key: string) =>
    line.split(/(\*\*[^*]+\*\*|\[S\d+\]|【\s*S\d+[^】]*】)/g).map((part, i) => {
      if (/^\*\*[^*]+\*\*$/.test(part)) return <strong key={`${key}-${i}`}>{part.slice(2, -2)}</strong>;
      // [S6] is canonical; 【S6】 is how gpt-oss models cite (seen while streaming, before the backend normalizes it).
      const cite = /^(?:\[(S\d+)\]|【\s*(S\d+)[^】]*】)$/.exec(part);
      if (cite) {
        const ref = cite[1] ?? cite[2];
        return (
          <button
            key={`${key}-${i}`}
            onClick={() => onCite(ref)}
            className="mx-0.5 rounded bg-teal-50 px-1 align-baseline text-[11px] font-medium text-teal-700 hover:bg-teal-100"
          >
            {ref}
          </button>
        );
      }
      return <Fragment key={`${key}-${i}`}>{part}</Fragment>;
    });
  lines.forEach((line, i) => {
    if (/^\s*[-*]\s+/.test(line)) {
      list.push(<li key={i}>{inline(line.replace(/^\s*[-*]\s+/, ""), `l${i}`)}</li>);
      return;
    }
    if (list.length) {
      out.push(<ul key={`ul${i}`} className="my-1 list-disc pl-5">{list}</ul>);
      list = [];
    }
    if (line.trim()) out.push(<p key={i} className="my-1">{inline(line, `p${i}`)}</p>);
  });
  if (list.length) out.push(<ul key="ul-end" className="my-1 list-disc pl-5">{list}</ul>);
  return out;
}

const TEAM: Record<string, string> = {
  billing_team: "Billing team", csm: "Customer Success Manager", support: "Support team", security: "Security team",
};

// Button label, and what it sends. Money actions send the same phrase the voice flow asks for
// (router.CONFIRM_PHRASE); the others send a plain "yes", which is a clear confirmation for them.
const CONFIRM: Record<string, { label: string; send: string }> = {
  issue_refund: { label: "Yes, refund it", send: "yes, refund it" },
  upgrade_to_pro: { label: "Yes, upgrade", send: "yes, upgrade" },
  add_seats: { label: "Yes, add the seats", send: "yes, add the seats" },
  switch_to_annual: { label: "Yes, switch to annual", send: "yes, switch to annual" },
  cancel_renewal: { label: "Yes, turn off auto-renewal", send: "yes" },
  reactivate_renewal: { label: "Yes, turn it back on", send: "yes" },
  schedule_downgrade: { label: "Yes, schedule the downgrade", send: "yes" },
  request_sla_credit: { label: "Yes, request the credit", send: "yes" },
  send_password_reset: { label: "Yes, send the link", send: "yes" },
};

export function MessageBubble({
  msg,
  onCite,
  onInspect,
  onConfirm,
}: {
  msg: ChatMessage;
  onCite: (ref: string) => void;
  onInspect: () => void;
  /** Only on the latest message waiting for a yes: tapping always works, whatever the speech recognition heard. */
  onConfirm?: (text: string) => void;
}) {
  if (msg.role === "user") {
    return (
      <div className="flex justify-end">
        <div className="max-w-[80%] rounded-2xl rounded-br-md bg-stone-900 px-4 py-2.5 text-[15px] text-white">
          {msg.mode === "voice" && <span className="mr-1.5 text-xs text-stone-400">🎙</span>}
          {msg.text}
        </div>
      </div>
    );
  }

  const thinking = (msg.status === "streaming" && !msg.text) || !!msg.spokenOnly;
  return (
    <div className="flex gap-3">
      <div className="mt-1 flex h-7 w-7 shrink-0 items-center justify-center rounded-full bg-teal-700 text-xs font-semibold text-white">O</div>
      <div className="min-w-0 max-w-[85%] flex-1">
        {msg.steps.length > 0 && (
          <div className="mb-2 rounded-xl border border-stone-200 bg-white/70 px-3 py-2">
            <StepTimeline steps={msg.steps} retries={msg.retries} compact />
          </div>
        )}
        <div className="rounded-2xl rounded-tl-md bg-white px-4 py-2.5 text-[15px] leading-relaxed text-stone-800 shadow-sm ring-1 ring-stone-200">
          {thinking ? (
            <span className="inline-flex gap-1 py-1" aria-label="Thinking">
              {[0, 1, 2].map((i) => (
                <span key={i} className="h-1.5 w-1.5 animate-bounce rounded-full bg-stone-400" style={{ animationDelay: `${i * 120}ms` }} />
              ))}
            </span>
          ) : (
            renderText(msg.text, onCite)
          )}
          {msg.interrupted && <p className="mt-1 text-xs text-stone-400">↳ interrupted, listening…</p>}
        </div>

        <div className="mt-1.5 flex flex-wrap items-center gap-1.5 text-xs">
          {msg.mode === "voice" && <span className="rounded-full bg-stone-100 px-2 py-0.5 text-stone-500">voice</span>}
          {msg.pending && !onConfirm && (
            <span className="rounded-full bg-sky-50 px-2 py-0.5 text-sky-700">Awaiting your confirmation</span>
          )}
          {msg.pending && onConfirm && (
            <span className="flex items-center gap-1.5">
              <button onClick={() => onConfirm(CONFIRM[msg.pending!.action]?.send ?? "yes")}
                className="rounded-full bg-teal-700 px-3 py-1 font-medium text-white hover:bg-teal-800">
                {CONFIRM[msg.pending.action]?.label ?? "Yes, go ahead"}
              </button>
              <button onClick={() => onConfirm("No")}
                className="rounded-full border border-stone-300 px-3 py-1 text-stone-700 hover:bg-stone-100">
                No
              </button>
            </span>
          )}
          {msg.escalation && (msg.escalation.ticket_id || msg.escalation.reason !== "grounding_failed") && (
            <span className="rounded-full bg-amber-50 px-2 py-0.5 text-amber-800">
              Escalated to {TEAM[msg.escalation.team ?? "support"] ?? msg.escalation.team}
              {msg.escalation.ticket_id ? ` · ${msg.escalation.ticket_id}` : ""}
            </span>
          )}
          {msg.replacedReason === "grounding_failed" && (
            <span className="rounded-full bg-amber-50 px-2 py-0.5 text-amber-800">Answer withheld: failed grounding check</span>
          )}
          {msg.degraded.some((d) => d.includes("llm_unavailable") || d.includes("router_rules")) && (
            <span className="rounded-full bg-stone-100 px-2 py-0.5 text-stone-600">Degraded mode</span>
          )}
          {msg.sources.length > 0 && (
            <span className="text-stone-400">{msg.sources.length} source{msg.sources.length > 1 ? "s" : ""}</span>
          )}
          {msg.trace && (
            <button onClick={onInspect} className="text-stone-400 underline-offset-2 hover:text-teal-700 hover:underline">
              {Math.round(msg.trace.total_ms)} ms · ${msg.trace.cost_usd.toFixed(4)} · inspect
            </button>
          )}
        </div>
      </div>
    </div>
  );
}
