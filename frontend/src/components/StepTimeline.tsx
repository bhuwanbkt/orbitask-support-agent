"use client";

import type { StepEvent, ToolRetry } from "@/lib/types";

const ICON: Record<StepEvent["status"], string> = { running: "", done: "✓", failed: "!", skipped: "–" };

function StatusDot({ status }: { status: StepEvent["status"] }) {
  if (status === "running") {
    return <span className="inline-block h-3.5 w-3.5 animate-spin rounded-full border-2 border-teal-600 border-t-transparent" />;
  }
  const color =
    status === "done" ? "bg-teal-600 text-white" : status === "failed" ? "bg-amber-500 text-white" : "bg-stone-300 text-stone-600";
  return (
    <span className={`inline-flex h-3.5 w-3.5 items-center justify-center rounded-full text-[9px] font-bold ${color}`}>
      {ICON[status]}
    </span>
  );
}

function describe(step: StepEvent): string | null {
  const d = step.detail ?? {};
  switch (step.name) {
    case "understand":
      return d.intent ? `${String(d.intent).replace(/_/g, " ")}${d.action ? ` · ${String(d.action).replace(/_/g, " ")}` : ""}` : null;
    case "verify_identity":
      if (d.result === "needs_factors") return "waiting for your details";
      if (d.result === "already_verified") return `verified (${d.method === "portal_session" ? "signed in" : "this session"})`;
      // Show exactly what was checked / heard, so a voice customer can trust it (the speech transcript may differ).
      if (d.result === "awaiting_readback" && d.heard) {
        const h = d.heard as Record<string, string>;
        return `checking: ${[h.email, h.workspace_id, h.invoice_number].filter(Boolean).join(" · ")}`;
      }
      if (d.result === "verified" && d.as) return `verified as ${d.as}${d.workspace ? ` · ${d.workspace}` : ""}`;
      return d.result ? String(d.result).replace(/_/g, " ") : null;
    case "get_account_status":
      return [d.tier, d.billing_cycle, d.contract_status].filter(Boolean).join(" · ") || null;
    case "fetch_tier_docs":
      return d.method ? `${d.method === "vector" ? "vector" : "keyword fallback"} · top ${Number(d.top_score).toFixed(2)}${d.confident ? "" : " (low)"}` : null;
    case "execute_action":
      return d.status ? String(d.status).replace(/_/g, " ") : null;
    case "grounding_check":
      if (d.fallback) return "wording not verified, showing the exact action result";
      return d.supported === false ? "failed: answer withheld" : d.supported ? "passed" : null;
    default:
      return null;
  }
}

export function StepTimeline({ steps, retries, compact = false }: { steps: StepEvent[]; retries: ToolRetry[]; compact?: boolean }) {
  if (!steps.length) return null;
  return (
    <ol className={`space-y-1 ${compact ? "text-xs" : "text-[13px]"}`} aria-label="Agent steps">
      {steps.map((step) => {
        const extra = describe(step);
        const stepRetries = retries.filter((r) => r.tool === step.name);
        return (
          <li key={step.id} className="flex items-start gap-2 text-stone-600">
            <span className="mt-[3px]">
              <StatusDot status={step.status} />
            </span>
            <span className="min-w-0 flex-1">
              <span className={step.status === "running" ? "text-stone-900" : ""}>{step.label}</span>
              {extra && <span className="text-stone-400"> · {extra}</span>}
              {stepRetries.length > 0 && (
                <span className="ml-1 rounded bg-amber-50 px-1 text-amber-700">
                  retried{stepRetries.length > 1 ? ` ×${stepRetries.length}` : ""}
                </span>
              )}
            </span>
            {step.latency_ms != null && <span className="tabular-nums text-stone-400">{Math.round(step.latency_ms)} ms</span>}
          </li>
        );
      })}
    </ol>
  );
}
