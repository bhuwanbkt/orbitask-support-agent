"use client";

import { useState } from "react";

import { clearFaults, forceToolFault, resetDemo, setLLMFault, setToolFailRate, setVectorFault } from "@/lib/api";

const TOOLS = [
  { id: "verify_identity", label: "Identity" },
  { id: "get_account_status", label: "Account" },
  { id: "fetch_tier_docs", label: "Policy search" },
  { id: "execute_action", label: "Actions" },
];

/** Demo controls for resilience: inject tool failures, LLM outages and a vector store outage. */
export function FaultPanel({ open, onClose }: { open: boolean; onClose: () => void }) {
  const [token, setToken] = useState("");
  const [note, setNote] = useState<string | null>(null);
  const run = async (label: string, fn: () => Promise<unknown>) => {
    try {
      await fn();
      setNote(`✓ ${label}`);
    } catch (e) {
      setNote(`✗ ${label}: ${e instanceof Error ? e.message : "failed"}`);
    }
  };
  if (!open) return null;
  return (
    <div className="absolute right-4 top-16 z-40 w-[340px] rounded-xl border border-stone-200 bg-white p-4 text-sm shadow-xl">
      <div className="mb-3 flex items-center justify-between">
        <div className="font-semibold text-stone-900">Simulate failures</div>
        <button onClick={onClose} className="text-stone-400 hover:text-stone-700" aria-label="Close">✕</button>
      </div>
      <label className="mb-3 block text-xs text-stone-500">
        Admin token (if the server sets one)
        <input value={token} onChange={(e) => setToken(e.target.value)} type="password"
          className="mt-1 w-full rounded-md border border-stone-200 px-2 py-1 text-sm" />
      </label>

      <div className="mb-1 text-xs font-semibold uppercase tracking-wide text-stone-400">Next tool call fails</div>
      <div className="mb-3 grid grid-cols-2 gap-1.5">
        {TOOLS.map((t) => (
          <button key={t.id} onClick={() => run(`${t.label} will fail once`, () => forceToolFault(token, t.id, "error"))}
            className="rounded-md border border-stone-200 px-2 py-1.5 text-left text-xs hover:border-amber-400 hover:bg-amber-50">
            {t.label}: error
          </button>
        ))}
        <button onClick={() => run("Account will time out once", () => forceToolFault(token, "get_account_status", "timeout"))}
          className="col-span-2 rounded-md border border-stone-200 px-2 py-1.5 text-left text-xs hover:border-amber-400 hover:bg-amber-50">
          Account: timeout (6 s)
        </button>
        <button onClick={() => run("Actions fail 50% of the time", () => setToolFailRate(token, "execute_action", 0.5))}
          className="col-span-2 rounded-md border border-stone-200 px-2 py-1.5 text-left text-xs hover:border-amber-400 hover:bg-amber-50">
          Actions: flaky (50% failure rate)
        </button>
      </div>

      <div className="mb-1 text-xs font-semibold uppercase tracking-wide text-stone-400">LLM</div>
      <div className="mb-3 grid grid-cols-2 gap-1.5">
        {[
          ["primary_timeout", "Primary times out"],
          ["primary_rate_limit", "Primary 429"],
          ["provider_down", "Groq down"],
          ["all_down", "All models down"],
        ].map(([id, label]) => (
          <button key={id} onClick={() => run(label, () => setLLMFault(token, id))}
            className="rounded-md border border-stone-200 px-2 py-1.5 text-xs hover:border-amber-400 hover:bg-amber-50">
            {label}
          </button>
        ))}
      </div>

      <div className="mb-1 text-xs font-semibold uppercase tracking-wide text-stone-400">Vector store</div>
      <button onClick={() => run("Qdrant marked down: keyword fallback", () => setVectorFault(token, true))}
        className="mb-3 w-full rounded-md border border-stone-200 px-2 py-1.5 text-left text-xs hover:border-amber-400 hover:bg-amber-50">
        Qdrant down → BM25 fallback
      </button>

      <button onClick={() => run("All faults cleared", () => clearFaults(token))}
        className="w-full rounded-md bg-stone-900 px-2 py-1.5 text-xs font-medium text-white hover:bg-stone-700">
        Clear all
      </button>
      <button onClick={() => run("Demo data reset: refunds and plan changes undone, failures cleared", () => resetDemo(token))}
        className="mt-1.5 w-full rounded-md border border-stone-300 px-2 py-1.5 text-xs font-medium text-stone-700 hover:bg-stone-100">
        Reset demo data
      </button>
      {note && <p className="mt-2 text-xs text-stone-500">{note}</p>}
    </div>
  );
}
