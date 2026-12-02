"use client";

import { useEffect, useState } from "react";

import { getPersonas } from "@/lib/api";
import type { Persona } from "@/lib/types";

const TIER_STYLE: Record<string, string> = {
  free: "bg-stone-100 text-stone-600",
  pro: "bg-teal-50 text-teal-700",
  enterprise: "bg-indigo-50 text-indigo-700",
};

/** Demo customers for reviewers: one click fills the verification details into the composer. */
export function PersonaPanel({ open, onClose, onUse }: { open: boolean; onClose: () => void; onUse: (text: string) => void }) {
  const [personas, setPersonas] = useState<Persona[]>([]);
  const [error, setError] = useState(false);
  useEffect(() => {
    if (open && personas.length === 0) getPersonas().then(setPersonas).catch(() => setError(true));
  }, [open, personas.length]);
  if (!open) return null;
  return (
    <div className="absolute left-4 top-16 z-40 max-h-[75vh] w-[380px] overflow-y-auto rounded-xl border border-stone-200 bg-white p-4 text-sm shadow-xl">
      <div className="mb-1 flex items-center justify-between">
        <div className="font-semibold text-stone-900">Demo customers</div>
        <button onClick={onClose} className="text-stone-400 hover:text-stone-700" aria-label="Close">✕</button>
      </div>
      <p className="mb-3 text-xs text-stone-500">Fictional accounts. Click a member to paste their verification details.</p>
      {error && <p className="text-xs text-amber-700">Couldn't load personas from the API.</p>}
      <ul className="space-y-2">
        {personas.map((p) => (
          <li key={p.workspace_id} className="rounded-lg border border-stone-200 p-2.5">
            <div className="flex items-center justify-between gap-2">
              <span className="font-medium text-stone-900">{p.workspace_name}</span>
              <span className="flex gap-1">
                <span className={`rounded px-1.5 py-0.5 text-[11px] ${TIER_STYLE[p.tier] ?? ""}`}>{p.tier}</span>
                {p.contract_status && (
                  <span className="rounded bg-amber-50 px-1.5 py-0.5 text-[11px] text-amber-800">{p.contract_status.replace(/_/g, " ")}</span>
                )}
              </span>
            </div>
            <p className="mt-1 text-xs text-stone-500">{p.scenario}</p>
            <div className="mt-1.5 flex flex-wrap gap-1">
              {p.members.map((m) => (
                <button
                  key={m.email}
                  onClick={() => {
                    onUse(`${m.email} ${p.workspace_id}`);
                    onClose();
                  }}
                  className="rounded-md border border-stone-200 px-2 py-1 text-xs text-stone-700 hover:border-teal-500 hover:text-teal-700"
                >
                  {m.name} · {m.role.replace("_", " ")}
                </button>
              ))}
            </div>
          </li>
        ))}
      </ul>
    </div>
  );
}
