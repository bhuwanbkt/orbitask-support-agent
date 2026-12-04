import type { AgentEvent, Health, Mode, Persona } from "./types";

export const API_URL = (process.env.NEXT_PUBLIC_API_URL ?? "http://localhost:8000").replace(/\/$/, "");
export const WS_URL = API_URL.replace(/^http/, "ws");

async function json<T>(path: string, init?: RequestInit): Promise<T> {
  const res = await fetch(`${API_URL}${path}`, {
    ...init,
    headers: { "Content-Type": "application/json", ...(init?.headers ?? {}) },
  });
  if (!res.ok) throw new Error(`${res.status} ${res.statusText}`);
  return (await res.json()) as T;
}

export const getHealth = () => json<Health>("/api/health");
export const getPersonas = () => json<Persona[]>("/api/demo/personas");
export const createSession = () => json<{ session_id: string }>("/api/sessions", { method: "POST" });
/** Signs the customer out on the server: clears their verification and anything waiting on it. */
export const endSession = (sessionId: string) =>
  json<{ ended: boolean }>(`/api/sessions/${encodeURIComponent(sessionId)}/end`, { method: "POST" });

/**
 * Streams one chat turn. EventSource only supports GET, so this reads the
 * SSE response body from a POST with fetch and parses events by hand.
 */
export async function streamChat(
  args: { sessionId: string; message: string; mode: Mode; language?: string },
  onEvent: (event: AgentEvent) => void,
  signal?: AbortSignal,
): Promise<void> {
  const res = await fetch(`${API_URL}/api/chat`, {
    method: "POST",
    signal,
    headers: {
      "Content-Type": "application/json",
      Accept: "text/event-stream",
    },
    body: JSON.stringify({ session_id: args.sessionId, message: args.message, mode: args.mode, language: args.language }),
  });
  if (!res.ok || !res.body) throw new Error(res.status === 429 ? "rate_limited" : `HTTP ${res.status}`);

  const reader = res.body.getReader();
  const decoder = new TextDecoder();
  let buffer = "";
  for (;;) {
    const { value, done } = await reader.read();
    if (done) break;
    buffer += decoder.decode(value, { stream: true }).replace(/\r\n/g, "\n");
    let boundary: number;
    while ((boundary = buffer.indexOf("\n\n")) !== -1) {
      const raw = buffer.slice(0, boundary);
      buffer = buffer.slice(boundary + 2);
      const data = raw
        .split("\n")
        .filter((l) => l.startsWith("data:"))
        .map((l) => l.slice(5).trimStart())
        .join("\n");
      if (!data) continue;
      try {
        onEvent(JSON.parse(data) as AgentEvent);
      } catch {
        /* ignore malformed keep-alives */
      }
    }
  }
}

// ---- failure injection (demo controls) ----

function adminHeaders(token: string): HeadersInit {
  return token ? { "X-Admin-Token": token } : {};
}

export const getFaults = (token: string) =>
  json<{ tools: Record<string, { fail_rate: number; forced_pending: string[] }>; llm: string; vector_down: boolean }>(
    "/api/admin/faults",
    { headers: adminHeaders(token) },
  );

export const forceToolFault = (token: string, tool: string, mode: "error" | "timeout" | "rate_limit") =>
  json("/api/admin/faults", {
    method: "POST",
    headers: adminHeaders(token),
    body: JSON.stringify({ tool, mode, force_next: 1 }),
  });

export const setToolFailRate = (token: string, tool: string, fail_rate: number) =>
  json("/api/admin/faults", { method: "POST", headers: adminHeaders(token), body: JSON.stringify({ tool, fail_rate }) });

export const setLLMFault = (token: string, simulate: string) =>
  json("/api/admin/faults/llm", { method: "POST", headers: adminHeaders(token), body: JSON.stringify({ simulate }) });

export const setVectorFault = (token: string, down: boolean) =>
  json("/api/admin/faults/vector", { method: "POST", headers: adminHeaders(token), body: JSON.stringify({ down }) });

export const clearFaults = (token: string) =>
  json("/api/admin/faults", { method: "DELETE", headers: adminHeaders(token) });

/** Restores the demo customers (undoes refunds, plan changes, seats) and clears all simulated failures. */
export const resetDemo = (token: string) =>
  json("/api/admin/demo/reset", { method: "POST", headers: adminHeaders(token) });
