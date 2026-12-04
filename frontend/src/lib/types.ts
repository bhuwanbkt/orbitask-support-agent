export type Mode = "chat" | "voice";

export interface StepEvent {
  id: string;
  name: string;
  label: string;
  status: "running" | "done" | "failed" | "skipped";
  started_ms: number;
  latency_ms: number | null;
  detail: Record<string, unknown>;
}

export interface LLMCall {
  purpose: string;
  model: string;
  provider: string;
  latency_ms: number;
  input_tokens: number;
  output_tokens: number;
  cost_usd: number;
  fallback_used: boolean;
  ttft_ms: number | null;
  prompt_preview: { role: string; content: string }[];
  error: string | null;
  prompt_ref?: string | null;
}

export interface Source {
  ref: string;
  chunk_id: string;
  doc_id: string;
  title: string;
  section: string;
  score: number;
  text: string;
}

export interface RetrievalInfo {
  query?: string;
  tier_filter?: string;
  method?: string;
  top_score?: number;
  threshold?: number;
  /** Vector mode: the second check (keyword coverage of the same query) and its bar. */
  keyword_score?: number | null;
  keyword_threshold?: number;
  confident?: boolean;
  error?: string | null;
  hits?: { chunk_id: string; section: string; score: number }[];
}

export interface TraceSummary {
  trace_id: string;
  total_ms: number;
  ttft_ms: number | null;
  input_tokens: number;
  output_tokens: number;
  cost_usd: number;
  llm_calls: LLMCall[];
  prompts?: string[];
  steps: StepEvent[];
  retrieval: RetrievalInfo;
}

export interface Escalation {
  team: string | null;
  ticket_id: string | null;
  reason: string;
}

export interface Identity {
  name: string;
  workspace_id?: string;
  workspace_name: string;
  role: string;
  method: string;
  masked_email?: string;
}

export interface ToolRetry {
  tool: string;
  attempt: number;
  error: string;
}

export interface ChatMessage {
  id: string;
  role: "user" | "assistant";
  text: string;
  mode: Mode;
  status: "streaming" | "done" | "error";
  steps: StepEvent[];
  retries: ToolRetry[];
  llmCalls: LLMCall[];
  sources: Source[];
  escalation: Escalation | null;
  pending: { action: string; preview?: string } | null;
  trace: TraceSummary | null;
  replacedReason?: string;
  degraded: string[];
  interrupted?: boolean;
  /** Voice turns: what the voice layer did (from the relay), shown in the drawer's Voice section. */
  voice?: VoiceTurn;
  /** Voice turns: the agent's answer as the backend wrote it (the bubble shows the speech transcript). */
  agentAnswer?: string;
  /** Typed during a call: show a loading indicator until Orbi says the reply, then show what she said. */
  spokenOnly?: boolean;
}

export interface VoiceTurn {
  handled_by: "agent" | "voice_model" | "nudge"; // nudge: the relay's "are you still there?"
  request?: string | null;      // exact text the voice model sent to the agent
  heard?: string | null;        // what the customer said, per the speech transcript (decides money confirmations)
  tool_ms?: number | null;      // agent (backend) time
  response_ms?: number | null;  // end of the customer's speech -> first audio back
  interrupted?: boolean;
  call_seconds?: number;
}

export interface VoiceUsage {
  prompt_tokens: number;
  response_tokens: number;
  total_tokens: number;
  call_seconds: number;
  budget_seconds: number;
  model: string;
}

export type AgentEvent =
  | ({ type: "start" } & { trace_id: string; mode: Mode })
  | ({ type: "step" } & StepEvent)
  | ({ type: "tool_retry" } & ToolRetry)
  | ({ type: "llm_call" } & LLMCall)
  | { type: "token"; text: string }
  | { type: "replace"; text: string; reason: string; issues?: string[] }
  | { type: "error"; message: string }
  | {
      type: "final";
      answer: string;
      sources: Source[];
      escalation: Escalation | null;
      identity: Identity | null;
      account_tier: string | null;
      pending_action: { action: string; preview?: string } | null;
      degraded: string[];
      trace: TraceSummary;
      /** The customer said goodbye in chat: offer "End session". */
      offer_end_session?: boolean;
    }
  | { type: "ping" };

export interface Persona {
  workspace_id: string;
  workspace_name: string;
  tier: string;
  contract_status: string | null;
  members: { email: string; name: string; role: string }[];
  latest_invoice: string | null;
  scenario: string;
}

export interface Health {
  status: string;
  llm: { primary: string; fallback: string; configured: number };
  retrieval: { state: string; method?: string; points?: number; error?: string };
  voice?: { provider: string; model: string; ready: boolean; available?: string[] };
  sessions: string;
  auth: string;
}
