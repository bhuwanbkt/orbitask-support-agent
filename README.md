# Orbitask Support Agent

A customer-support AI agent for **Orbitask**, a fictional project-management SaaS. Customers can **chat or talk** to
*Orbi*, who answers policy questions from the published help docs, looks up their account, and makes account changes
(refunds, plan changes, seats, renewals). Orbi always verifies who they are first and always asks before changing
anything.

- **Live demo:** https://orbitask-support.vercel.app (frontend on Vercel, backend on Google Cloud Run; the first
  request after an idle period may take a few seconds while the server starts)
- **Video walkthrough:** _coming soon_

<p>
<img alt="CI" src="https://img.shields.io/badge/CI-lint%20%C2%B7%20562%20tests%20%C2%B7%20retrieval%20gates%20%C2%B7%20agent%20eval-2ea44f">
</p>

---

## What it does

| | |
|---|---|
| **Streaming chat** | Answers appear token by token, with clickable source chips for every policy cited. |
| **Real-time voice** | Talk to Orbi in the browser, with live transcripts, a waveform, interruptions ("wait, how much is it?"), a goodbye that hangs up, and a check-in after silence. Two voices: **Deepgram** (streaming speech-to-text, the agent, Aura-2 voice) by default, and **Gemini 3.1 Live** (speech-to-speech). |
| **One memory across chat and voice** | Type your email during a call and the voice knows it; a refund previewed by voice can be confirmed in chat. |
| **Grounded answers (RAG)** | 18 policy documents, chunked by heading, in Qdrant with a tier filter (Free / Pro / Enterprise). Answers cite their sources, and a second check rejects drafts that aren't backed by them. |
| **Account actions, decided in code** | Refunds, upgrades, seats, renewals, downgrades, SLA credits and password resets. Eligibility and amounts come from deterministic business rules, never the model. Money moves only after an explicit "yes" (by voice, the exact phrase "yes, refund it"). |
| **Confidence and escalation** | If the docs don't clearly cover a question, Orbi says so and offers a human instead of guessing. Refunds over $500 and Enterprise changes go to the right team with a ticket number. |
| **Observability drawer** | Every reply can be inspected: each step of the agent, retrieval scores, the policy check, every model call with its prompt trace, latency, tokens and cost, and for voice what the customer said versus what the agent answered. Prompts are shown on purpose for this demo; a production deployment would show them to admins only. |
| **Sessions that end safely** | Verification lasts 60 minutes after the last activity. When a call ends or the customer says goodbye, anything waiting for a "yes" is cancelled and the app offers **End session**. Silence on a call, or 10 idle minutes in a verified chat, closes the session automatically, and "New session" in one tab resets every open tab. |
| **Reply language** | Answers in English, Hindi, Nepali or Spanish (picker in the top bar), in chat and voice. Policy facts, amounts and invoice numbers stay exact. |
| **Resilience** | Main model → smaller fallback → backup provider; a circuit breaker for exhausted quotas; keyword search if the vector database is down; tool retries; a **Simulate failures** panel to show all of it live. |

### Try it

Pick a demo customer from the top bar, or type their details when Orbi asks:

| Customer | Email · workspace | Try |
|---|---|---|
| Maya, Owner, Pro annual (9 days ago) | `maya@brightline.example` · `WS-104233` | "I want a refund" → $360 preview → "yes" |
| Priya, Billing Admin, Pro annual (40 days) | `priya@acmerobotics.example` · `WS-218840` | refund over $500 → billing team + ticket |
| Leo, Member | `leo@brightline.example` · `WS-104233` | refund → refused on role |
| Sam, Pro monthly with a duplicate charge | `sam@northpeak.example` · `WS-330972` | "I was charged twice" |
| Jo, Free | `jo@pixelpals.example` · `WS-608551` | "Upgrade us to Pro" |
| Bill, Enterprise in grace period | `bill@initech.example` · `WS-812990` | "Add 5 seats" → blocked |

All companies, people, prices and policies are fictional (`.example` domains). Actions really change the mock data
(after Maya's refund she's on Free). It resets when the server restarts, or with
**Reset demo data** in the Simulate failures panel.

On the live demo, the **Simulate failures** panel needs the admin token (`APP_ADMIN_TOKEN`), so visitors can't break
the demo for others; locally it works without one.

---

## Architecture

```mermaid
flowchart LR
  subgraph Browser["Browser (Next.js)"]
    Chat["Chat UI<br/>SSE stream"]
    Voice["Voice client<br/>mic 24 kHz PCM · playback"]
    Drawer["Observability drawer"]
  end

  subgraph API["Backend (FastAPI)"]
    ChatAPI["/api/chat (SSE)"]
    VoiceWS["/api/voice (WebSocket relay)"]
    Agent["LangGraph agent"]
    Rules["Business rules<br/>refunds · plans · seats"]
    Sessions[("Sessions<br/>Redis / memory")]
  end

  Qdrant[("Qdrant<br/>policy chunks")]
  LLM["LLMs<br/>Groq gpt-oss-120b → 20b → Gemini Flash-Lite"]
  DG["Deepgram<br/>Nova-3 streaming STT · Aura-2 TTS"]
  GL["Gemini 3.1 Live"]

  Chat --> ChatAPI --> Agent
  Voice <--> VoiceWS
  VoiceWS <--> DG
  VoiceWS <--> GL
  VoiceWS --> Agent
  Agent --> Rules
  Agent --> Qdrant
  Agent --> LLM
  Agent <--> Sessions
  ChatAPI --> Drawer
```

API keys stay on the server: the browser only ever talks to our backend, which relays voice to the provider.

### The agent: a fixed graph, not a free-roaming tool loop

```mermaid
flowchart LR
  U[understand] -->|greeting / off-topic / repeat / goodbye| R[respond]
  U -->|question| RT[retrieve]
  U -->|account question or action| V[verify]
  V -->|not verified: ask for details| R
  V --> A[account status]
  A --> RT
  RT -->|action| ACT[act: preview / run / escalate]
  RT --> R
  ACT --> R
  R --> G[ground: number check + LLM judge]
  G --> E((end))
```

The model **routes and writes**; code **verifies, decides and checks**:

- **understand:** a small model classifies the message (question, account action, confirmation…). Deterministic
  rules catch the cases a model shouldn't decide: "yes" / "no" to a waiting change, hedged answers ("yes but only
  half"), goodbye, repeat requests, someone else's details, pasted card numbers.
- **verify:** email plus workspace ID or invoice number. Three attempts, then a 30-minute lock and a human handoff.
  New details for a different account end the current verification first.
- **retrieve:** Qdrant search, filtered to the customer's tier.
- **act:** business rules decide eligibility and amount. Anything that moves money is **previewed** and runs only
  after a clear yes, then once (idempotency key).
- **ground:** numbers in the answer must appear in the sources or the action result, and an LLM judge checks the
  rest. A failed draft is replaced by the exact rule result, or withheld with an offer of a human.

A fixed graph means identity is always checked before account data, the grounding check can't be skipped, and
every step shows up as a named row in the UI and traces.

### Voice

Both voices follow one behaviour spec (`backend/app/voice/conversation.py`): the same greeting with an AI disclosure,
interruptions, echo filtering, goodbye, "hold on", typed messages during a call, and the silence check.

| | **Deepgram (default)** | **Gemini 3.1 Live** |
|---|---|---|
| How | Streaming Nova-3 transcription → agent → Aura-2 voice (`voice/cascade.py`, `voice/deepgram_pipeline.py`) | Speech-to-speech model that calls the agent as a tool (`voice/gemini_live.py`) |
| Who answers | **The agent, every time:** every sentence goes to it | The model decides when to call the agent; relay-side safety nets cover the turns where it answers alone |
| End of turn | Deepgram endpointing (400 ms), plus ~1 s more after an unfinished phrase ("what is my…") | Gemini's own voice activity detection |
| Strength | Predictable; behaves exactly like chat | Best at hearing accents and names |

Why Deepgram is the default: in live testing, Gemini sometimes answered on its own, repeated or reworded answers, or
read its tool call aloud. The safety nets caught each case (money was never at risk), but the cascade never has the
problem in the first place. Money confirmations by voice are checked against the **customer's own transcript**, so a
model can't turn a bare "yes" into "yes, refund it".

### Retrieval (RAG)

- **Corpus:** 18 policy documents in `data/policies/` (plans, refunds, billing, SLA, security, troubleshooting…),
  including a superseded refund policy kept for charges made before the new one.
- **Chunking:** split on headings with the full heading path ("Refund Policy > Pro annual plans"), packed to about
  450 tokens with 60 tokens of overlap. Tables are never split mid-row. Each chunk is embedded with its document and
  section title, so a table row stays meaningful on its own. Per-section `<!-- tiers: … -->` markers narrow which
  plans a section applies to. The result is 143 chunks.
- **Embeddings:** `BAAI/bge-small-en-v1.5` via fastembed. It runs locally, needs no key, and costs nothing.
- **Tier filter inside Qdrant:** another tier's policy text never reaches the prompt.
- **Confidence needs two signals:** cosine similarity ≥ 0.55 **and** keyword coverage ≥ 0.40. The retrieval eval
  showed that similarity alone overlaps (off-topic 0.61–0.74, covered 0.69–0.93); keyword coverage separates them.
- **Fallback:** if Qdrant or the embedder is down, BM25 keyword search with a stricter bar, and the drawer says so.

---

## Run it locally

Requirements: Python 3.11+ with [uv](https://docs.astral.sh/uv/), Node 20+, and free API keys for
[Groq](https://console.groq.com/keys) (chat), [Deepgram](https://console.deepgram.com) (voice; free credit, no card)
and optionally [Gemini](https://aistudio.google.com/apikey) (second voice and LLM backup).

```bash
make install        # backend (uv sync --extra dev) + frontend (npm install)
make env            # creates .env from .env.example. Add your keys
make dev            # API on :8000, app on http://localhost:3000
```

Qdrant and sessions run in memory by default: the policies are ingested at startup, and no extra services are needed.
For a production-like stack with real Qdrant and Redis containers:

```bash
docker compose -f docker-compose.yml -f docker-compose.full.yml up --build
```

Every setting is documented in [`.env.example`](.env.example). Useful commands:

| | |
|---|---|
| `make test` | backend tests |
| `make lint` | ruff + mypy |
| `make ingest` | chunk the policies and load them into Qdrant (`QDRANT_URL`) |
| `cd backend && uv run python -m app.llm_check` | checks that each chat model (main, fallback, backup) answers |
| `cd backend && uv run python -m evals.run retrieval --gate` | retrieval quality gate |
| `cd backend && uv run python -m evals.run agent --gate` | agent eval with real model calls (needs `GROQ_API_KEY`) |

## Deployment

The live demo runs on free tiers, and every push to `main` redeploys both halves:

| Part | Where | Notes |
|---|---|---|
| Frontend | Vercel | Root directory `frontend`; `NEXT_PUBLIC_API_URL` points at the backend |
| Backend | Google Cloud Run | Built from the root `Dockerfile` by Cloud Build on each push; 2 GiB, 1 instance max, scales to zero; 60-minute request timeout and session affinity for voice WebSockets |
| Vector database | Qdrant Cloud (free cluster) | Loaded once with `make ingest`; run it again after changing `data/policies/` |
| Sessions | Upstash Redis (free) | `REDIS_URL`; chat and voice share one session record |

Secrets (model keys, `REDIS_URL`, `QDRANT_API_KEY`, `APP_ADMIN_TOKEN`) are Cloud Run variables and never reach the
browser. `APP_CORS_ORIGINS` lists the Vercel domain. Each visitor gets 20 messages or calls a minute and 100 a day,
and voice calls are capped at 5 minutes on the live demo (`RATE_LIMIT_PER_DAY`, `VOICE_MAX_MINUTES_PER_SESSION`).
When a free quota runs out, chat falls back to the next model and voice ends the call with a message; nothing is
billed.

---

## Testing and evaluation

| Layer | What | Where |
|---|---|---|
| **562 tests** | business rules, verification and lockout, account switching, chunking, routing rules, grounding, voice behaviour (echo, goodbye, streaming turns, interruptions), prompt-version lock, `.env.example` ↔ settings sync | `backend/tests/` |
| **Invariants** | for every customer × role × action: nothing changes before a confirmed preview, only the verified workspace can change, only Owners and Billing Admins change billing, a repeated confirmation changes nothing; unverified customers can never act; secrets are always redacted | `tests/test_invariants.py` |
| **Retrieval eval** | 30 covered + 6 not-covered questions: Hit@5 100%, MRR 0.98, not-covered rejected 100%, covered wrongly rejected 0% (keyword fallback: Hit@5 100%, MRR 0.87) | `evals/datasets/retrieval.jsonl` |
| **Agent eval** | 23 scripted conversations against the real model, gated on pass rate ≥ 85% and groundedness ≥ 95% | `evals/datasets/agent.jsonl` |
| **CI** | every push: lint, types, tests, both retrieval gates, frontend type-check and build; agent eval when prompts or agent code change | `.github/workflows/ci.yml` |
| **Edge-case log** | about 145 cases (confirmations, verification, account switching, abuse, failures, voice), each with where it's enforced and which test pins it. Many come from live chat and voice testing | [`docs/edge-cases.md`](docs/edge-cases.md) |

Prompts are versioned files (`backend/prompts/<name>/vN.md`) pinned by a lock file, so a change is a new version
that can be canaried (`PROMPT_VERSIONS=answer=v2+v3:10%`) and compared in the agent eval.

---

## Design decisions and trade-offs

- **Rules in code, words from the model.** Eligibility, amounts, roles and identity are deterministic and
  unit-tested; the model never decides them. The cost is less flexibility (a new policy needs a code change), in
  exchange for a support agent that can't be talked into a refund.
- **Preview, then a clear yes.** Every money action shows exactly what will happen and waits. Hedged or late answers
  ("yes but…", or yes after 15 minutes) run nothing. By voice, the customer must say the action ("yes, refund it").
- **Escalations use the rule's exact words.** When something goes to a human team, the reply is the business rule's
  message plus the ticket number, never a model draft.
- **Free tiers by default.** Groq gpt-oss models for chat (the smaller 20b handles routing and the policy check to
  save quota), Gemini Flash-Lite as a backup from another provider, local embeddings, and Deepgram's free credit.
  The circuit breaker skips a model whose daily quota is used up instead of retrying it on every message.
- **Voice: predictability over naturalness.** The cascade (Deepgram) is the default because every sentence reaches
  the agent. Gemini Live is kept for its better hearing, with code-level safety nets.
- **Removed on purpose:** OpenAI Realtime and Grok voice relays (paid, never exercised, no safety nets), a Groq voice
  (its free speech quota lasted about one call a day), and Gemini 2.5 Live (superseded).

### Known limits

- **Locally, sessions are in memory** unless `REDIS_URL` is set, so a restart forgets conversations. The live demo
  uses Redis. The per-visitor rate limits are counted in the server's memory, which is fine with one instance.
- **Keyword-fallback margin is small:** the weakest covered question scores 0.41 against a 0.40 bar. It passes the
  gate, but adding more policy wording or synonyms would widen it.
- **Gemini Live is a preview model:** occasionally it answers without calling the agent. The safety nets correct it,
  but the call can feel clumsier than on Deepgram.
- **OpenAI as chat model and embeddings** is supported in configuration but hasn't been run end to end; Groq,
  Gemini and fastembed are the tested setup.
- **Cold starts on the live demo:** the backend scales to zero when idle. A fresh instance answers immediately but
  uses keyword search until the embedding model has loaded (it can take a few minutes, because Cloud Run gives little
  CPU between requests); the health endpoint shows `retrieval.state`. Instance-based billing would remove this.

### Next steps

- More voice providers: any speech-to-text + text-to-speech service plugs into `voice/cascade.py` by implementing
  `transcribe` and `synthesize`.
- A shared speech-to-speech layer: move Gemini's safety nets out of `gemini_live.py` so other realtime models
  (e.g. OpenAI Realtime) get the same guarantees through a small adapter.
- Deepgram's streaming text-to-speech, to start speaking before the whole sentence is synthesized.
- Re-ingest automatically: a CI job that runs `make ingest` whenever `data/policies/` changes on `main`.
- Move deployment secrets from plain Cloud Run variables to Secret Manager.

---

## Repository layout

```
backend/
  app/
    agent/      LangGraph graph, routing rules, grounding check, prompt registry
    api/        FastAPI app: chat (SSE), voice (WebSocket), health, demo personas, failure injection
    rag/        chunking, Qdrant store, BM25 fallback, ingest
    tools/      CRM, identity verification, account status, actions and business rules
    voice/      shared behaviour spec, cascade session, Deepgram, Gemini Live
    llm.py      model chain with retries, fallback, backup and circuit breaker
  prompts/      versioned prompts + lock file
  evals/        retrieval and agent evals with quality gates
  tests/
frontend/       Next.js app: chat, voice, observability drawer, failure panel
data/
  policies/     the policy corpus (markdown + frontmatter)
  mock/         demo customers and workspaces
docs/
  edge-cases.md
scripts/        migrate_env.py: brings an old .env up to date with .env.example
Dockerfile      backend image (used by Cloud Run and docker compose)
docker-compose.yml, docker-compose.full.yml
Makefile        install, env, dev, test, lint, ingest
```
