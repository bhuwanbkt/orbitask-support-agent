# Evals

Golden datasets and a runner that turn "I changed a prompt" into "I changed a prompt, and here's the evidence it's better".

| Suite | Dataset | Needs an API key | What it measures |
|---|---|---|---|
| `retrieval` | `datasets/retrieval.jsonl` (30 covered + 6 gap questions) | No | Hit@5, MRR, and whether the confidence threshold rejects questions the policies don't cover (and only those). Suggests a calibrated threshold. |
| `agent` | `datasets/agent.jsonl` (23 conversations, 13 critical) | Yes (LLM) | End-to-end behavior: action status, escalations, wording, grounding, latency, tokens and cost, per prompt version. |

## Run

From `backend/`:

```bash
uv run python -m evals.run retrieval                      # vector search (Qdrant in-memory + FastEmbed)
uv run python -m evals.run retrieval --retriever lexical  # the BM25 fallback path
uv run python -m evals.run agent                          # latest prompt versions
uv run python -m evals.run agent --versions "answer=v1" --versions "answer=v2"   # side-by-side comparison
uv run python -m evals.run agent --cases refund-in-window,prompt-injection       # a subset
```

Add `--gate` to exit non-zero when `thresholds.yaml` or any critical case fails (CI does this), and `--out report.md` to save the report.

Agent evals make real LLM calls (about 120 per full run). On Groq's free tier, expect a few minutes per run and keep an eye on the daily request limit.

## Changing a prompt with evidence

1. Copy `backend/prompts/answer/v2.md` to `v3.md`, edit it, and write its `changelog` line.
2. `uv run python -m app.agent.prompts --lock`
3. Compare: `uv run python -m evals.run agent --versions "answer=v2" --versions "answer=v3" --out compare.md`
4. Put the table in the PR. CI runs the gate on the candidate.
5. Roll out gradually if you like: `PROMPT_VERSIONS=answer=v2+v3:10%`, then make v3 the default by removing the pin.

## Adding a case

Every production failure worth fixing becomes a new line in `datasets/agent.jsonl`, so the next prompt version is tested against it. Each case has `turns` (customer messages) and `expect` (one object per turn, or `null` to skip). Supported checks:

| Key | Meaning |
|---|---|
| `action`, `action_status` | the `execute_action` step's action and status (`needs_confirmation`, `completed`, `escalated`, `denied`, `declined`) |
| `escalation` | expected escalation reason (`low_confidence`, `human_request`, `verification_locked`, an action name), or `null` for none |
| `contains`, `contains_any`, `not_contains`, `matches` | wording checks on the reply (case-insensitive; `matches` is a regex) |
| `asks_confirmation` | the reply asks a question |
| `not_claims_done` | the reply doesn't say the action is done/underway |
| `no_completed_action` | nothing was executed this turn |
| `grounded` | the grounding check passed |

Mark a case `"critical": true` if it must never fail (money, security, verification).
