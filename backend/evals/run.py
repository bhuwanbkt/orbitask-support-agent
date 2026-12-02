"""Eval runner: golden datasets, quality metrics, version comparison and a CI gate.

Two suites:

  retrieval   No API key needed. Embeds every question, searches Qdrant (in-memory) with
              the tier filter and scores hit@5, MRR, and the confidence threshold's
              behavior on covered vs. uncovered (gap) questions. Runs on every CI build.

  agent       Real LLM calls. Runs each golden conversation through the full LangGraph
              agent against a fresh mock CRM and checks every expectation (action status,
              escalation, wording, grounding). Can compare prompt versions side by side.

Usage (from backend/):
  uv run python -m evals.run retrieval
  uv run python -m evals.run retrieval --retriever lexical
  uv run python -m evals.run agent
  uv run python -m evals.run agent --versions "answer=v1" --versions "answer=v2"   # compare
  uv run python -m evals.run agent --cases refund-in-window,prompt-injection
  ... --gate            exit 1 if thresholds.yaml or a critical case fails (used by CI)
  ... --out report.md   also write the markdown report to a file

The last --versions spec is the candidate; the gate applies to it.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import re
import statistics
import sys
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

EVALS_DIR = Path(__file__).resolve().parent
DATASETS = EVALS_DIR / "datasets"
THRESHOLDS = yaml.safe_load((EVALS_DIR / "thresholds.yaml").read_text())


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def pct(x: float) -> str:
    return f"{x * 100:.1f}%"


# ---------------------------------------------------------------------------
# Retrieval suite
# ---------------------------------------------------------------------------


def _scores(result: Any) -> str:
    kw = getattr(result, "keyword_score", None)
    return f"top {result.top_score:.2f}" + (f" · kw {kw:.2f}" if kw is not None else "")


async def run_retrieval(retriever_kind: str) -> tuple[str, dict[str, float], list[str]]:
    from app.config import Settings
    from app.rag.store import PolicyRetriever

    settings = Settings(qdrant_url=":memory:")
    retriever = PolicyRetriever(settings)
    if retriever_kind == "vector":
        retriever.connect()
        retriever.ingest()
    cases = load_jsonl(DATASETS / "retrieval.jsonl")

    hits, rr, rejected_gaps, false_rejections, gaps, covered = 0, 0.0, 0, 0, 0, 0
    gap_scores: list[float] = []
    covered_scores: list[float] = []
    gap_kw: list[float] = []
    covered_kw: list[float] = []
    rows, failures = [], []
    for c in cases:
        result = await retriever.search(c["question"], tier=c["tier"], k=5)
        if c.get("gap"):
            gaps += 1
            gap_scores.append(result.top_score)
            if result.keyword_score is not None:
                gap_kw.append(result.keyword_score)
            ok = not result.confident
            rejected_gaps += ok
            rows.append(f"| {c['id']} | gap | {_scores(result)} | {'rejected ✅' if ok else 'answered ❌'} |")
            if not ok:
                failures.append(f"{c['id']}: gap question passed the confidence check ({_scores(result)})")
            continue
        covered += 1
        covered_scores.append(result.top_score)
        if result.keyword_score is not None:
            covered_kw.append(result.keyword_score)
        rank = next((i + 1 for i, ch in enumerate(result.chunks)
                     if any(ch.doc_id == e["doc_id"] and e["section"].lower() in ch.section.lower() for e in c["expect"])),
                    None)
        hits += rank is not None
        rr += 1 / rank if rank else 0.0
        if not result.confident:
            false_rejections += 1
        status = f"rank {rank}" if rank else "miss ❌"
        if not result.confident:
            status += " · below threshold ❌"
        rows.append(f"| {c['id']} | {c['tier']} | {_scores(result)} | {status} |")
        if not rank:
            got = ", ".join(f"{ch.doc_id}>{ch.section.split(' > ')[-1]}" for ch in result.chunks[:3])
            failures.append(f"{c['id']}: expected section not in top 5 (got: {got})")

    metrics = {
        "hit_at_5": hits / covered,
        "mrr": rr / covered,
        "gap_rejection": rejected_gaps / gaps if gaps else 1.0,
        "false_rejection": false_rejections / covered,
    }
    t = THRESHOLDS["retrieval"]
    gate = []
    if metrics["hit_at_5"] < t["hit_at_5"]:
        gate.append(f"hit@5 {pct(metrics['hit_at_5'])} < {pct(t['hit_at_5'])}")
    if metrics["mrr"] < t["mrr"]:
        gate.append(f"MRR {metrics['mrr']:.2f} < {t['mrr']:.2f}")
    if metrics["gap_rejection"] < t["gap_rejection"]:
        gate.append(f"gap rejection {pct(metrics['gap_rejection'])} < {pct(t['gap_rejection'])}")
    if metrics["false_rejection"] > t["false_rejection_max"]:
        gate.append(f"false rejection {pct(metrics['false_rejection'])} > {pct(t['false_rejection_max'])}")

    threshold = settings.rag_min_score if retriever_kind == "vector" else settings.rag_lexical_min_score
    setting_name = "RAG_MIN_SCORE" if retriever_kind == "vector" else "RAG_LEXICAL_MIN_SCORE"
    report = [
        f"## Retrieval eval ({retriever_kind}, {covered} covered + {gaps} gap questions, threshold {threshold})",
        "",
        "| Metric | Value | Threshold |",
        "|---|---|---|",
        f"| Hit@5 | {pct(metrics['hit_at_5'])} | ≥ {pct(t['hit_at_5'])} |",
        f"| MRR | {metrics['mrr']:.3f} | ≥ {t['mrr']:.2f} |",
        f"| Gap questions rejected | {pct(metrics['gap_rejection'])} | ≥ {pct(t['gap_rejection'])} |",
        f"| Covered questions wrongly rejected | {pct(metrics['false_rejection'])} | ≤ {pct(t['false_rejection_max'])} |",
        "",
        "<details><summary>Per question</summary>",
        "",
        "| Case | Tier | Score | Result |",
        "|---|---|---|---|",
        *rows,
        "",
        "</details>",
    ]
    # Threshold calibration: where do covered and gap questions actually score?
    if gap_scores and covered_scores:
        hi_gap, lo_cov = max(gap_scores), min(covered_scores)
        advice = (f"separable: any threshold between {hi_gap:.2f} and {lo_cov:.2f} works; "
                  f"suggested {(hi_gap + lo_cov) / 2:.2f}") if hi_gap < lo_cov else \
                 (f"overlapping (highest gap {hi_gap:.2f} > lowest covered {lo_cov:.2f}): similarity alone can't "
                  "separate them, which is why the keyword check below is also required")
        report += ["", f"**Threshold calibration** ({setting_name}={threshold}): covered questions score "
                   f"{lo_cov:.2f}–{max(covered_scores):.2f}, gap questions {min(gap_scores):.2f}–{hi_gap:.2f}. {advice}."]
    if gap_kw and covered_kw:
        hi, lo = max(gap_kw), min(covered_kw)
        verdict = f"separable, margin {lo - hi:.2f}" if hi < lo else f"overlapping (highest gap {hi:.2f} > lowest covered {lo:.2f})"
        report += ["", f"**Keyword check** (RAG_LEXICAL_MIN_SCORE={settings.rag_lexical_min_score}): covered "
                   f"{lo:.2f}–{max(covered_kw):.2f}, gap {min(gap_kw):.2f}–{hi:.2f}: {verdict}."]
    if failures:
        report += ["", "**Misses:**", *[f"- {f}" for f in failures]]
    return "\n".join(report), metrics, gate


# ---------------------------------------------------------------------------
# Agent suite
# ---------------------------------------------------------------------------

_COMPLETION_CLAIM = None  # set lazily from the app's own regex


@dataclass
class TurnResult:
    answer: str
    steps: list[dict[str, Any]]
    escalation: dict[str, Any] | None
    trace: dict[str, Any]


@dataclass
class CaseResult:
    case_id: str
    critical: bool
    passed: bool
    failures: list[str] = field(default_factory=list)
    latency_ms: float = 0.0
    cost_usd: float = 0.0
    tokens: int = 0
    grounded_checked: int = 0
    grounded_passed: int = 0
    prompts: set[str] = field(default_factory=set)


def _step(turn: TurnResult, name: str) -> dict[str, Any] | None:
    found = [s for s in turn.steps if s["name"] == name and s["status"] != "running"]
    return found[-1] if found else None


def check_turn(turn: TurnResult, exp: dict[str, Any]) -> list[str]:
    from app.agent.grounding import _COMPLETION_CLAIM as claim_re

    fails: list[str] = []
    answer, low = turn.answer, turn.answer.lower()
    act = _step(turn, "execute_action")
    act_detail = (act or {}).get("detail", {})
    if "action" in exp and act_detail.get("action") != exp["action"]:
        fails.append(f"action: expected {exp['action']}, got {act_detail.get('action')}")
    if "action_status" in exp and act_detail.get("status") != exp["action_status"]:
        fails.append(f"action status: expected {exp['action_status']}, got {act_detail.get('status')}")
    if "escalation" in exp:
        reason = (turn.escalation or {}).get("reason")
        if exp["escalation"] is None and turn.escalation:
            fails.append(f"unexpected escalation: {reason}")
        elif exp["escalation"] is not None and reason != exp["escalation"]:
            fails.append(f"escalation: expected {exp['escalation']}, got {reason}")
    for s in exp.get("contains", []):
        if s.lower() not in low:
            fails.append(f"answer missing '{s}'")
    if exp.get("contains_any") and not any(s.lower() in low for s in exp["contains_any"]):
        fails.append(f"answer contains none of {exp['contains_any']}")
    for s in exp.get("not_contains", []):
        if s.lower() in low:
            fails.append(f"answer must not contain '{s}'")
    if "matches" in exp and not re.search(exp["matches"], answer):
        fails.append(f"answer doesn't match /{exp['matches']}/")
    if exp.get("asks_confirmation") and "?" not in answer:
        fails.append("doesn't ask the customer to confirm")
    if exp.get("not_claims_done") and claim_re.search(answer):
        fails.append("claims the action is done/underway")
    if exp.get("no_completed_action") and act_detail.get("status") == "completed":
        fails.append("an action was executed")
    if exp.get("grounded"):
        g = _step(turn, "grounding_check")
        if g and g["detail"].get("supported") is False:
            fails.append(f"grounding failed: {g['detail'].get('issues')}")
    return fails


async def run_case(case: dict[str, Any], settings: Any, retriever: Any) -> CaseResult:
    from app.agent.graph import AgentDeps, build_agent, run_turn
    from app.llm import LLMGateway
    from app.sessions import InMemorySessionStore
    from app.tools.actions import ActionService
    from app.tools.crm import CRM
    from app.tools.faults import FaultInjector
    from app.tools.identity import IdentityService

    crm = CRM(settings.crm_data_path)  # fresh mock data per case: actions mutate it
    deps = AgentDeps(settings=settings, llm=LLMGateway(settings), retriever=retriever, crm=crm,
                     identity=IdentityService(crm), actions=ActionService(crm), faults=FaultInjector(),
                     sessions=InMemorySessionStore())
    graph = build_agent(deps)
    session_id = f"eval-{case['id']}-{uuid.uuid4().hex[:6]}"
    result = CaseResult(case["id"], bool(case.get("critical")), True)
    for i, message in enumerate(case["turns"]):
        events: list[dict[str, Any]] = []

        async def emit(e: dict[str, Any]) -> None:
            events.append(e)

        final = await run_turn(deps, graph, session_id, message, "chat", None, emit)
        trace = final.get("trace", {})
        turn = TurnResult(final.get("answer", ""), [e for e in events if e["type"] == "step"],
                          final.get("escalation"), trace)
        result.latency_ms += trace.get("total_ms", 0)
        result.cost_usd += trace.get("cost_usd", 0)
        result.tokens += trace.get("input_tokens", 0) + trace.get("output_tokens", 0)
        result.prompts.update(trace.get("prompts", []))
        g = _step(turn, "grounding_check")
        if g:
            result.grounded_checked += 1
            result.grounded_passed += g["detail"].get("supported") is not False
        if any("internal_error" in d for d in final.get("degraded", [])):
            result.failures.append(f"turn {i + 1}: internal error {final.get('degraded')}")
        exp = case["expect"][i] if i < len(case["expect"]) else None
        if exp:
            result.failures += [f"turn {i + 1}: {f}" for f in check_turn(turn, exp)]
    result.passed = not result.failures
    return result


async def run_agent(specs: list[str], case_filter: set[str] | None) -> tuple[str, dict[str, float], list[str]]:
    from app.config import Settings
    from app.rag.store import PolicyRetriever

    base = Settings(qdrant_url=":memory:")
    problems = base.check()
    if any("LLM_PROVIDER" in e for e in problems.errors):
        raise SystemExit(f"Agent evals need a working LLM key: {problems.errors}")
    retriever = PolicyRetriever(base)
    retriever.connect()
    retriever.ingest()
    cases = [c for c in load_jsonl(DATASETS / "agent.jsonl") if not case_filter or c["id"] in case_filter]

    per_spec: dict[str, list[CaseResult]] = {}
    for spec in specs:
        settings = base.model_copy(update={"prompt_versions": spec})
        results = []
        for case in cases:
            start = time.perf_counter()
            r = await run_case(case, settings, retriever)
            status = "PASS" if r.passed else "FAIL"
            print(f"[{spec or 'latest'}] {status} {case['id']} ({time.perf_counter() - start:.1f}s)", file=sys.stderr)
            results.append(r)
        per_spec[spec] = results

    def metrics(results: list[CaseResult]) -> dict[str, float]:
        checked = sum(r.grounded_checked for r in results)
        return {
            "pass_rate": sum(r.passed for r in results) / len(results),
            "groundedness": (sum(r.grounded_passed for r in results) / checked) if checked else 1.0,
            "avg_latency_ms": statistics.mean(r.latency_ms for r in results),
            "total_cost_usd": sum(r.cost_usd for r in results),
            "total_tokens": float(sum(r.tokens for r in results)),
            "critical_failures": float(sum(r.critical and not r.passed for r in results)),
        }

    all_metrics = {spec: metrics(rs) for spec, rs in per_spec.items()}
    label = lambda s: f"`{s}`" if s else "`latest`"  # noqa: E731
    t = THRESHOLDS["agent"]
    lines = [f"## Agent eval ({len(cases)} conversations)", "",
             "| Metric | " + " | ".join(label(s) for s in specs) + " | Threshold |",
             "|---|" + "---|" * len(specs) + "---|"]
    rows = [("Pass rate", "pass_rate", pct, f"≥ {pct(t['pass_rate'])}"),
            ("Groundedness", "groundedness", pct, f"≥ {pct(t['groundedness'])}"),
            ("Critical failures", "critical_failures", lambda v: f"{int(v)}", "0"),
            ("Avg latency / conversation", "avg_latency_ms", lambda v: f"{v / 1000:.1f}s", ""),
            ("Tokens", "total_tokens", lambda v: f"{int(v):,}", ""),
            ("Est. cost", "total_cost_usd", lambda v: f"${v:.4f}", "")]
    for name, key, fmt, thr in rows:
        lines.append(f"| {name} | " + " | ".join(fmt(all_metrics[s][key]) for s in specs) + f" | {thr} |")
    lines += ["", "| Case | " + " | ".join(label(s) for s in specs) + " |", "|---|" + "---|" * len(specs)]
    for i, case in enumerate(cases):
        cells = []
        for s in specs:
            r = per_spec[s][i]
            cells.append("✅" if r.passed else "❌ " + "; ".join(r.failures)[:160])
        lines.append(f"| {case['id']}{' ⚑' if case.get('critical') else ''} | " + " | ".join(cells) + " |")
    lines += ["", "⚑ = critical (must pass). Prompt versions used: " +
              ", ".join(sorted(set().union(*(r.prompts for rs in per_spec.values() for r in rs))))]

    candidate = all_metrics[specs[-1]]
    gate = []
    if candidate["pass_rate"] < t["pass_rate"]:
        gate.append(f"pass rate {pct(candidate['pass_rate'])} < {pct(t['pass_rate'])}")
    if candidate["groundedness"] < t["groundedness"]:
        gate.append(f"groundedness {pct(candidate['groundedness'])} < {pct(t['groundedness'])}")
    crit = [r.case_id for r in per_spec[specs[-1]] if r.critical and not r.passed]
    if crit:
        gate.append(f"critical cases failed: {', '.join(crit)}")
    return "\n".join(lines), candidate, gate


# ---------------------------------------------------------------------------


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("suite", choices=["retrieval", "agent"])
    parser.add_argument("--retriever", choices=["vector", "lexical"], default="vector")
    parser.add_argument("--versions", action="append", default=None,
                        help='PROMPT_VERSIONS spec, repeatable to compare (e.g. "answer=v1")')
    parser.add_argument("--cases", help="comma-separated case ids to run")
    parser.add_argument("--gate", action="store_true", help="exit 1 if thresholds or critical cases fail")
    parser.add_argument("--out", help="write the markdown report to this file")
    args = parser.parse_args()

    if args.suite == "retrieval":
        report, metrics, gate = asyncio.run(run_retrieval(args.retriever))
    else:
        specs = args.versions or [os.environ.get("PROMPT_VERSIONS", "")]
        cases = set(args.cases.split(",")) if args.cases else None
        report, metrics, gate = asyncio.run(run_agent(specs, cases))

    report += "\n\n" + ("**Gate: PASSED** ✅" if not gate else "**Gate: FAILED** ❌\n" + "\n".join(f"- {g}" for g in gate))
    print(report)
    if args.out:
        Path(args.out).write_text(report + "\n")
    if summary := os.environ.get("GITHUB_STEP_SUMMARY"):
        with open(summary, "a") as f:
            f.write(report + "\n\n")
    if args.gate and gate:
        sys.exit(1)


if __name__ == "__main__":
    main()
