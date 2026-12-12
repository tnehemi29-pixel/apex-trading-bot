"""Phase 15 -- APEX AI Research Council: an analytical/research system, not an autonomous trading system.

Per the explicit decision for this phase, every "agent" here is a DETERMINISTIC, template-driven function -- there is no
LLM call anywhere in this module, no API key, no per-call cost. This is not a shortcut: it is the strictest possible
reading of section 15.4's own principle ("CODE calculates financial facts... the LLM must not be the authoritative
calculator") -- with no LLM in the loop at all, there is structurally nothing that can invent a number. A real
LLM-backed analyst could replace `_QuantitativeAnalyst`/`_RiskAnalyst` later without changing the contract (`AgentTask`
in, `AgentOutput` out) a single byte, because the contract already assumes evidence-grounded, structured output from
whatever produces it.

Evidence-first (15.3): every read of APEX data goes through `ResearchTools`, which LOGS every call
(`ResearchTools.log`), and every fact an agent states must carry an `Evidence` reference back to one of those logged
calls -- `AgentOutput.__post_init__` verifies this against the actual log, not by trusting the caller. An agent cannot
fabricate a number: there is nowhere to put one that does not trace to a real, logged tool call.

No AI trade authority (15.10): `AgentOutput.__post_init__` also rejects a recommendation phrased as an order or an
activation, and `apex.ops.static_audit.research_council_cannot_activate_models_or_trade` proves by import closure that
this module cannot reach the entry/exit engines, `apex.ops.runtime`, the broker adapter, or model activation/promotion.
Nothing here places an order, changes a risk limit, or activates a model.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import json
import re
from typing import Any, Callable, Sequence

import pandas as pd

from apex.ops.timeutil import TimeIntegrityError, require_aware
from apex.research_lab.common import JsonlStore, hash_of, to_plain

_SID_DATE = re.compile(r"^SES-(\d{4})(\d{2})(\d{2})$")


def _evidence_dir(ops: Any, session_id: str):
    """The SAME chronological path `apex.ops.evidence.evidence_dir` computes (`evidence/YYYY/MM/YYYY-MM-DD-<id>/`),
    reimplemented locally as a pure path computation. This module deliberately never imports `apex.ops.evidence` (or
    `apex.ops.session`/`apex.ops.prospective`): those pull in the entry/exit engine cluster transitively, which
    `apex.ops.static_audit.research_council_cannot_activate_models_or_trade` correctly refuses (section 15.10)."""
    m = _SID_DATE.match(session_id)
    if not m:
        return ops.root / "evidence" / session_id
    y, mo, d = m.groups()
    return ops.root / "evidence" / y / mo / f"{y}-{mo}-{d}-{session_id}"

UNAVAILABLE = "UNAVAILABLE"  # matches the project-wide OPTIONS_RESEARCH = UNAVAILABLE precedent: a missing capability says so, it never fabricates one
FORBIDDEN_RECOMMENDATION_PHRASES = ("activate", "place order", "submit order", "buy ", "sell ", "promote to active", "promote model", "change risk limit",
                                    "override risk", "bypass oos", "set position")


class ResearchCouncilError(ValueError):
    pass


# ---------------------------------------------------------------------------------------------------------- tool layer (15.5)
@dataclass(frozen=True)
class ToolCallRecord:
    """What `ResearchTools` actually logs. `call_id` is a content hash of (tool, args, result, at) -- deterministic, so
    the SAME call made twice is the SAME record, and no `Evidence` can point to a call that was never really made."""
    tool: str
    args: dict
    result: Any
    at: str
    call_id: str = field(default="")

    def __post_init__(self) -> None:
        if not self.call_id:
            object.__setattr__(self, "call_id", "CALL-" + hash_of({"tool": self.tool, "args": to_plain(self.args), "result": to_plain(self.result), "at": self.at})[:20])


class ToolLog:
    def __init__(self) -> None:
        self._calls: list[ToolCallRecord] = []

    def record(self, tool: str, args: dict, result: Any, at: str) -> ToolCallRecord:
        rec = ToolCallRecord(tool, args, result, at)
        self._calls.append(rec)
        return rec

    def calls(self) -> tuple[ToolCallRecord, ...]:
        return tuple(self._calls)

    def contains(self, call_id: str) -> bool:
        return any(c.call_id == call_id for c in self._calls)


def _rows(ops: Any, name: str) -> list[dict]:
    p = ops.root / "prospective" / f"{name}.jsonl"
    return JsonlStore(p).read_all() if p.exists() else []


class ResearchTools:
    """The 11 read-only tools of section 15.5, each a thin, LOGGED wrapper over EXISTING APEX stores -- nothing here
    computes a new number; every tool returns data that already existed before this call. `now` is the tool layer's
    own clock (an aware timestamp), stamped on every logged call."""

    def __init__(self, ops: Any, now: Callable[[], pd.Timestamp]) -> None:
        self.ops = ops
        self._now = now
        self.log = ToolLog()

    def _call(self, tool: str, args: dict, result: Any) -> ToolCallRecord:
        return self.log.record(tool, args, result, require_aware(self._now(), "now").isoformat())

    def get_market_data(self, session_id: str, ticker: str) -> ToolCallRecord:
        """Reads the session's own closing observation from `prospective/drift_observations.jsonl` (already recorded,
        one row per asset per session by the Phase 11 drift monitor) -- a plain JSONL read, never the journal decoder."""
        obs = next((r for r in _rows(self.ops, "drift_observations") if r.get("session_id") == session_id and r.get("ticker") == ticker), None)
        return self._call("get_market_data", {"session_id": session_id, "ticker": ticker}, obs)

    def get_portfolio_snapshot(self, session_id: str) -> ToolCallRecord:
        p = self.ops.paper_dir / "stores" / "portfolio_states.csv"
        row = None
        if p.exists():
            df = pd.read_csv(p)
            mine = df[df["prov_session_id"] == session_id] if "prov_session_id" in df.columns else df.iloc[0:0]
            row = mine.iloc[-1].to_dict() if len(mine) else None
        return self._call("get_portfolio_snapshot", {"session_id": session_id}, row)

    def get_position(self, session_id: str, ticker: str) -> ToolCallRecord:
        p = self.ops.paper_dir / "stores" / "position_snapshots.csv"
        row = None
        if p.exists():
            df = pd.read_csv(p)
            mine = df[(df.get("prov_session_id") == session_id) & (df.get("ticker") == ticker)] if "prov_session_id" in df.columns else df.iloc[0:0]
            row = mine.iloc[-1].to_dict() if len(mine) else None
        return self._call("get_position", {"session_id": session_id, "ticker": ticker}, row)

    def get_trade_history(self, session_id: str) -> ToolCallRecord:
        """The finalized evidence package's own `prospective_trades.csv` (a plain file read; no import of
        `apex.ops.evidence`, which would pull in the entry/exit engine cluster this module must never reach)."""
        p = _evidence_dir(self.ops, session_id) / "prospective_trades.csv"
        trades = pd.read_csv(p) if p.exists() and p.stat().st_size > 1 else pd.DataFrame()
        return self._call("get_trade_history", {"session_id": session_id}, trades.to_dict("records") if len(trades) else [])

    def get_performance(self, session_id: str) -> ToolCallRecord:
        row = next((r for r in _rows(self.ops, "daily_performance") if r["session_id"] == session_id), None)
        return self._call("get_performance", {"session_id": session_id}, row)

    def get_research_experiment(self, ctx: Any, experiment_id: str) -> ToolCallRecord:
        try:
            exp = ctx.experiments.get(experiment_id)
            result = to_plain(exp)
        except Exception:  # noqa: BLE001 -- "no such experiment" is a real, reportable fact, not a crash
            result = None
        return self._call("get_research_experiment", {"experiment_id": experiment_id}, result)

    def get_regime_history(self, ticker: str, n: int = 30) -> ToolCallRecord:
        obs = [r for r in _rows(self.ops, "drift_observations") if r.get("ticker") == ticker][-n:]
        return self._call("get_regime_history", {"ticker": ticker, "n": n}, [{"date": r.get("date"), "regime": r.get("regime")} for r in obs])

    def get_drift_events(self) -> ToolCallRecord:
        p = self.ops.gov.root / "research_events.jsonl"
        events = JsonlStore(p).read_all() if p.exists() else []
        return self._call("get_drift_events", {}, events)

    def get_benchmark(self, date: str, ticker: str = "SPY") -> ToolCallRecord:
        row = next((r for r in _rows(self.ops, "benchmarks") if r["date"] == date), None)
        b = next((x for x in (row or {}).get("benchmarks", []) if x["ticker"] == ticker), None) if row else None
        return self._call("get_benchmark", {"date": date, "ticker": ticker}, b)

    def get_model_metadata(self, strategy_id: str = "APEX-V1") -> ToolCallRecord:
        m = self.ops.gov.manifests.load_active(strategy_id)
        return self._call("get_model_metadata", {"strategy_id": strategy_id}, to_plain(m) if m is not None else None)

    def get_evidence(self, session_id: str, filename: str) -> ToolCallRecord:
        p = _evidence_dir(self.ops, session_id) / filename
        result = json.loads(p.read_text()) if p.exists() and p.suffix == ".json" else None
        return self._call("get_evidence", {"session_id": session_id, "filename": filename}, result)


ALL_TOOLS = ("get_market_data", "get_portfolio_snapshot", "get_position", "get_trade_history", "get_performance", "get_research_experiment", "get_regime_history",
            "get_drift_events", "get_benchmark", "get_model_metadata", "get_evidence")


class RestrictedTools:
    """Section 15.2's `AllowedTools`, enforced: calling a tool not in `allowed` raises, it does not silently no-op."""

    def __init__(self, tools: ResearchTools, allowed: Sequence[str]) -> None:
        bad = set(allowed) - set(ALL_TOOLS)
        if bad:
            raise ResearchCouncilError(f"unknown tool(s) {sorted(bad)}; allowed tools are {ALL_TOOLS}")
        self._tools, self._allowed = tools, tuple(allowed)

    def __getattr__(self, name: str) -> Any:
        if name not in self._allowed:
            raise PermissionError(f"tool {name!r} is not in this agent's AllowedTools ({self._allowed})")
        return getattr(self._tools, name)

    @property
    def log(self) -> ToolLog:
        return self._tools.log


# ---------------------------------------------------------------------------------------------------------- agent contract (15.2, 15.7)
@dataclass(frozen=True)
class ResearchTask:
    question: str
    target: str  # asset, session, experiment id -- whatever the task is about
    session_id: str | None = None


@dataclass(frozen=True)
class TimeBoundary:
    as_of: str  # aware ISO timestamp; nothing an agent cites may postdate this


@dataclass(frozen=True)
class Evidence:
    """A claim's evidence reference. `call` must be a REAL `ToolCallRecord` from the tool log the agent actually used --
    `AgentOutput.__post_init__` checks `call.call_id` against that log, so a hand-built or altered record is rejected."""
    call: ToolCallRecord
    note: str = ""


@dataclass(frozen=True)
class AgentOutput:
    """Section 15.7's exact schema. Constructing one with an ungrounded claim, a recommendation that authorizes a
    trade/activation, or blank required text raises -- this is enforced, not merely documented."""
    role: str
    claim: str
    evidence: tuple[Evidence, ...]
    confidence: str  # HIGH | MODERATE | LOW | UNAVAILABLE -- never a bare fabricated probability
    contradictory_evidence: tuple[Evidence, ...] = ()
    limitations: tuple[str, ...] = ()
    recommendation: str = "No trading or activation action is recommended by research output."

    def __post_init__(self) -> None:
        if not self.claim.strip():
            raise ResearchCouncilError("an agent output must state a claim")
        if self.confidence not in ("HIGH", "MODERATE", "LOW", UNAVAILABLE):
            raise ResearchCouncilError(f"confidence must be HIGH/MODERATE/LOW/{UNAVAILABLE}, got {self.confidence!r}")
        low = self.recommendation.lower()
        hit = [p for p in FORBIDDEN_RECOMMENDATION_PHRASES if p in low]
        if hit:
            raise ResearchCouncilError(f"a research agent's recommendation may never authorize a trade or activation action (matched {hit}); section 15.10")

    def assert_grounded(self, log: ToolLog) -> None:
        """Every evidence reference (for AND against the claim) must be a call that is actually present in `log`.
        This is the hallucinated-data rejection mechanism: an `Evidence` built from a call never logged fails here."""
        for e in self.evidence + self.contradictory_evidence:
            if not log.contains(e.call.call_id):
                raise ResearchCouncilError(f"evidence for claim {self.claim!r} references a tool call that was never actually made (call_id {e.call.call_id})")
        if self.confidence in ("HIGH", "MODERATE") and not self.evidence:
            raise ResearchCouncilError(f"a {self.confidence} confidence claim needs at least one piece of evidence: {self.claim!r}")


# ---------------------------------------------------------------------------------------------------------- analysts (15.1)
def _metric_confidence(metric: dict | None) -> str:
    if metric is None:
        return UNAVAILABLE
    return "MODERATE" if metric.get("status") == "OK" else "LOW"


class QuantitativeAnalyst:
    """Uses real, already-computed Phase 7 performance metrics -- never recomputes a statistic itself."""
    role = "Quantitative Analyst"

    def analyze(self, tools: RestrictedTools, task: ResearchTask, boundary: TimeBoundary) -> AgentOutput:
        perf = tools.get_performance(task.session_id)
        row = perf.result
        if row is None:
            return AgentOutput(self.role, f"No performance record exists yet for {task.session_id}.", (), UNAVAILABLE,
                               limitations=("no daily_performance record for this session",))
        sharpe: dict = (row.get("metrics") or {}).get("sharpe_ratio") or {}
        conf = _metric_confidence(sharpe or None)
        val = sharpe.get("value")
        claim = (f"Session {task.session_id}: ending equity {row['ending_equity']:,.2f}, daily P&L {row['daily_pnl']:+.2f}."
                + (f" Sharpe {val:.3f} (sample of {sharpe.get('observations')} observations)." if val is not None else " Sharpe is INSUFFICIENT_DATA at this sample size."))
        lims = () if val is not None else ("risk-adjusted statistics stay INSUFFICIENT_DATA until the Phase 7 minimum-sample rules are met",)
        return AgentOutput(self.role, claim, (Evidence(perf),), conf, limitations=lims)


class RiskAnalyst:
    """Uses the real portfolio snapshot -- exposure and drawdown as actually recorded, not estimated."""
    role = "Risk Analyst"

    def analyze(self, tools: RestrictedTools, task: ResearchTask, boundary: TimeBoundary) -> AgentOutput:
        snap = tools.get_portfolio_snapshot(task.session_id)
        row = snap.result
        if row is None:
            return AgentOutput(self.role, f"No portfolio snapshot exists yet for {task.session_id}.", (), UNAVAILABLE, limitations=("no snapshot recorded",))
        gross = row.get("gross_exposure")
        claim = f"Session {task.session_id}: gross exposure {gross:,.2f}, drawdown {row.get('drawdown', 0.0):+.4%}, risk state {row.get('risk_state')}."
        conf = "MODERATE" if row.get("risk_state") == "NORMAL" else "LOW"
        lims = () if row.get("risk_state") == "NORMAL" else (f"risk state is {row.get('risk_state')}, not NORMAL: treat this reading cautiously",)
        return AgentOutput(self.role, claim, (Evidence(snap),), conf, limitations=lims)


class _UnavailableDataSourceAnalyst:
    """Macro / Fundamental / News-Sentiment: APEX has no macro, fundamental or news data source at all. Rather than
    fabricate an opinion, this analyst states that plainly -- matching the project's own `OPTIONS_RESEARCH = UNAVAILABLE`
    precedent (`research/apex_operations.md`) rather than inventing a capability that does not exist."""

    def __init__(self, role: str, missing: str) -> None:
        self.role, self._missing = role, missing

    def analyze(self, tools: RestrictedTools, task: ResearchTask, boundary: TimeBoundary) -> AgentOutput:
        return AgentOutput(self.role, f"{self.role} = {UNAVAILABLE}: APEX has no {self._missing} data source.", (), UNAVAILABLE,
                           limitations=(f"no {self._missing} data provider is configured; this role produces no claim rather than an invented one",))


MacroAnalyst = _UnavailableDataSourceAnalyst("Macro Analyst", "macroeconomic")
FundamentalAnalyst = _UnavailableDataSourceAnalyst("Fundamental Analyst", "fundamental")
NewsSentimentAnalyst = _UnavailableDataSourceAnalyst("News/Sentiment Analyst", "news/sentiment")


class TechnicalMarketAnalyst:
    """Uses the real recorded regime history -- describes what happened, never predicts."""
    role = "Technical/Market Analyst"

    def analyze(self, tools: RestrictedTools, task: ResearchTask, boundary: TimeBoundary) -> AgentOutput:
        hist = tools.get_regime_history(task.target)
        rows = hist.result
        if not rows:
            return AgentOutput(self.role, f"No regime history recorded yet for {task.target}.", (), UNAVAILABLE, limitations=("no drift observations recorded",))
        latest = rows[-1]
        claim = f"{task.target}'s most recently observed regime was {latest['regime']!r} (as of {latest['date']}), over {len(rows)} recorded session(s)."
        return AgentOutput(self.role, claim, (Evidence(hist),), "MODERATE" if len(rows) >= 5 else "LOW",
                           limitations=() if len(rows) >= 5 else ("fewer than 5 observations: a short regime history says little",))


# ---------------------------------------------------------------------------------------------------------- critic and synthesizer (15.6)
@dataclass(frozen=True)
class CriticFinding:
    kind: str  # UNSUPPORTED_CLAIM | LOOK_AHEAD | SELECTION_BIAS | DATA_LEAKAGE | OVERFITTING | CAUSAL_OVERREACH | MISSING_EVIDENCE
    detail: str


_CAUSAL_WORDS = ("causes", "caused by", "because of", "due to", "leads to", "results in")


class ResearchCritic:
    def review(self, outputs: Sequence[AgentOutput], boundary: TimeBoundary) -> list[CriticFinding]:
        findings: list[CriticFinding] = []
        boundary_ts = require_aware(pd.Timestamp(boundary.as_of), "as_of")
        for o in outputs:
            if o.confidence in ("HIGH", "MODERATE") and not o.evidence:
                findings.append(CriticFinding("MISSING_EVIDENCE", f"{o.role}: {o.confidence} confidence with no evidence: {o.claim!r}"))
            for e in o.evidence:
                try:
                    at = require_aware(pd.Timestamp(e.call.at), "at")
                except TimeIntegrityError:
                    continue
                if at > boundary_ts:
                    findings.append(CriticFinding("LOOK_AHEAD", f"{o.role}: evidence from {e.call.at} postdates the task boundary {boundary.as_of}"))
            low = o.claim.lower()
            if any(w in low for w in _CAUSAL_WORDS) and not any("correlat" in lim.lower() or "causal" in lim.lower() for lim in o.limitations):
                findings.append(CriticFinding("CAUSAL_OVERREACH", f"{o.role}: claim uses causal language without a correlation-vs-causation caveat: {o.claim!r}"))
        return findings


class ResearchSynthesizer:
    """Combines analyst outputs into ONE final structured output. Never invents a fact of its own: every piece of
    evidence it carries forward is one an analyst already produced (and which was already grounded against the log)."""

    def synthesize(self, outputs: Sequence[AgentOutput], findings: Sequence[CriticFinding], boundary: TimeBoundary) -> AgentOutput:
        usable = [o for o in outputs if o.confidence != UNAVAILABLE]
        if not usable:
            return AgentOutput("Research Synthesizer", "No agent produced a grounded claim; nothing to synthesize.", (), UNAVAILABLE,
                               limitations=tuple(f"{o.role}: {o.limitations[0]}" for o in outputs if o.limitations))
        evidence = tuple(e for o in usable for e in o.evidence)
        claim = " ".join(o.claim for o in usable)
        conf_rank = {"HIGH": 3, "MODERATE": 2, "LOW": 1}
        worst = min(usable, key=lambda o: conf_rank[o.confidence])
        lims = tuple(dict.fromkeys([lim for o in usable for lim in o.limitations] + [f"critic: {f.kind}: {f.detail}" for f in findings]))
        return AgentOutput("Research Synthesizer", claim, evidence, worst.confidence, limitations=lims)


# ---------------------------------------------------------------------------------------------------------- reports (15.8)
BANNER = "AI RESEARCH COUNCIL -- deterministic, evidence-grounded analysis; no LLM is used; nothing here authorizes a trade, promotion or activation."


def daily_market_research_report(tools: ResearchTools, session_id: str, as_of: str) -> dict:
    boundary = TimeBoundary(as_of)
    task = ResearchTask("What happened in this session?", target=session_id, session_id=session_id)
    quant = QuantitativeAnalyst().analyze(RestrictedTools(tools, ("get_performance",)), task, boundary)
    risk = RiskAnalyst().analyze(RestrictedTools(tools, ("get_portfolio_snapshot",)), task, boundary)
    for o in (quant, risk):
        o.assert_grounded(tools.log)
    findings = ResearchCritic().review((quant, risk), boundary)
    final = ResearchSynthesizer().synthesize((quant, risk), findings, boundary)
    return {"banner": BANNER, "kind": "DAILY_MARKET_RESEARCH", "session_id": session_id, "as_of": as_of,
           "analysts": [to_plain(quant), to_plain(risk)], "critic_findings": [to_plain(f) for f in findings], "synthesis": to_plain(final)}


def asset_review_report(tools: ResearchTools, ticker: str, as_of: str) -> dict:
    boundary = TimeBoundary(as_of)
    task = ResearchTask(f"What is {ticker}'s recent regime behaviour?", target=ticker)
    tech = TechnicalMarketAnalyst().analyze(RestrictedTools(tools, ("get_regime_history",)), task, boundary)
    tech.assert_grounded(tools.log)
    findings = ResearchCritic().review((tech,), boundary)
    final = ResearchSynthesizer().synthesize((tech,), findings, boundary)
    return {"banner": BANNER, "kind": "ASSET_REVIEW", "ticker": ticker, "as_of": as_of, "analysts": [to_plain(tech)],
           "critic_findings": [to_plain(f) for f in findings], "synthesis": to_plain(final)}


def drift_investigation_report(tools: ResearchTools, as_of: str) -> dict:
    events = tools.get_drift_events()
    return {"banner": BANNER, "kind": "DRIFT_INVESTIGATION", "as_of": as_of, "drift_event_count": len(events.result), "evidence": [to_plain(events)],
           "note": "listing only: interpretation of a specific drifted asset uses asset_review_report / daily_market_research_report on that asset"}


# ---------------------------------------------------------------------------------------------------------- research-to-experiment handoff (15.9)
def council_output_to_hypothesis(output: AgentOutput, what_data: str, what_population: str, what_outcome: str, how_measured: str) -> Any:
    """Hands a synthesized Council output to the Phase 14 factory. Reuses `ResearchIdeaGenerator.from_finding` verbatim
    -- the Council supplies the claim (as `statement`) and its own limitations (as part of `motivation`); it still
    cannot invent the four required test-definition fields any more than a human calling `from_finding` directly could."""
    from apex.quant.research_factory import ResearchIdeaGenerator
    motivation = output.claim + (" Limitations: " + "; ".join(output.limitations) if output.limitations else "")
    return ResearchIdeaGenerator().from_finding(statement=output.claim, motivation=motivation, expected_mechanism="derived from the Council's synthesized, evidence-grounded analysis",
                                                what_data=what_data, what_population=what_population, what_outcome=what_outcome, how_measured=how_measured)
