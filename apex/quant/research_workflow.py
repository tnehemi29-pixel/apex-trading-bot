"""Phase 17 -- the offline research workflow (sections 16-24): AI Council investigation, an optional preliminary
vectorized screen, and the resulting hypothesis/experiment handoff, ALWAYS run OUTSIDE the paper process.

`PAPER ENGINE -> continues normally` and `-> research observation -> AI COUNCIL` are two separate branches (section 16's
own diagram): `apex.quant.integration.Phase17Integration.on_close` only QUEUES research work (a linked `APEXResearchCase`
with `trigger_event_id`/`hypothesis_id`, matching the existing drift->trigger->queue chain -- section 26: "Research
execution itself does not need to happen synchronously inside the daily close. Only queue the research work."). This
module is what a SEPARATE process (a script, a cron job, a human) calls afterward to actually investigate a queued
case; the paper engine has no import of this module and no dependency on it running, ever.

Every investigation has an explicit `observation_cutoff` (section 18): the Council's tools (`apex.quant.research_council.
ResearchTools`) are pinned to a clock that never returns a time after the cutoff, so a report cannot accidentally use
information that did not exist yet. A frozen `EvidenceBundle` (section 19) records exactly what was gathered and its
content hash, so the investigation is reproducible -- rerunning it against the same stores gives the same bundle hash.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import pandas as pd

from apex.quant.research_case import ResearchCaseStore
from apex.quant.research_council import ResearchTools, council_output_to_hypothesis, daily_market_research_report
from apex.quant.research_factory import ResearchMemory
from apex.quant.vector_research import VectorResearchAdapter, parameter_grid, to_shortlist
from apex.research_lab.common import hash_of, to_plain


@dataclass(frozen=True)
class EvidenceBundle:
    """Section 19's exact field list, computed once per investigation. `evidence_bundle_hash` is a hash of everything
    ELSE in this bundle, so any later dispute about what the Council actually saw is settled by recomputing it."""
    case_id: str
    cutoff_timestamp: str
    market_data_references: tuple[str, ...]
    performance_snapshot: dict | None
    trades: tuple[dict, ...]
    regime_observations: dict
    drift_events: tuple[dict, ...]
    previous_experiments: tuple[str, ...]
    benchmark_observations: dict | None
    evidence_bundle_hash: str = ""

    def __post_init__(self) -> None:
        if not self.evidence_bundle_hash:
            body = {k: v for k, v in to_plain(self).items() if k != "evidence_bundle_hash"}
            object.__setattr__(self, "evidence_bundle_hash", "EVID-" + hash_of(body)[:20])


def build_evidence_bundle(tools: ResearchTools, case_id: str, session_id: str, tickers: list[str], cutoff: str) -> EvidenceBundle:
    perf = tools.get_performance(session_id).result
    trades = tools.get_trade_history(session_id).result
    drift = tools.get_drift_events().result
    regimes = {tk: tools.get_regime_history(tk).result for tk in tickers}
    bench = tools.get_benchmark(perf.get("date")) if perf else None
    return EvidenceBundle(case_id=case_id, cutoff_timestamp=cutoff, market_data_references=tuple(tickers), performance_snapshot=perf, trades=tuple(trades or []),
                          regime_observations=regimes, drift_events=tuple(drift or []), previous_experiments=(), benchmark_observations=bench.result if bench else None)


@dataclass(frozen=True)
class InvestigationResult:
    case_id: str
    evidence_bundle: EvidenceBundle
    council_report: dict
    hypothesis_id: str | None
    vector_screen_ran: bool
    vector_screen_candidates: int


def investigate_case(ops: Any, cases: ResearchCaseStore, memory: ResearchMemory, case_id: str, session_id: str, tickers: list[str], cutoff: str,
                     run_vector_screen: bool = False, price_history: dict | None = None) -> InvestigationResult:
    """One offline investigation of one queued case. Never called by the paper process. `cutoff` bounds every tool
    read the Council performs (section 18); nothing here can see data recorded after it."""
    case = cases.get(case_id)
    if case is None:
        raise ValueError(f"no such case {case_id!r}")
    tools = ResearchTools(ops, lambda: pd.Timestamp(cutoff))
    bundle = build_evidence_bundle(tools, case_id, session_id, tickers, cutoff)
    report = daily_market_research_report(tools, session_id, cutoff)
    synthesis = report["synthesis"]

    hyp_id = None
    if synthesis.get("confidence") not in (None, "UNAVAILABLE"):
        # council_output_to_hypothesis only reads .claim/.limitations, which _SynthesisView (a deliberate duck-typed stand-in) provides
        hyp = council_output_to_hypothesis(_as_output(synthesis), what_data="the frozen evidence bundle " + bundle.evidence_bundle_hash, what_population=f"session {session_id}",  # type: ignore[arg-type]
                                           what_outcome="a pre-registered walk-forward acceptance criterion", how_measured="the existing Phase 8 walk-forward / OOS methodology")
        memory.record_hypothesis(hyp)
        hyp_id = hyp.hypothesis_id
        cases.update(case_id, hypothesis_id=hyp_id, status="EXPERIMENT_RUNNING" if case.status == "OPEN" else case.status)

    n_candidates = 0
    if run_vector_screen and price_history:
        adapter = VectorResearchAdapter(price_history)
        grid = parameter_grid([10, 20], [20, 30], [0.1])
        results = adapter.screen(grid, experiment_family_id=case_id)
        n_candidates = len(results)
        _ = to_shortlist(results, top_n=5)  # a preliminary shortlist only -- never itself submitted (Phase 13's own discipline)

    memory.record_outcome(hyp_id or case_id, None, "INVESTIGATED", summary=f"bundle {bundle.evidence_bundle_hash}")
    return InvestigationResult(case_id=case_id, evidence_bundle=bundle, council_report=report, hypothesis_id=hyp_id, vector_screen_ran=run_vector_screen and bool(price_history),
                              vector_screen_candidates=n_candidates)


@dataclass(frozen=True)
class _SynthesisView:
    claim: str
    limitations: tuple[str, ...]


def _as_output(synthesis: dict) -> _SynthesisView:
    """`daily_market_research_report`'s synthesis is already a plain dict (from `to_plain(AgentOutput)`); rebuild the
    minimal shape `council_output_to_hypothesis` needs (`.claim`, `.limitations`) without re-importing private state."""
    return _SynthesisView(claim=synthesis["claim"], limitations=tuple(synthesis.get("limitations", ())))


# ---------------------------------------------------------------------------------------------------------- shadow reconciliation (section 32)
def shadow_reconciliation_report(ops: Any, session_id: str, events_bus: Any, shadow_rows: list[dict]) -> dict:
    """Post-session reconciliation: actual paper decisions vs the event representation vs the target-weight shadow."""
    from apex.quant.replay import project_session, replay_session, verify_against_stores
    projected = project_session(ops, session_id)
    live_rows = events_bus.read_all() if events_bus is not None else []
    live_result = replay_session(live_rows) if live_rows else None
    projection_differences = verify_against_stores(ops, session_id, live_result) if live_result is not None else ["no live event log for this session"]
    mine = [r for r in shadow_rows if r.get("session_id") == session_id]
    categories: dict[str, int] = {}
    for r in mine:
        categories[r["difference_category"]] = categories.get(r["difference_category"], 0) + 1
    return {"session_id": session_id, "events_observed": len(live_rows), "events_projected": len(projected), "projection_differences": projection_differences,
           "target_weight_observations": len(mine), "decision_differences": categories, "missing_observations": [d for d in projection_differences if "missing" in d.lower()]}
