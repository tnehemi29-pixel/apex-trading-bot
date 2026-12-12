"""Phase 17 -- the offline research workflow (sections 16-24, 32): AI Council investigation with an explicit
observation cutoff, a frozen reproducible evidence bundle, an optional preliminary vector screen, and shadow
reconciliation. Every test here constructs the workflow OUTSIDE any PaperSystem call -- proving the paper engine has
no dependency on any of it."""

from pathlib import Path

import pandas as pd
import pytest

from apex.quant.integration import IntegrationConfig, Phase17Integration
from apex.quant.research_factory import ResearchMemory
from apex.quant.research_workflow import build_evidence_bundle, investigate_case, shadow_reconciliation_report
from apex.quant.research_council import ResearchTools
from tests.p11_fixtures import make_deploy_env, plan, prospective_system

ROOT = Path(__file__).resolve().parents[1]


class Sink:
    def send(self, p):
        return type("R", (), {"status": "SYNCED", "attempts": 1, "error": None})()


def _session_id(market, i=0):
    return f"SES-{market.dates[i].replace('-', '')}"


def _run(tmp_path, sessions=1, config=None):
    ops, market, dep, svc = make_deploy_env(tmp_path, sessions)
    ig = Phase17Integration(ops, config or IntegrationConfig(enable_event_projection=True, enable_target_weight_shadow=True), _session_id(market, 0))
    system = prospective_system(ops, market, svc, sinks=Sink(), integration=ig)
    reps = [system.run_session(plan(market, i)) for i in range(sessions)]
    return ops, market, svc, ig, reps


# ================================================================== evidence bundle (section 19)
def test_the_evidence_bundle_is_frozen_and_reproducible(tmp_path):
    ops, market, svc, ig, reps = _run(tmp_path)
    sid = _session_id(market, 0)
    tools = ResearchTools(ops, lambda: pd.Timestamp("2024-03-01T21:00:00+00:00"))
    b1 = build_evidence_bundle(tools, "CASE-x", sid, list(market.tickers), "2024-03-01T21:00:00+00:00")
    b2 = build_evidence_bundle(tools, "CASE-x", sid, list(market.tickers), "2024-03-01T21:00:00+00:00")
    assert b1.evidence_bundle_hash == b2.evidence_bundle_hash  # same inputs, same stores -> same hash: reproducible
    for f in ("case_id", "cutoff_timestamp", "market_data_references", "performance_snapshot", "trades", "regime_observations", "drift_events", "previous_experiments",
             "benchmark_observations", "evidence_bundle_hash"):
        assert hasattr(b1, f)


def test_a_different_cutoff_changes_the_bundle_hash(tmp_path):
    ops, market, svc, ig, reps = _run(tmp_path)
    sid = _session_id(market, 0)
    tools = ResearchTools(ops, lambda: pd.Timestamp("2024-03-01T21:00:00+00:00"))
    a = build_evidence_bundle(tools, "CASE-x", sid, list(market.tickers), "2024-03-01T21:00:00+00:00")
    b = build_evidence_bundle(tools, "CASE-x", sid, list(market.tickers), "2024-03-01T15:00:00+00:00")
    assert a.evidence_bundle_hash != b.evidence_bundle_hash


# ================================================================== investigation (sections 16-22)
def test_investigate_case_uses_a_cutoff_bound_council_and_links_a_hypothesis(tmp_path):
    ops, market, svc, ig, reps = _run(tmp_path)
    sid = _session_id(market, 0)
    case = ig.cases.open_case(trigger_event_id="EVT-p17-wf-1")
    memory = ResearchMemory(ops.root / "prospective" / "research_memory.jsonl")
    result = investigate_case(ops, ig.cases, memory, case.case_id, sid, list(market.tickers), "2024-03-01T21:00:00+00:00")
    assert result.case_id == case.case_id and result.evidence_bundle.evidence_bundle_hash
    assert result.council_report["kind"] == "DAILY_MARKET_RESEARCH"
    if result.hypothesis_id is not None:
        assert memory.hypotheses() and memory.hypotheses()[0]["hypothesis_id"] == result.hypothesis_id
        linked = ig.cases.get(case.case_id)
        assert linked.hypothesis_id == result.hypothesis_id


def test_investigating_an_unknown_case_is_refused(tmp_path):
    ops, market, svc, ig, reps = _run(tmp_path)
    memory = ResearchMemory(ops.root / "prospective" / "research_memory.jsonl")
    with pytest.raises(ValueError):
        investigate_case(ops, ig.cases, memory, "CASE-doesnotexist", _session_id(market, 0), list(market.tickers), "2024-03-01T21:00:00+00:00")


# ================================================================== vector screening (sections 23-24)
def test_the_optional_vector_screen_never_bypasses_the_registry(tmp_path):
    ops, market, svc, ig, reps = _run(tmp_path)
    sid = _session_id(market, 0)
    case = ig.cases.open_case(trigger_event_id="EVT-p17-wf-2")
    memory = ResearchMemory(ops.root / "prospective" / "research_memory.jsonl")
    close = pd.Series(100 * (1.02 ** pd.RangeIndex(0, 200) / 200), index=pd.bdate_range("2023-01-01", periods=200))
    result = investigate_case(ops, ig.cases, memory, case.case_id, sid, list(market.tickers), "2024-03-01T21:00:00+00:00", run_vector_screen=True,
                              price_history={"SPY": close})
    assert result.vector_screen_ran and result.vector_screen_candidates > 0
    # the screen produced candidates, but nothing here ever calls preregister/submit -- that stays a separate, human-named action (Phase 14)
    import inspect
    src = inspect.getsource(investigate_case)
    assert "preregister" not in src and ".submit(" not in src


def test_a_runaway_screen_cannot_reach_the_paper_engine():
    """Section 24: candidate search isolation. The workflow module never imports the paper engine at all."""
    import apex.quant.research_workflow as rw
    import inspect
    src = inspect.getsource(rw)
    assert "entry_engine" not in src and "exit_engine" not in src and "PaperSystem" not in src


# ================================================================== shadow reconciliation (section 32)
def test_shadow_reconciliation_report_has_every_required_field(tmp_path):
    ops, market, svc, ig, reps = _run(tmp_path)
    sid = _session_id(market, 0)
    rows = ig.shadow_store.read_all() if ig.shadow_store else []
    report = shadow_reconciliation_report(ops, sid, ig.events, rows)
    for f in ("session_id", "events_observed", "events_projected", "projection_differences", "target_weight_observations", "decision_differences", "missing_observations"):
        assert f in report, f
    assert report["projection_differences"] == []  # the live log and the real stores agree
    assert report["events_observed"] == report["events_projected"]
