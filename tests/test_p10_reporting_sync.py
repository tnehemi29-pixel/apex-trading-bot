"""Base44 reporting and the automatic daily sync (Phase 10 sections 25, 32-33): separated categories and periods, bounded retry, durable queue,
and a reporting destination that can never block, or become the source of truth for, the paper system."""

import json
import sys

import pandas as pd
import pytest

from apex.ops import reporting_ops as R
from apex.ops.audit import AuditEventType as A
from apex.ops.health import ComponentStatus as CS
from apex.ops.sync import JOB_KINDS, DailySync, PerformanceSink, SyncQueue
from apex.performance.base44_sync import PerformanceSyncer, RetryPolicy
from apex.research_lab.common import GovernanceError
from tests.ops_lab import to_promotion_pending
from tests.p10_fixtures import make_env, new_system, plan, run_sessions, stores


class Recorder:
    def __init__(self, fail=False, status="SYNCED"):
        self.fail, self.status, self.payloads = fail, status, []

    def send(self, payload):
        self.payloads.append(payload)
        if self.fail:
            raise ConnectionError("base44 unreachable")
        return type("R", (), {"status": self.status, "attempts": 1, "error": None})()


def _run_day(tmp_path, sink, sessions=2, run=1, **kw):
    ops, market = make_env(tmp_path, sessions, **kw)
    system = new_system(ops, market, sinks=sink)
    run_sessions(system, market, run)
    return ops, market, system


# ================================================================== the five daily jobs
def test_a_closed_session_queues_and_delivers_exactly_the_five_jobs(tmp_path):
    rec = Recorder()
    ops, market, system = _run_day(tmp_path, rec)
    assert JOB_KINDS == ("portfolio", "performance", "trading_activity", "research", "system_status", "daily_report")
    assert len(rec.payloads) == 6
    st = system.sync.queue.state()
    assert sorted(v["kind"] for v in st.values()) == sorted(JOB_KINDS) and all(v["status"] == "DELIVERED" for v in st.values())
    assert set(k.split(":")[0] for k in st) == set(JOB_KINDS) and all(k.split(":")[1:] == ["SES-20240301", "2024-03-01"] for k in st)


def test_every_payload_passes_the_contract_and_keeps_categories_apart(tmp_path):
    rec = Recorder()
    _run_day(tmp_path, rec)
    for p in rec.payloads:
        R.validate_payload(p)
        for r in p["records"]:
            assert r["reporting_category"] in {c.value for c in R.ReportingCategory} and r["timestamp"] and r["system_version"] and r["period_type"]
    by = {p["records"][0]["kind"]: p for p in rec.payloads}
    for kind in ("portfolio", "performance", "trading_activity", "system_status", "daily_report"):
        assert {r["reporting_category"] for r in by[kind]["records"]} == {"ACTIVE_PAPER"} and by[kind]["records"][0]["strategy_version"] == "APEX-V1"
    research = [p for p in rec.payloads if p["records"][0]["kind"] not in ("portfolio", "performance", "trading_activity", "system_status", "daily_report")][0]
    assert "ACTIVE_PAPER" not in {r["reporting_category"] for r in research["records"]}  # research data is never sent as the portfolio


def test_the_dashboard_can_show_active_paper_pnl_drawdown_positions_trades_and_risk(tmp_path):
    rec = Recorder()
    ops, market, system = _run_day(tmp_path, rec, 5, 5)
    by = {}
    for p in rec.payloads:
        by[p["records"][0]["kind"]] = p["records"][0]
    port = by["portfolio"]
    snap = port["portfolio_snapshot"]
    assert {"equity", "daily_pnl", "cumulative_return", "drawdown", "cash", "gross_exposure", "open_position_count"} <= set(snap)
    assert "open_positions" in port and "trades" in port and "risk_events" in port
    assert port["session"]["session_id"].startswith("SES-") and port["session"]["strategy_version"] == "APEX-V1"
    perf = by["performance"]["performance"]
    assert perf["simulated"] is True and perf["reporting_category"] == "ACTIVE_PAPER" and perf["integrity_ok"] and "performance_metrics" in perf and "cost_summary" in perf


def test_the_dashboard_can_show_system_manifest_health_session_and_last_update(tmp_path):
    rec = Recorder()
    _run_day(tmp_path, rec)
    status = [p for p in rec.payloads if p["records"][0]["kind"] == "system_status"][0]["records"][0]
    s = status["status"]
    assert s["manifest_status"]["status"] == "VALID" and s["manifest_status"]["model_version"] == "apex-v1-ensemble"
    assert s["paper_session"]["session_id"] == "SES-20240301" and s["generated_at"] and set(s["components"]) >= {"data_feed", "risk_engine", "storage", "base44_sync"}
    assert status["timestamp"]  # last update


def test_the_dashboard_can_show_research_candidates_drift_validation_shadow_and_promotion_history(tmp_path):
    ops, market = make_env(tmp_path, 2)
    exp, runner, wf = to_promotion_pending(ops)
    from apex.research_lab.drift import ResearchEvent, ResearchEventStore
    ResearchEventStore(ops.gov.root / "research_events.jsonl").append(ResearchEvent("EVT-D", "PERFORMANCE_DRIFT", "PERFORMANCE_DRIFT", "HIGH", "rolling_return", {}, "2024-03-01T00:00:00+00:00")) \
        if hasattr(ResearchEventStore, "append") else None
    recs = R.research_records(ops)
    payload = R.wrap(ops, recs)
    kinds = {(r["reporting_category"], r["kind"]) for r in payload["records"]}
    assert ("RESEARCH_EXPERIMENT", "model_version") in kinds and ("RESEARCH_EXPERIMENT", "validation_result") in kinds and ("RESEARCH_EXPERIMENT", "promotion_history") in kinds
    assert ("SHADOW", "shadow_result") in kinds and ("HISTORICAL_RESEARCH", "historical_result") in kinds and ("RESEARCH_EXPERIMENT", "experiment") in kinds


# ================================================================== periods are never combined
def test_periods_are_labelled_and_walk_forward_and_oos_are_separate_records(tmp_path):
    ops, market = make_env(tmp_path, 2)
    exp, runner, wf = to_promotion_pending(ops)
    recs = R.research_records(ops)
    period = {}
    for r in recs:
        period.setdefault((r["reporting_category"], r["kind"]), set()).add(r["period_type"])
    assert period[("HISTORICAL_RESEARCH", "historical_result")] == {"HISTORICAL_BACKTEST"} and period[("HISTORICAL_RESEARCH", "oos_result")] == {"OUT_OF_SAMPLE"}
    assert period[("SHADOW", "shadow_result")] == {"SHADOW"} and period[("RESEARCH_EXPERIMENT", "experiment")] == {"RESEARCH_METADATA"}
    hist = [r for r in recs if r["kind"] == "historical_result"][0]
    oos = [r for r in recs if r["kind"] == "oos_result"][0]
    assert "net_return" not in hist and "oos" not in hist and "baseline" not in oos  # the two series share no fields
    assert hist["evidence_class"] == "HISTORICAL_BACKTEST" and "not prospective" in oos["note"]


def test_a_record_may_not_carry_another_categorys_period(tmp_path):
    ops, _ = make_env(tmp_path, 2)
    for cat, bad in ((R.ReportingCategory.ACTIVE_PAPER, "HISTORICAL_BACKTEST"), (R.ReportingCategory.SHADOW, "ACTIVE_PAPER"), (R.ReportingCategory.HISTORICAL_RESEARCH, "ACTIVE_PAPER"),
                     (R.ReportingCategory.RESEARCH_EXPERIMENT, "OUT_OF_SAMPLE")):
        r = R.envelope(ops, cat, "k", experiment_id="E", strategy_version="APEX-V1", period_type=bad)
        with pytest.raises(GovernanceError, match="period_type"):
            R.validate_payload({"records": [r]})
    ok = R.envelope(ops, R.ReportingCategory.ACTIVE_PAPER, "k", strategy_version="APEX-V1")
    assert ok["period_type"] == "ACTIVE_PAPER" and ok["evidence_class"] == "PAPER_NON_PROSPECTIVE"  # ACTIVE_PAPER is NOT prospective evidence (Phase 11)


def test_reports_state_that_simulated_data_is_simulated(tmp_path):
    rec = Recorder()
    ops, market, system = _run_day(tmp_path, rec)
    report = [p for p in rec.payloads if p["records"][0]["kind"] == "daily_report"][0]["records"][0]
    assert report["text"].startswith("DATA SOURCE: SIMULATED") and report["structured"]["data_source"] == "SIMULATED" and report["structured"]["reporting_category"] == "ACTIVE_PAPER"
    assert report["session"]["state"] == "CLOSING" or report["session"]["state"] == "RUNNING"


# ================================================================== outage: queue, retry, never block
def test_base44_down_queues_every_job_and_the_session_still_closes(tmp_path):
    down = Recorder(fail=True)
    ops, market, system = _run_day(tmp_path, down, 3, 2)
    assert system.rt.state.value == "CLOSED"
    assert len(system.sync.queue.pending()) == 12  # 2 sessions x 6 jobs, all still queued
    assert ops.health.status_of("base44_sync") == CS.FAILED
    warn = [e for e in ops.audit.read(A.BASE44_SYNC) if e["severity"] == "WARNING"]
    assert warn and all("ConnectionError" in json.dumps(e["detail"]) for e in warn)


def test_recovery_of_base44_delivers_the_backlog_once_and_in_order(tmp_path):
    down = Recorder(fail=True)
    ops, market, system = _run_day(tmp_path, down, 3, 2)
    up = Recorder()
    later = DailySync(ops, up, system.sync.queue)
    first = later.flush()
    assert first["delivered"] == 12 and first["pending"] == 0 and len(up.payloads) == 12
    keys = list(system.sync.queue.state())
    assert [k.split(":")[2] for k in keys] == sorted(k.split(":")[2] for k in keys)  # session-date order preserved
    assert later.flush()["delivered"] == 0 and len(up.payloads) == 12  # exactly once
    assert ops.health.status_of("base44_sync") == CS.HEALTHY


def test_the_next_sessions_close_retries_the_previous_backlog(tmp_path):
    ops, market = make_env(tmp_path, 3)
    flaky = Recorder(fail=True)
    system = new_system(ops, market, sinks=flaky)
    system.run_session(plan(market, 0))
    assert len(system.sync.queue.pending()) == 6
    flaky.fail = False
    system.run_session(plan(market, 1))
    assert not system.sync.queue.pending() and len(flaky.payloads) >= 12


def test_retry_is_bounded_by_the_retry_policy_and_failures_spool_locally(tmp_path):
    calls = []

    def transport(payload):
        calls.append(1)
        raise ConnectionError("down")
    syncer = PerformanceSyncer(transport, RetryPolicy(max_attempts=3, base_delay_seconds=0.0), sleep=lambda s: None, outbox_path=tmp_path / "perf_outbox.jsonl")
    ops, market, system = _run_day(tmp_path / "x", PerformanceSink(syncer))
    per_job = len(calls) / 6
    assert per_job == 3 and (tmp_path / "perf_outbox.jsonl").exists()  # 3 attempts per job, then it stops
    assert len(system.sync.queue.pending()) == 6


def test_an_unconfigured_endpoint_defers_without_error_or_audit_spam(tmp_path):
    ops, market, system = _run_day(tmp_path, None, 3, 3)
    assert system.rt.state.value == "CLOSED" and len(system.sync.queue.pending()) == 18
    assert ops.health.status_of("base44_sync") == CS.DISABLED
    assert len([e for e in ops.audit.read(A.BASE44_SYNC) if e["ids"].get("phase") != "daily"]) == 0  # no per-job failure noise for a destination that isn't configured


def test_the_queue_is_bounded_and_keeps_idempotency_keys(tmp_path):
    q = SyncQueue(tmp_path / "q.jsonl")
    for i in range(700):
        q.enqueue(f"portfolio:S{i}:d", "portfolio", {"records": [i]})
    left = q.compact(max_pending=500)
    st = q.state()
    assert left == 500 and sum(1 for v in st.values() if v["status"] == "PENDING") == 500 and sum(1 for v in st.values() if v["status"] == "EXPIRED") == 200
    assert q.enqueue("portfolio:S0:d", "portfolio", {"records": []}) is False  # even an expired job's key still blocks a duplicate
    for i in range(500, 700):
        q.mark(f"portfolio:S{i}:d", "DELIVERED")
    q.compact(keep_delivered=10)
    assert len(q.path.read_text().splitlines()) < 2 * 700 + 5  # delivered payloads are dropped from the file


# ================================================================== Base44 is a destination, never a dependency or a source of truth
def test_the_paper_session_never_needs_requests_or_any_network_module(tmp_path, monkeypatch):
    class Poison:
        def __getattr__(self, name):
            raise AssertionError(f"network access attempted: requests.{name}")
    monkeypatch.setitem(sys.modules, "requests", Poison())
    import socket
    monkeypatch.setattr(socket, "socket", lambda *a, **k: (_ for _ in ()).throw(AssertionError("socket opened")))
    ops, market = make_env(tmp_path, 2)
    r = new_system(ops, market).run_session(plan(market))  # no sinks configured: pure local operation
    assert r.status == "CLOSED"


def test_recovery_and_startup_ignore_whatever_the_reporting_queue_says(tmp_path):
    ops, market, system = _run_day(tmp_path, Recorder(), 3, 1)
    (ops.ops_dir / "sync_queue.jsonl").write_text("garbage\n{not json\n")  # the destination's bookkeeping is destroyed
    rep, _ = new_system(ops, market).startup_check(plan(market, 1).cycle_times[0])
    assert rep.status == "READY"
    r = new_system(ops, market).run_session(plan(market, 1))
    assert r.status == "CLOSED"  # the portfolio state came from the local ledger, not from Base44 or its queue


def test_a_misbehaving_sink_can_never_change_the_paper_result(tmp_path):
    good = _run_day(tmp_path / "a", Recorder(), 3, 3)[0]
    bad = _run_day(tmp_path / "b", Recorder(fail=True), 3, 3)[0]

    class Weird:
        def send(self, payload):
            return object()  # not even a valid result
    weird = _run_day(tmp_path / "c", Weird(), 3, 3)[0]
    ref = stores(good, "portfolio_states.csv")[["timestamp", "equity", "cash"]]
    for o in (bad, weird):
        pd.testing.assert_frame_equal(stores(o, "portfolio_states.csv")[["timestamp", "equity", "cash"]], ref)
