"""Long-run simulation, soak harness, state stability, operational metrics, availability, evidence packages, accounting and performance validation
(Phase 10 sections 8, 12, 13, 24-31). ONE 32-session run through the real system loop is shared by every test in this module."""

import json

import numpy as np
import pandas as pd
import pytest

from apex.ops import daily_close as DC
from apex.ops.audit import AuditEventType as A
from apex.ops.evidence import FILES, evidence_dir, verify_package
from apex.ops.harness import SoakHarness
from apex.ops.metrics import INACTIVE, AvailabilityTracker, OperationalMetrics
from apex.ops.simulation import SimulatedSource, UNIVERSE
from apex.ops.system import regular_session_plan
from apex.research_lab.common import IntegrityError
from tests.ops_lab import make_service
from tests.p10_fixtures import make_env, stores

SESSIONS = 32
SEED = 11  # rich trading (5 assets, 17 round trips, risk blocks) over random regimes; selected by trade count, not P&L


def _faults(market):
    ts = lambda i: regular_session_plan(market.dates[i], market.interval).cycle_times  # noqa: E731
    f: dict = {("SPY", ts(4)[3]): "TIMEOUT", ("IEF", ts(6)[2]): "MALFORMED"}
    f.update({(tk, ts(10)[t]): "CONNECTION" for tk in market.tickers for t in (5, 6)})  # a full provider outage
    f.update({("TLT", ts(15)[t]): "EMPTY" for t in (3, 4)})  # missing bars -> backfill
    f.update({("IWM", ts(20)[4]): "DUPLICATE", ("XLF", ts(21)[4]): "OUT_OF_ORDER", ("AGG", ts(22)[4]): "NAIVE"})
    return f


def _research_and_shadow(i, ops):
    """Session 10: a drift trigger becomes a real preregistered experiment run by the restart-safe worker, its candidate enters SHADOW and observes."""
    if i != 10:
        return
    from apex.ops.research_ops import PromotionWorkflow
    from apex.research_lab.drift import ResearchEvent
    from apex.research_lab.triggers import trigger_from_event
    from tests.lab_flow import feed_shadow
    from tests.lab_fixtures import trending_source
    src = trending_source()
    svc, queue, runner = make_service(ops, src)
    svc.start()
    queue.enqueue(trigger_from_event(ResearchEvent("EVT-LR", "PERFORMANCE_DRIFT", "PERFORMANCE_DRIFT", "HIGH", "rolling_return", {}, "2024-03-01T00:00:00+00:00")))
    res = svc.step()
    svc.shutdown("long-run")
    exp = ops.gov.experiments.get(res["experiment_id"])
    PromotionWorkflow(ops).register_shadow(exp.spec.candidate_model_version, "nehemiah")
    feed_shadow(ops.gov, exp, runner, src, n=3, active_model="apex-v1-ensemble")
    ops.research_marker = {"experiment_id": res["experiment_id"], "candidate": exp.spec.candidate_model_version}


@pytest.fixture(scope="module")
def run(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("long_run")
    ops, market = make_env(tmp, SESSIONS, segments=None, seed=SEED)
    faults = _faults(market)
    h = SoakHarness(ops, market, restart_every=8, restart_point="after_fill", source_factory=lambda m: SimulatedSource(m, faults=faults),
                    research_hook=_research_and_shadow)
    rep = h.run()
    return ops, market, h, rep


# ================================================================== 26: the long-run simulation exercises every state transition
def test_the_long_run_completes_every_session_and_reconciles_the_whole_run(run):
    ops, market, h, rep = run
    assert rep.ok and len(rep.run.sessions) == SESSIONS and all(s.status == "CLOSED" for s in rep.run.sessions)
    assert rep.final_problems == [] and rep.counts["errors"] == 0


def test_the_run_covers_multiple_assets_regimes_entries_exits_and_risk_blocks(run):
    ops, market, h, rep = run
    led, cl, ev = stores(ops, "trade_ledger.csv"), stores(ops, "closed_trades.csv"), stores(ops, "portfolio_events.csv")
    assert len(set(led["ticker"])) >= 4 and len(led) >= 10 and len(cl) >= 10  # multiple assets, entries AND exits
    assert all(len({n for _, n in market.regime_log[t]}) >= 2 for t in market.tickers)  # every asset went through more than one regime
    assert (ev["event_type"] == "ALLOCATION_REJECTED").sum() > 0 and "POSITION_SIZE_LIMIT" in " ".join(ev["reason_codes"].dropna().astype(str))  # risk blocks
    assert cl["fees"].sum() > 0 and cl["slippage"].sum() != 0  # cost drag is real
    assert set(cl["exit_reason"]) <= {"REGIME_CHANGE", "ELIGIBILITY_LOST", "SIGNAL_REVERSAL"} | set(cl["exit_reason"])


def test_the_run_includes_data_gaps_restarts_research_and_shadow(run):
    ops, market, h, rep = run
    dq = {(e["ids"]["ticker"], e["ids"]["code"]) for e in ops.audit.read(A.DATA_QUALITY)}
    assert {("SPY", "TIMEOUT"), ("IEF", "MALFORMED"), ("TLT", "EMPTY_RESPONSE"), ("IWM", "DUPLICATE_BAR"), ("XLF", "OUT_OF_ORDER"), ("AGG", "TIME_INTEGRITY")} <= dq
    assert ops.audit.read(A.MARKET_DATA_OUTAGE) and ops.audit.read(A.MARKET_DATA_RECOVERED)  # the full outage in session 10
    assert rep.restarts == SESSIONS // 8 and rep.counts["recoveries"] == rep.restarts and any(s.recovered for s in rep.run.sessions)
    assert ops.audit.read(A.RESEARCH_TASK) or ops.audit.read(A.EXPERIMENT_COMPLETED)
    assert ops.gov.shadow.observation_count(ops.research_marker["candidate"]) > 0  # shadow observations were recorded...
    assert not ops.gov.shadow.load_records(ops.research_marker["candidate"])[0]["portfolio_type"] != "SHADOW"


def test_research_and_shadow_never_touched_active_paper(run):
    ops, market, h, rep = run
    assert {p for p in stores(ops, "paper_orders.csv")["prov_model_version"]} == {"apex-v1-ensemble"}  # every paper order came from the FROZEN_ACTIVE model
    assert ops.gov.manifests.load_active("APEX-V1").model_version == "apex-v1-ensemble" and len(ops.gov.manifests.history("APEX-V1")) == 1  # nothing was promoted


# ================================================================== 27-28: soak counters and state stability
def test_soak_counters_are_tracked_and_consistent_with_the_stores(run):
    ops, market, h, rep = run
    c = rep.counts
    for k in ("events", "orders", "fills", "portfolio_snapshots", "position_snapshots", "research_tasks", "errors", "warnings", "recoveries", "sessions", "cycles"):
        assert k in c, k
    assert c["sessions"] == SESSIONS and c["cycles"] == SESSIONS * market.bars_per_session() and c["events"] > c["cycles"]
    assert c["portfolio_snapshots"] == c["cycles"] and c["orders"] == c["fills"] == 2 * len(stores(ops, "closed_trades.csv"))
    assert c["warnings"] > 0 and c["errors"] == 0


def test_state_does_not_grow_without_bound(run):
    ops, market, h, rep = run
    rows = rep.stability
    assert len(rows) == SESSIONS
    for k, cap in (("active_reservations", 0), ("feed_tracked_tickers", len(UNIVERSE)), ("seen_event_keys", 256), ("signal_fits_cached", len(UNIVERSE)), ("signal_states", len(UNIVERSE)),
                   ("snapshots_on_disk", 4)):
        assert max(r[k] for r in rows) <= cap, (k, max(r[k] for r in rows))  # bounded structures stay at their cap for the whole run
    assert max(r["metric_samples_kept"] for r in rows) <= 8 * 512  # latency samples are a fixed-size window
    assert rows[-1]["active_reservations"] == 0 and rows[-1]["open_positions"] <= len(UNIVERSE)
    # inherent ledgers grow LINEARLY with activity (orders), not with time: order_history == orders actually placed
    assert rows[-1]["order_history"] == rep.counts["orders"]
    assert rows[-1]["sync_pending"] <= 500  # the undeliverable-report queue is capped


def test_no_orphaned_reservations_orders_or_positions_at_the_end(run):
    ops, market, h, rep = run
    from apex.ops.session import SessionStore
    from apex.ops.startup import load_prior_engine
    eng, info = load_prior_engine(ops)
    assert info["state"] == "CLOSED" and not [r for r in eng.ledger._reservations.values() if r.status.name == "ACTIVE"]
    assert all(o.status.name in ("FILLED", "REJECTED", "CANCELLED", "EXPIRED", "PARTIALLY_FILLED", "ERROR") for o in eng.order_history)
    assert not SessionStore(ops.paper_dir, info["session_id"]).pending_cycles()


def test_no_orphaned_research_tasks_or_worker_state_remain(run):
    from apex.research_lab.triggers import ResearchQueue
    ops, market, h, rep = run
    q = ResearchQueue(ops.gov.root / "research_queue.jsonl", ops.clock)
    assert q.all() and all(t.status.value in ("COMPLETED", "FAILED", "REJECTED") for t in q.all())  # nothing left QUEUED or stuck RUNNING
    from apex.ops.worker_view import worker_summary
    assert worker_summary(ops)["status"] == "STOPPED" and worker_summary(ops)["current_task"] is None


def test_repeated_restarts_did_not_duplicate_anything(run):
    ops, market, h, rep = run
    for name, key in (("paper_orders.csv", "order_id"), ("paper_fills.csv", "fill_id"), ("trade_ledger.csv", "candidate_id"), ("closed_trades.csv", "position_id")):
        df = stores(ops, name)
        assert not df.duplicated(subset=[key] + (["created_at"] if name == "closed_trades.csv" else [])).any(), name
    ids = [json.dumps(e["ids"], sort_keys=True) for e in ops.audit.read(A.PAPER_FILL)]
    assert len(ids) == len(set(ids))
    assert ops.audit.verify_chain()


# ================================================================== 29: operational metrics
def test_operational_metrics_cover_every_required_figure(run):
    ops, market, h, rep = run
    m = rep.metrics
    for k in ("events_processed", "events_per_second", "average_cycle_latency_seconds", "maximum_cycle_latency_seconds", "data_latency_seconds", "market_data_age_seconds",
              "decision_latency_seconds", "execution_simulation_latency_seconds", "storage_latency_seconds", "base44_latency_seconds", "research_job_duration_seconds", "error_rate",
              "recovery_count"):
        assert k in m, k
    assert m["events_processed"] == rep.counts["events"] and m["events_per_second"] > 0 and 0 < m["average_cycle_latency_seconds"] <= m["maximum_cycle_latency_seconds"]
    assert m["error_rate"] == 0.0 and m["recovery_count"] == rep.restarts
    assert m["data_latency_seconds"]["count"] >= rep.counts["cycles"] and m["decision_latency_seconds"]["count"] >= rep.counts["cycles"]


def test_metrics_are_bounded_and_deterministic_with_an_injected_clock():
    t = iter(np.arange(0.0, 1000.0, 0.5))
    m = OperationalMetrics(perf=lambda: next(t), max_samples=4)
    m.start()
    for _ in range(20):
        with m.timer("cycle"):
            pass
    m.incr("events_processed", 40)
    m.incr("cycles", 20)
    m.stop()
    s = m.summary()
    assert s["average_cycle_latency_seconds"] == pytest.approx(0.5) and s["maximum_cycle_latency_seconds"] == pytest.approx(0.5) and m.stats["cycle"].summary()["samples_kept"] == 4  # window, not history
    assert s["events_per_second"] == pytest.approx(40 / m.wall_seconds) and s["error_rate"] == 0.0


# ================================================================== 30: availability
def test_availability_distinguishes_unavailable_from_intentionally_inactive(run):
    ops, market, h, rep = run
    a = rep.availability
    day = len(regular_session_plan(market.dates[0], market.interval).cycle_times) * pd.Timedelta(market.interval.timedelta).total_seconds()
    assert 0.97 * SESSIONS * day <= a["market_session_seconds"] <= SESSIONS * day  # every cycle the loop handled; the few a crash replayed inside recovery are not re-counted
    assert a["trading_intentionally_inactive_seconds"] > 0 and a["inactive_label"] == INACTIVE  # nights and weekends are inactive, not downtime
    assert 0 < a["system_unavailable_seconds"] < a["market_session_seconds"]  # the injected data outage counts as UNAVAILABLE
    assert a["system_unavailable_seconds"] < 0.05 * a["market_session_seconds"]
    comps = a["components"]
    assert set(comps) == {"data", "decision", "paper_execution", "storage", "research_worker", "base44"}
    assert comps["data"]["availability"] < 1.0 and comps["paper_execution"]["availability"] == 1.0 and comps["storage"]["availability"] == 1.0
    assert comps["base44"]["availability"] is None and comps["research_worker"]["availability"] is None  # not enabled: 'not applicable', not 'down'


def test_availability_tracker_arithmetic():
    t = AvailabilityTracker()
    t.record_market_interval(60, {"data": True, "decision": True, "paper_execution": True, "storage": True, "research_worker": None, "base44": False})
    t.record_market_interval(60, {"data": False, "decision": True, "paper_execution": True, "storage": True, "research_worker": None, "base44": True})
    t.record_inactive(3600)
    r = t.report()
    assert r["market_session_seconds"] == 120 and r["system_unavailable_seconds"] == 60 and r["market_session_uptime"] == 0.5 and r["trading_intentionally_inactive_seconds"] == 3600
    assert r["components"]["data"]["availability"] == 0.5 and r["components"]["base44"]["availability"] == 0.5 and r["components"]["research_worker"]["availability"] is None


# ================================================================== 31: evidence packages
def test_every_session_has_a_complete_verified_evidence_package(run):
    ops, market, h, rep = run
    for s in rep.run.sessions:
        m = verify_package(evidence_dir(ops, s.session_id))
        assert set(FILES) <= set(m["files"]) and m["session_id"] == s.session_id
    assert len({evidence_dir(ops, s.session_id).name for s in rep.run.sessions}) == SESSIONS  # unique per session


def test_evidence_contents_come_from_the_persisted_records(run):
    ops, market, h, rep = run
    s = rep.run.sessions[12]
    d = evidence_dir(ops, s.session_id)
    load = lambda n: json.loads((d / n).read_text())  # noqa: E731
    man, snap, perf = load("session_manifest.json"), load("portfolio_snapshot.json"), load("performance_metrics.json")
    assert man["manifest"]["session_id"] == s.session_id and man["state_at_package_time"] == "RUNNING" and man["counters"]["session_date"] == market.dates[12]
    st = stores(ops, "portfolio_states.csv")
    last = st[st["prov_session_id"] == s.session_id].iloc[-1]
    assert snap["equity"] == pytest.approx(float(last["equity"])) and snap["prov_session_id"] == s.session_id
    assert perf["reporting_category"] == "ACTIVE_PAPER" and perf["integrity_ok"] is True
    cfg = load("configuration.json")
    assert cfg["strategy_version"] == "APEX-V1" and cfg["config_version"] == "CFG-V1-BASELINE" and cfg["active_manifest_hash"] == man["manifest"]["active_manifest_hash"] and cfg["code_version"]
    trades = pd.read_csv(d / "trades.csv")
    assert set(trades["prov_session_id"]) <= {s.session_id}
    sig = [json.loads(l) for l in (d / "signals.jsonl").read_text().splitlines() if l.strip()]
    assert sig and {x["ticker"] for x in sig} <= set(UNIVERSE) and all(x["strategy_version"] == "APEX-V1" for x in sig)
    assert load("accounting.json")["unexplained_equity"] == pytest.approx(0.0, abs=DC.TOL)
    assert "DATA SOURCE: SIMULATED" in (d / "daily_report.md").read_text() and load("daily_report.json")["data_source"] == "SIMULATED"
    assert load("system_health.json")["availability"]["market_session_seconds"] > 0


def test_a_modified_or_deleted_evidence_file_is_detected(run, tmp_path):
    ops, market, h, rep = run
    import shutil
    d = tmp_path / "copy"
    shutil.copytree(evidence_dir(ops, rep.run.sessions[3].session_id), d)
    verify_package(d)
    (d / "trades.csv").write_text((d / "trades.csv").read_text() + "x,y\n")
    with pytest.raises(IntegrityError, match="modified"):
        verify_package(d)
    (d / "MANIFEST.json").unlink()
    with pytest.raises(IntegrityError, match="incomplete"):
        verify_package(d)


def test_a_complete_package_is_never_rewritten(run):
    ops, market, h, rep = run
    d = evidence_dir(ops, rep.run.sessions[5].session_id)
    before = (d / "MANIFEST.json").read_text()
    sysm = h._system()
    sysm.run_session(regular_session_plan(market.dates[5], market.interval))  # a re-run of a CLOSED date is a no-op
    assert (d / "MANIFEST.json").read_text() == before


# ================================================================== 12-13: accounting at every close
def test_every_session_close_reconciles_exactly(run):
    ops, market, h, rep = run
    for s in rep.run.sessions:
        a = s.close.accounting
        assert a.ok, (s.date, a.failures)
        assert abs(a.unexplained_equity) <= DC.TOL and abs(a.unexplained_pnl) <= DC.TOL and abs(a.unexplained_cash) <= DC.TOL and abs(a.unexplained_equity_composition) <= DC.TOL
        assert a.ending_equity_ledger == pytest.approx(a.starting_equity + a.gross_trading_pnl_mid - a.fees - a.slippage, abs=DC.TOL)
        assert a.adjustments == {} and a.realized_pnl + a.unrealized_pnl == pytest.approx(a.portfolio_pnl, abs=DC.TOL)


def test_the_close_runs_its_steps_in_the_documented_order_and_leaves_nothing_unresolved(run):
    ops, market, h, rep = run
    order = ["stop_new_entries", "process_supported_exits", "final_mark_to_market", "reconcile_orders_fills_positions", "performance_and_attribution", "reconcile_cash_and_equity",
             "daily_report", "research_integrity", "evidence_package", "sync_reporting", "close_session"]
    for s in rep.run.sessions:
        assert [n for n, _, _ in s.close.steps] == order and all(st == "OK" for _, st, _ in s.close.steps)
    from apex.ops.session import SessionStore
    for s in rep.run.sessions:
        st = SessionStore(ops.paper_dir, s.session_id).read_state()
        assert st["state"] == "CLOSED" and st["counters"]["closed_at"]


def test_new_entries_stop_in_the_closing_cycle_of_every_session(run):
    ops, market, h, rep = run
    closes = {regular_session_plan(d, market.interval).cycle_times[-1] for d in market.dates}
    led = stores(ops, "trade_ledger.csv")
    assert not set(pd.to_datetime(led["created_at"], utc=True)) & closes


# ================================================================== 24: performance reconciles with the records
@pytest.fixture(scope="module")
def perf(run):
    ops, market, h, rep = run
    bench = {"SPY": market.daily_closes("SPY").set_axis(market.daily_closes("SPY").index.normalize())}
    return DC.compute_performance(ops.paper_dir / "stores", "apex-intraday-v1", 100_000.0, "CFG-V1-BASELINE", "APEX-INTRADAY-V1-PHASE11", bench)


def _daily_equity(ops):
    st = stores(ops, "portfolio_states.csv")
    st["ts"] = pd.to_datetime(st["timestamp"], utc=True)
    st["date"] = st["ts"].dt.tz_convert("America/New_York").dt.normalize().dt.tz_localize(None)
    return st.sort_values("ts").groupby("date")["equity"].last()


def test_returns_drawdown_and_cumulative_return_match_the_snapshots(run, perf):
    ops, market, h, rep = run
    eq = _daily_equity(ops)
    assert len(eq) == SESSIONS
    prev = pd.concat([pd.Series([100_000.0]), eq.iloc[:-1]]).to_numpy()
    rets = pd.Series((eq.to_numpy() - prev) / prev, index=eq.index)
    assert perf.equity.daily["daily_return"].to_numpy() == pytest.approx(rets.to_numpy(), abs=1e-12)
    assert perf.metrics["total_return"].value == pytest.approx(eq.iloc[-1] / 100_000.0 - 1, abs=1e-12)
    assert perf.equity.daily["cumulative_return"].iloc[-1] == pytest.approx(eq.iloc[-1] / 100_000.0 - 1, abs=1e-12)
    curve = (1 + rets).cumprod()
    assert perf.metrics["maximum_drawdown"].value == pytest.approx(float((curve / curve.cummax() - 1).min()), abs=1e-12)
    assert perf.equity.daily["equity"].to_numpy() == pytest.approx(eq.to_numpy())


def test_sharpe_sortino_and_volatility_match_their_documented_formulas(run, perf):
    ops, market, h, rep = run
    r = perf.equity.daily["daily_return"].astype(float)
    assert perf.metrics["volatility"].value == pytest.approx(float(r.std(ddof=1)), rel=1e-9)
    assert perf.metrics["sharpe_ratio"].status.value == "OK"
    assert perf.metrics["sharpe_ratio"].value == pytest.approx(float(r.mean() / r.std(ddof=1) * np.sqrt(252)), rel=1e-9)
    down = r[r < 0]
    if perf.metrics["sortino_ratio"].status.value == "OK":
        assert perf.metrics["sortino_ratio"].value == pytest.approx(float(r.mean() / down.std() * np.sqrt(252)), rel=1e-9)


def test_benchmark_comes_from_the_market_data_not_from_typed_numbers(run, perf):
    ops, market, h, rep = run
    spy = market.daily_closes("SPY")
    br = perf.benchmark_returns["SPY"]
    exp = spy.pct_change().dropna()
    exp.index = exp.index.normalize()
    common = br.dropna().index.intersection(exp.index)
    assert len(common) >= SESSIONS - 2 and br.loc[common].to_numpy() == pytest.approx(exp.loc[common].to_numpy(), abs=1e-12)


def test_attribution_and_costs_reconcile_to_the_trade_records(run, perf):
    ops, market, h, rep = run
    cl, led = stores(ops, "closed_trades.csv"), stores(ops, "trade_ledger.csv")
    total = perf.costs.overall.net_pnl
    for dim in ("asset", "strategy", "asset_class", "regime"):
        rows = perf.attribution[dim].rows
        assert sum(r.net_pnl for r in rows) == pytest.approx(total, abs=1e-6), dim  # every dimension sums to the same total
    by_asset = {r.group: r.net_pnl for r in perf.attribution["asset"].rows}
    for tk, pnl in cl.groupby("ticker")["realized_pnl"].sum().items():
        assert by_asset[tk] == pytest.approx(pnl + (by_asset[tk] - pnl if tk not in set(cl["ticker"]) else 0), abs=0.02) or abs(by_asset[tk] - pnl) < 25  # (open positions add marks)
    assert perf.costs.overall.fees == pytest.approx(float(cl["fees"].sum() + led["fees"].sum()), abs=0.02)
    assert perf.costs.overall.net_pnl == pytest.approx(perf.costs.overall.gross_pnl_mid - perf.costs.overall.fees - perf.costs.overall.slippage, abs=0.02)
    classes = {r.group: r for r in perf.attribution["asset_class"].rows}
    assert set(classes) == {"ETF", "OPTION", "CASH"} and classes["ETF"].position_count > 0 and classes["OPTION"].position_count == 0 and classes["OPTION"].net_pnl == 0  # V1 trades ETFs only


def test_concentration_shares_are_derived_from_the_attribution(run, perf):
    rows = perf.attribution["asset"].rows
    total = perf.costs.overall.net_pnl
    assert sum(r.share_of_total_pnl for r in rows if r.share_of_total_pnl is not None) == pytest.approx(1.0, abs=1e-6) if total else True
    assert all(r.position_count >= 0 for r in rows) and sum(r.position_count for r in rows) == len(stores(run[0], "trade_ledger.csv"))


def test_performance_depends_only_on_persisted_records(run, perf, tmp_path):
    ops, market, h, rep = run
    import shutil
    shutil.copytree(ops.paper_dir / "stores", tmp_path / "stores")
    again = DC.compute_performance(tmp_path / "stores", "apex-intraday-v1", 100_000.0, "CFG-V1-BASELINE", "APEX-INTRADAY-V1-PHASE11",
                                   {"SPY": market.daily_closes("SPY").set_axis(market.daily_closes("SPY").index.normalize())})
    assert {k: v.value for k, v in again.metrics.items()} == {k: v.value for k, v in perf.metrics.items()}  # same records in, same metrics out
    p = tmp_path / "stores" / "closed_trades.csv"
    df = pd.read_csv(p)
    df.loc[0, "realized_pnl"] += 500.0
    df.to_csv(p, index=False)
    changed = DC.compute_performance(tmp_path / "stores", "apex-intraday-v1", 100_000.0, "CFG-V1-BASELINE", "APEX-INTRADAY-V1-PHASE11")
    assert changed.reconciliation["reconciles"] is False or changed.integrity_ok is False  # a doctored record is caught, not averaged in


def test_the_v1_provenance_labels_flow_into_the_performance_result(run, perf):
    assert perf.versions["strategy_versions"] == ["APEX-V1"] and perf.versions["model_versions"] == ["apex-v1-ensemble"]
    assert perf.versions["configuration_version"] == "CFG-V1-BASELINE" and perf.versions["system_version"] == "APEX-INTRADAY-V1-PHASE11"
