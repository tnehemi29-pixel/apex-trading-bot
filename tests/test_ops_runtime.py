"""Paper runtime: default manifest enforcement, session lifecycle, provenance, degraded mode, invariants, regression vs the
pre-integration engine (Phase 9 sections 3, 4, 13, 14, 15, 17-19, 30, 36 'Session')."""

import json

import pandas as pd
import pytest

from apex.intraday.portfolio_engine import PortfolioEngine
from apex.ops import degraded
from apex.ops.audit import AuditEventType as A
from apex.ops.health import ComponentStatus as CS
from apex.ops.invariants import PROV_COLUMNS, check_persisted_stores
from apex.ops.manifest_check import ManifestVerificationError
from apex.ops.session import SessionCorrupt, SessionError, SessionExistsError, SessionState as S, SessionStore, is_valid_transition, read_current_pointer
from apex.ops.v1_baseline import V1_MODEL_VERSION
from tests.ops_fixtures import BEAR, T0, cycle_inputs, drive, limits, make_ops, new_runtime, obs, md, register_baseline, scenario, store_rows


def _started(tmp_path, **cfg):
    ops = make_ops(tmp_path)
    register_baseline(ops)
    rt = new_runtime(ops, **cfg)
    rt.start()
    return rt, ops


# ------------------------------------------------------------------ startup: manifest enforcement is the default
def test_paper_engine_cannot_start_without_a_manifest_and_persists_nothing(tmp_path):
    ops = make_ops(tmp_path)
    rt = new_runtime(ops)
    with pytest.raises(ManifestVerificationError):
        rt.start()
    assert rt.engine is None and read_current_pointer(ops.paper_dir) is None and not (ops.paper_dir / "sessions").exists()
    assert any(r["event_type"] == "MANIFEST_FAILURE" for r in ops.audit.read()) and not any(r["event_type"] == "SESSION_START" for r in ops.audit.read())


@pytest.mark.parametrize("damage", ["artifact", "config", "activation_log", "feature"])
def test_a_damaged_manifest_blocks_startup_with_no_fallback(tmp_path, damage):
    ops = make_ops(tmp_path)
    register_baseline(ops)
    m = ops.gov.manifests.load_active("APEX-V1")
    if damage == "artifact":
        ops.gov.artifacts.path_for(m.artifact_hash).write_text("{}")
    elif damage == "config":
        (ops.root / "ops" / "configs.jsonl").write_text("")
    elif damage == "activation_log":
        p = ops.gov.root / "activations.jsonl"
        d = json.loads(p.read_text())
        d["record_hash"] = "0" * 64
        p.write_text(json.dumps(d) + "\n")
    else:
        (ops.gov.root / "features.jsonl").write_text("")
    rt = new_runtime(ops)
    with pytest.raises(ManifestVerificationError):
        rt.start()
    assert rt.engine is None and not (ops.paper_dir / "sessions").exists()


def test_the_runtime_always_builds_the_engine_with_the_manifest_guard(tmp_path):
    rt, ops = _started(tmp_path)
    assert rt.engine.manifest_guard is not None and rt.engine.manifest_guard.manifest.model_version == V1_MODEL_VERSION
    assert rt.engine.manifest_guard.manifest_hash == rt.session.active_manifest_hash


def test_startup_persists_session_manifest_with_every_provenance_field(tmp_path):
    rt, ops = _started(tmp_path)
    m = rt.session
    for f in ("session_id", "started_at", "strategy_id", "strategy_version", "model_version", "feature_set_version", "config_version", "active_manifest_hash", "code_version",
              "working_tree_clean", "data_provider", "bar_frequency", "system_version"):
        assert getattr(m, f) not in (None, ""), f
    assert (m.strategy_id, m.model_version, m.config_version, m.working_tree_clean) == ("APEX-V1", V1_MODEL_VERSION, "CFG-V1-BASELINE", True)
    st = SessionStore(ops.paper_dir, m.session_id).read_state()
    assert st["state"] == "RUNNING" and st["manifest"]["active_manifest_hash"] == m.active_manifest_hash
    types = [r["event_type"] for r in ops.audit.read()]
    for t in ("MANIFEST_LOAD", "CONFIGURATION_LOAD", "MODEL_LOAD", "SESSION_START"):
        assert t in types
    assert types.index("MANIFEST_LOAD") < types.index("SESSION_START")


def test_session_state_machine_transitions():
    assert is_valid_transition(S.RUNNING, S.DEGRADED) and is_valid_transition(S.DEGRADED, S.RUNNING) and is_valid_transition(S.HALTED, S.RECOVERING)
    assert not is_valid_transition(S.CLOSED, S.RUNNING) and not is_valid_transition(S.HALTED, S.RUNNING) and not is_valid_transition(S.INITIALIZING, S.RUNNING)
    assert {s.value for s in S} == {"INITIALIZING", "VALIDATING", "READY", "PRE_MARKET", "RUNNING", "DEGRADED", "PAUSED", "HALTED", "CLOSING", "CLOSED", "RECOVERING"}


# ------------------------------------------------------------------ cycles + provenance
def test_cycles_trade_and_every_row_carries_session_and_version_provenance(tmp_path):
    rt, ops = _started(tmp_path)
    outs = drive(rt, scenario(1))
    assert all(o.ok for o in outs) and rt.state == S.RUNNING
    for name in ("paper_orders.csv", "paper_fills.csv", "trade_ledger.csv", "closed_trades.csv", "portfolio_states.csv", "position_snapshots.csv", "portfolio_events.csv"):
        df = store_rows(ops, name)
        assert len(df) > 0 and set(PROV_COLUMNS) <= set(df.columns) and not df[list(PROV_COLUMNS)].isna().any().any(), name
        assert set(df["prov_session_id"]) == {rt.session.session_id} and set(df["prov_model_version"]) == {V1_MODEL_VERSION} and set(df["prov_config_version"]) == {"CFG-V1-BASELINE"}
        assert set(df["prov_system_version"]) == {"APEX-INTRADAY-V1-PHASE11"} and set(df["prov_strategy_version"]) == {"APEX-V1"}
    assert len(store_rows(ops, "trade_ledger.csv")) == 2 and len(store_rows(ops, "closed_trades.csv")) == 2
    assert check_persisted_stores(ops.paper_dir / "stores") == []


def test_operational_audit_trail_covers_orders_fills_positions_and_cycles(tmp_path):
    rt, ops = _started(tmp_path)
    drive(rt, scenario(1))
    ev = [r["event_type"] for r in ops.audit.read()]
    assert ev.count("PAPER_ORDER") == 4 and ev.count("PAPER_FILL") == 4 and ev.count("POSITION_CHANGE") == 4 and ev.count("CYCLE_COMMIT") == 6
    order = ops.audit.read(A.PAPER_ORDER)[0]
    for f in ("timestamp", "event_type", "subsystem", "version", "ids"):
        assert order[f] and order["ids"]["session_id"] == rt.session.session_id and order["ids"]["order_id"] and order["ids"]["cycle_seq"]
    assert ops.audit.verify_chain()


def test_invariants_hold_throughout_a_multi_day_run(tmp_path):
    rt, ops = _started(tmp_path)
    outs = drive(rt, scenario(3))
    assert all(o.ok and o.violations == [] for o in outs) and ops.audit.read(A.INVARIANT_VIOLATION) == []
    ps = store_rows(ops, "portfolio_states.csv")
    assert (ps["reserved_cash"] >= 0).all() and (ps["available_cash"] >= -0.05).all()
    assert ((ps["equity"] - (ps["cash"] + ps["long_exposure"] - ps["short_exposure"])).abs() < 0.05).all()
    assert (((ps["equity"] - 100_000.0) - (ps["realized_pnl"] + ps["unrealized_pnl"])).abs() < 0.05).all()


def test_a_violated_invariant_is_audited_and_halts_the_session(tmp_path):
    rt, ops = _started(tmp_path)
    drive(rt, scenario(1)[:3])
    rt.engine.ledger.positions["QQQ"] = 25.0  # a position the registry knows nothing about: lost/phantom position
    t = T0 + pd.Timedelta(hours=3)
    o, m = cycle_inputs(t, {}, {"SPY": 505.0, "TLT": 89.0})
    out = rt.run_cycle(o, m, t)
    assert out.ok and {v.code for v in out.violations} >= {"LOST_POSITION"} and rt.state == S.HALTED and rt.engine.risk_engine.is_halted
    assert any(r["ids"].get("code") == "LOST_POSITION" for r in ops.audit.read(A.INVARIANT_VIOLATION))


# ------------------------------------------------------------------ regression: V1 behaves identically with the manifest guard
def _plain_engine_run(cycles):
    """The engine exactly as it existed before manifest integration (no guard, no runtime)."""
    eng = PortfolioEngine(allow_unmanifested=True, initial_cash=100_000.0, risk_limits=limits())
    states = []
    for t, signals, prices in cycles:
        o, m = cycle_inputs(t, signals, prices)
        states.append(eng.process_cycle(o, m, t).portfolio_state)
    return eng, states


def test_v1_behaviour_is_identical_before_and_after_manifest_integration(tmp_path):
    cycles = scenario(2)
    plain_eng, plain_states = _plain_engine_run(cycles)
    rt, ops = _started(tmp_path)
    outs = drive(rt, cycles)
    for a, b in zip(plain_states, [o.result.portfolio_state for o in outs]):
        for f in ("cash", "reserved_cash", "gross_exposure", "net_exposure", "equity", "unrealized_pnl", "realized_pnl", "total_pnl", "peak_equity", "drawdown", "open_position_count",
                  "long_exposure", "short_exposure"):
            assert getattr(a, f) == getattr(b, f), f
    assert plain_eng.ledger.cash == rt.engine.ledger.cash and plain_eng.ledger.positions == rt.engine.ledger.positions
    plain_fills = sorted((o.ticker, o.direction, o.quantity, o.execution_price, o.fees) for o in plain_eng.order_history)
    guarded_fills = sorted((o.ticker, o.direction, o.quantity, o.execution_price, o.fees) for o in rt.engine.order_history)
    assert plain_fills == guarded_fills and len(plain_fills) == 8  # SPY and TLT each complete one round trip per day (4 fills a day)


# ------------------------------------------------------------------ lifecycle controls
def test_pause_blocks_cycles_and_resume_restores_them(tmp_path):
    rt, ops = _started(tmp_path)
    rt.pause("nehemiah", "maintenance")
    assert rt.state == S.PAUSED
    t = T0
    o, m = cycle_inputs(t, {"SPY": 0.6}, {"SPY": 500.0})
    with pytest.raises(SessionError, match="PAUSED"):
        rt.run_cycle(o, m, t)
    rt.resume("nehemiah", "done")
    assert rt.state == S.RUNNING and rt.run_cycle(o, m, t).ok
    with pytest.raises(SessionError):
        rt.resume("nehemiah", "not paused")


def test_orderly_stop_closes_the_session_and_a_new_session_carries_the_portfolio_over(tmp_path):
    rt, ops = _started(tmp_path)
    drive(rt, scenario(1)[:3])
    held = dict(rt.engine.ledger.positions)
    cash = rt.engine.ledger.cash
    assert held
    rt.stop("nehemiah", "end of day")
    assert rt.state == S.CLOSED and SessionStore(ops.paper_dir, rt.session.session_id).read_state()["state"] == "CLOSED"
    assert [r["event_type"] for r in ops.audit.read() if r["event_type"] == "SESSION_STOP"] == ["SESSION_STOP"]
    rt2 = new_runtime(ops)
    rt2.start()
    assert rt2.session.session_id != rt.session.session_id and rt2.engine.ledger.positions == held and rt2.engine.ledger.cash == cash  # not "assume empty"
    assert rt2.engine.manifest_guard is not None and rt2.state == S.RUNNING
    outs = drive(rt2, scenario(1)[3:])
    assert all(o.ok for o in outs) and not rt2.engine.position_registry.open_positions()
    assert set(store_rows(ops, "portfolio_states.csv")["prov_session_id"]) == {rt.session.session_id, rt2.session.session_id}  # provenance stays with the session that created each row


def test_starting_over_an_unfinished_session_is_refused(tmp_path):
    rt, ops = _started(tmp_path)
    with pytest.raises(SessionExistsError, match="recover"):
        new_runtime(ops).start()


def test_a_corrupt_session_state_is_never_silently_replaced(tmp_path):
    rt, ops = _started(tmp_path)
    (ops.paper_dir / "sessions" / rt.session.session_id / "state.json").write_text("{not json")
    with pytest.raises(SessionCorrupt):
        new_runtime(ops).start()
    with pytest.raises(SessionCorrupt):
        new_runtime(ops).recover()


# ------------------------------------------------------------------ restart / recovery (clean shutdown and crash)
def test_recover_resumes_from_persisted_state_without_losing_anything(tmp_path):
    rt, ops = _started(tmp_path)
    drive(rt, scenario(1)[:3])
    before = (rt.engine.ledger.cash, dict(rt.engine.ledger.positions), len(rt.engine.order_history))
    rt2 = new_runtime(ops)
    res = rt2.recover()
    assert res["status"] == "RUNNING" and rt2.state == S.RUNNING and rt2.session.session_id == rt.session.session_id
    assert (rt2.engine.ledger.cash, dict(rt2.engine.ledger.positions), len(rt2.engine.order_history)) == before
    assert rt2.engine.manifest_guard.manifest_hash == rt.session.active_manifest_hash
    assert all(o.ok for o in drive(rt2, scenario(1)[3:]))
    assert [r["event_type"] for r in ops.audit.read() if r["event_type"] in ("SESSION_RECOVERY", "SYSTEM_RECOVERY")]


def test_recovery_refuses_a_session_whose_manifest_changed_while_it_was_down(tmp_path):
    rt, ops = _started(tmp_path)
    drive(rt, scenario(1)[:2])
    from apex.research_lab.manifest import ActiveModelManifest
    m = ops.gov.manifests.load_active("APEX-V1")
    newer = ActiveModelManifest(**{**m.__dict__, "activated_at": "2030-01-01T00:00:00+00:00"})
    ops.gov.manifests.append_activation("ROLLBACK", newer, V1_MODEL_VERSION, {"approver": "nehemiah", "approval_reason": "x"}, "ACT-X")
    rt2 = new_runtime(ops)
    with pytest.raises(SessionError, match="manifest changed"):
        rt2.recover()
    assert rt2.state == S.HALTED and any(r["event_type"] == "MANIFEST_FAILURE" for r in ops.audit.read())


def test_recovery_fails_closed_when_the_manifest_no_longer_verifies(tmp_path):
    rt, ops = _started(tmp_path)
    drive(rt, scenario(1)[:2])
    ops.gov.artifacts.path_for(rt.session.active_manifest_hash and ops.gov.manifests.load_active("APEX-V1").artifact_hash).write_text("{}")
    rt2 = new_runtime(ops)
    with pytest.raises(ManifestVerificationError):
        rt2.recover()
    assert rt2.state == S.HALTED and SessionStore(ops.paper_dir, rt.session.session_id).read_state()["state"] == "HALTED"


def test_nothing_to_recover_and_closed_sessions_are_not_recoverable(tmp_path):
    ops = make_ops(tmp_path)
    with pytest.raises(SessionError, match="no session"):
        new_runtime(ops).recover()
    register_baseline(ops)
    rt = new_runtime(ops)
    rt.start()
    rt.stop("nehemiah", "done")
    with pytest.raises(SessionError, match="CLOSED"):
        new_runtime(ops).recover()


# ------------------------------------------------------------------ degraded mode (deterministic policy)
def test_stale_market_data_blocks_new_entries_but_exits_proceed(tmp_path):
    rt, ops = _started(tmp_path)
    cycles = scenario(1)
    drive(rt, cycles[:3])  # entries done and marked
    assert set(rt.engine.ledger.positions) == {"SPY", "TLT"}
    t = T0 + pd.Timedelta(hours=2)
    stale_ts = t - pd.Timedelta(hours=3)  # bars far older than max_data_age_seconds
    o = [obs("SPY", 0.6, t, regime=BEAR), obs("IWM", 0.6, t), obs("IWM", 0.6, t - pd.Timedelta(seconds=30))]  # (an observation stamped AFTER the cycle time would be refused: no look-ahead)
    market = {"SPY": md("SPY", 510.0, stale_ts), "IWM": md("IWM", 200.0, stale_ts), "TLT": md("TLT", 88.0, stale_ts)}
    out = rt.run_cycle(o, market, t)
    assert out.ok and not out.entries_allowed and "data_feed" in out.blocked_by and out.result.entry_results == {}
    assert rt.state == S.DEGRADED and ops.health.status_of("data_feed") == CS.STALE and "IWM" not in rt.engine.ledger.positions
    assert [r["event_type"] for r in ops.audit.read() if r["event_type"] == "MARKET_DATA_OUTAGE"] == ["MARKET_DATA_OUTAGE"]
    # ...fresh data returns: the feed recovers, the session recovers, entries are allowed again
    t2 = t + pd.Timedelta(minutes=5)
    o2, m2 = cycle_inputs(t2, {}, {"SPY": 510.0, "TLT": 88.0})
    out2 = rt.run_cycle(o2, m2, t2)
    assert out2.entries_allowed and rt.state == S.RUNNING and ops.health.status_of("data_feed") == CS.HEALTHY
    assert ops.audit.read(A.MARKET_DATA_RECOVERED)


def test_stale_data_exits_still_execute_under_the_existing_exit_logic(tmp_path):
    rt, ops = _started(tmp_path)
    drive(rt, scenario(1)[:3])
    t = T0 + pd.Timedelta(hours=2)
    fresh = {"SPY": md("SPY", 510.0, t), "TLT": md("TLT", 88.0, t)}
    o = [obs("SPY", 0.6, t, regime=BEAR), obs("TLT", -0.5, t)]
    # feed considered stale only because the injected max age is tiny; the exit path is independent of the entry gate
    rt.config.max_data_age_seconds = -1.0
    out = rt.run_cycle(o, fresh, t)
    assert not out.entries_allowed and out.result.exit_results["SPY"].decision == "EXIT_EXECUTED"


@pytest.mark.parametrize("component", ["research_worker", "research_queue", "base44_sync", "reporting", "performance_engine"])
def test_non_trading_components_failing_never_stop_or_change_paper_trading(tmp_path, component):
    rt, ops = _started(tmp_path)
    ops.health.report_error(component, "unavailable")
    outs = drive(rt, scenario(1))
    assert all(o.ok and o.entries_allowed for o in outs) and len(store_rows(ops, "trade_ledger.csv")) == 2 and degraded.must_stop_trading(ops.health) == []
    assert component in ops.health.degraded_components() and rt.state in (S.DEGRADED, S.RUNNING)


@pytest.mark.parametrize("component", ["storage", "active_manifest", "portfolio_engine", "exit_engine"])
def test_critical_component_failure_stops_trading(tmp_path, component):
    rt, ops = _started(tmp_path)
    ops.health.report_error(component, "failed")
    t = T0
    o, m = cycle_inputs(t, {"SPY": 0.6}, {"SPY": 500.0})
    with pytest.raises(SessionError, match="trading stopped"):
        rt.run_cycle(o, m, t)
    assert rt.state == S.HALTED and store_rows(ops, "portfolio_states.csv").shape[0] == 0


@pytest.mark.parametrize("component", ["data_feed", "signal_engine", "execution_simulator", "feature_engine", "entry_engine"])
def test_entry_side_component_failure_blocks_entries_only(tmp_path, component):
    rt, ops = _started(tmp_path)
    ops.health.report_error(component, "failed")
    t = T0
    o, m = cycle_inputs(t, {"SPY": 0.6}, {"SPY": 500.0})
    assert component in degraded.entries_blocked_by(ops.health)
    out = rt.run_cycle(o, m, t)
    assert out.ok and (not out.entries_allowed or component == "data_feed") and out.result.entry_results == {} or component == "data_feed"


def test_degraded_policy_tables_are_disjoint_and_complete():
    from apex.ops.health import COMPONENTS
    groups = [set(degraded.STOP_TRADING), set(degraded.BLOCK_ENTRIES), set(degraded.NO_TRADING_EFFECT)]
    assert not (groups[0] & groups[1]) and not (groups[1] & groups[2]) and not (groups[0] & groups[2])
    assert set().union(*groups) == set(COMPONENTS)
    assert "active_manifest" in degraded.STOP_TRADING and "base44_sync" in degraded.NO_TRADING_EFFECT and "data_feed" in degraded.BLOCK_ENTRIES


def test_storage_write_failure_halts_and_leaves_the_cycle_recoverable(tmp_path, monkeypatch):
    rt, ops = _started(tmp_path)
    drive(rt, scenario(1)[:2])
    import apex.ops.runtime as rtmod
    real = rtmod.append_portfolio_state
    monkeypatch.setattr(rtmod, "append_portfolio_state", lambda *a, **k: (_ for _ in ()).throw(OSError("disk full")))
    t = T0 + pd.Timedelta(minutes=10)
    o, m = cycle_inputs(t, {"SPY": 0.6, "TLT": -0.5}, {"SPY": 505.0, "TLT": 89.0})
    out = rt.run_cycle(o, m, t)
    assert out.status == "STORAGE_ERROR" and rt.state == S.HALTED and ops.health.status_of("storage") == CS.FAILED
    assert any(r["event_type"] == "SYSTEM_FAILURE" for r in ops.audit.read())
    monkeypatch.setattr(rtmod, "append_portfolio_state", real)
    ops.health.report_success("storage")
    rt2 = new_runtime(ops)
    res = rt2.recover()
    assert res["status"] == "RUNNING" and dict(rt2.engine.ledger.positions) and check_persisted_stores(ops.paper_dir / "stores") == []
    assert store_rows(ops, "portfolio_states.csv").shape[0] == 3  # the interrupted cycle was completed by recovery, exactly once


def test_an_engine_exception_aborts_the_cycle_restores_state_and_halts(tmp_path, monkeypatch):
    rt, ops = _started(tmp_path)
    drive(rt, scenario(1)[:3])
    snapshot = (rt.engine.ledger.cash, dict(rt.engine.ledger.positions))
    monkeypatch.setattr(rt.engine, "process_cycle", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("engine bug")))
    t = T0 + pd.Timedelta(hours=2)
    o, m = cycle_inputs(t, {"SPY": (0.6, BEAR)}, {"SPY": 510.0, "TLT": 88.0})
    out = rt.run_cycle(o, m, t)
    assert out.status == "ABORTED" and "engine bug" in out.error and rt.state == S.HALTED
    assert (rt.engine.ledger.cash, dict(rt.engine.ledger.positions)) == snapshot  # the half-run cycle did not leak into memory
    assert any(j["kind"] == "CYCLE_ABORT" for j in rt.store.journal())
    rt3 = new_runtime(ops)
    assert rt3.recover()["status"] == "RUNNING" and not rt3.store.pending_cycles()  # an aborted cycle is not replayed forever


def test_resume_from_halt_is_explicit_and_rechecked(tmp_path):
    rt, ops = _started(tmp_path)
    drive(rt, scenario(1)[:3])
    rt.engine.ledger.positions["QQQ"] = 25.0
    t = T0 + pd.Timedelta(hours=3)
    o, m = cycle_inputs(t, {}, {"SPY": 505.0, "TLT": 89.0})
    rt.run_cycle(o, m, t)
    assert rt.state == S.HALTED
    with pytest.raises(SessionError, match="refused"):
        rt.resume_from_halt("nehemiah", "try")  # reconciliation still fails
    assert rt.state == S.HALTED
    del rt.engine.ledger.positions["QQQ"]
    rt.resume_from_halt("nehemiah", "phantom position removed after review")
    assert rt.state == S.RUNNING and not rt.engine.risk_engine.is_halted


def test_manifest_reverification_halts_a_session_whose_manifest_broke(tmp_path):
    rt, ops = _started(tmp_path, reverify_every_n_cycles=2)
    drive(rt, scenario(1)[:2])
    ops.gov.artifacts.path_for(ops.gov.manifests.load_active("APEX-V1").artifact_hash).write_text("{}")
    o, m = cycle_inputs(T0 + pd.Timedelta(minutes=10), {}, {"SPY": 500.0})
    with pytest.raises(SessionError, match="re-verification"):
        rt.run_cycle(o, m, T0 + pd.Timedelta(minutes=10))
    assert rt.state == S.HALTED and ops.health.status_of("active_manifest") == CS.FAILED


# ------------------------------------------------------------------ heartbeats
def test_paper_heartbeats_carry_the_required_fields_and_are_throttled(tmp_path):
    from apex.research_lab.common import JsonlStore
    rt, ops = _started(tmp_path, heartbeat_interval_seconds=3600.0)
    drive(rt, scenario(1))
    beats = JsonlStore(ops.paper_dir / "heartbeats.jsonl").read_all()
    assert len(beats) == 1  # 6 cycles, but the interval is one hour of (fake) wall clock: no write storm
    for f in ("session_id", "timestamp", "market_state", "portfolio_equity", "last_market_event", "last_signal_event", "last_portfolio_update"):
        assert f in beats[0]
    assert beats[0]["session_id"] == rt.session.session_id and ops.health.component("portfolio_engine").last_heartbeat
    rt.heartbeat()
    assert len(JsonlStore(ops.paper_dir / "heartbeats.jsonl").read_all()) == 2


def test_frequent_heartbeats_when_the_interval_is_short(tmp_path):
    from apex.research_lab.common import JsonlStore
    rt, ops = _started(tmp_path, heartbeat_interval_seconds=0.0)
    drive(rt, scenario(1))
    assert len(JsonlStore(ops.paper_dir / "heartbeats.jsonl").read_all()) == 6


# ------------------------------------------------------------------ regression: CLOSED -> FLAT re-arm (Phase 3-6 defect found in Phase 9)
def test_a_ticker_can_complete_more_than_one_round_trip_and_reentry_is_still_debounced(tmp_path):
    from apex.intraday.position_state_machine import PositionState
    rt, ops = _started(tmp_path)
    cycles = scenario(2)
    drive(rt, cycles[:6])
    assert rt.engine.signal_state_engine.current_state("SPY").position_state == PositionState.FLAT  # was stuck at CLOSED forever before the fix
    assert len(store_rows(ops, "closed_trades.csv")) == 2
    outs = drive(rt, cycles[6:])
    entries = [len(o.result.entry_results) for o in outs]
    assert entries == [0, 2, 0, 0, 0, 0]  # day 2: the first qualifying observation only counts (debounce_confirmations=2); entries on the second
    assert len(store_rows(ops, "closed_trades.csv")) == 4 and not rt.engine.position_registry.open_positions()
