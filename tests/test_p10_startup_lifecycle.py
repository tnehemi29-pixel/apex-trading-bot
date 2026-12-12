"""Startup safety gate, official entry point and full session lifecycle (Phase 10 sections 2-4)."""

import json

import pandas as pd
import pytest

from apex.ops import cli
from apex.ops.audit import AuditEventType as A
from apex.ops.feed import ValidatedFeed
from apex.ops.harness import make_system
from apex.ops.session import S, SessionStore, is_valid_transition
from apex.ops.simulation import SimulatedSource
from apex.ops.startup import CHECK_NAMES, StartupBlocked, enforce_startup_gate
from tests.ops_fixtures import make_ops, register_baseline
from tests.p10_fixtures import cycle_time, make_env, new_system, plan, run_sessions


def _gate(system, market):
    rep, _ = system.startup_check(cycle_time(market))
    return rep


# ================================================================== the twelve checks
def test_a_healthy_system_passes_all_twelve_checks(tmp_path):
    ops, market = make_env(tmp_path, 2)
    rep = _gate(new_system(ops, market), market)
    assert rep.status == "READY" and [c.name for c in rep.checks] == list(CHECK_NAMES) and len(CHECK_NAMES) == 12 and rep.reason_codes == []
    assert all(c.code == "OK" for c in rep.checks) and rep.recovery_required is False


def test_no_manifest_blocks_every_dependent_check_instead_of_passing_vacuously(tmp_path):
    ops, market = make_env(tmp_path, 2, baseline=False)
    rep = _gate(new_system(ops, market), market)
    codes = {c.name: c.code for c in rep.checks}
    assert rep.status == "STARTUP_BLOCKED"
    assert codes["Active Manifest"] == "ACTIVE_MANIFEST_MISSING" and codes["Configuration"] == "CONFIGURATION_INCONSISTENT"
    assert codes["Strategy / Model Compatibility"] == "STRATEGY_MODEL_INCOMPATIBLE" and codes["Feature Compatibility"] == "FEATURE_INCOMPATIBLE"
    assert all("not evaluated" in c.detail or c.name in ("Active Manifest", "Market Data") for c in rep.checks if not c.ok)


def test_blocked_startup_creates_no_session_and_is_audited_with_reason_codes(tmp_path):
    ops, market = make_env(tmp_path, 2, baseline=False)
    r = new_system(ops, market).run_session(plan(market))
    assert r.status == "STARTUP_BLOCKED" and "ACTIVE_MANIFEST_MISSING" in r.detail and r.session_id is None
    assert not (ops.paper_dir / "sessions").exists() and not (ops.paper_dir / "stores").exists()
    ev = ops.audit.read(A.STARTUP_BLOCKED)
    assert ev and "ACTIVE_MANIFEST_MISSING" in ev[0]["ids"]["reason_codes"] and ev[0]["severity"] == "ERROR"
    with pytest.raises(StartupBlocked, match="ACTIVE_MANIFEST_MISSING"):
        enforce_startup_gate(ops, r.startup)


def _damage_artifact(ops, market):
    h = ops.gov.manifests.load_active("APEX-V1").artifact_hash
    p = ops.gov.artifacts.path_for(h)
    p.write_text(p.read_text() + " ")


def test_a_damaged_artifact_blocks_startup_and_no_other_model_is_used(tmp_path):
    ops, market = make_env(tmp_path, 2)
    _damage_artifact(ops, market)
    system = new_system(ops, market)
    r = system.run_session(plan(market))
    assert r.status == "STARTUP_BLOCKED" and "ACTIVE_MANIFEST_INVALID" in r.detail
    assert {c.name: c.code for c in r.startup.checks}["Active Manifest"] == "ACTIVE_MANIFEST_INVALID"  # reported once, at its source (artifact_hash)
    assert system.rt is None and system.source is None  # no signal source was built, from this or any other artifact and not (ops.paper_dir / "sessions").exists()


def test_risky_configuration_is_blocked(tmp_path):
    from apex.intraday.risk_engine import RiskLimits
    from apex.ops.runtime import RuntimeConfig
    ops, market = make_env(tmp_path, 2)
    loose = RuntimeConfig(risk_limits=RiskLimits(max_position_weight_pct=0.9), snapshot_every_n_cycles=4)
    system = new_system(ops, market, runtime=loose)
    rep = _gate(system, market)
    assert {c.name: c.code for c in rep.checks}["Configuration"] == "CONFIGURATION_INCONSISTENT"
    assert "risk limits differ" in [c for c in rep.checks if c.name == "Configuration"][0].detail


def test_tickers_outside_the_frozen_universe_are_blocked(tmp_path):
    ops, market = make_env(tmp_path, 2)
    system = new_system(ops, market, config_overrides={"tickers": ("SPY", "GME")})
    cfg = [c for c in _gate(system, market).checks if c.name == "Configuration"][0]
    assert not cfg.ok and "GME" in cfg.detail


def test_universe_is_configuration_driven_not_hard_coded(tmp_path):
    ops, market = make_env(tmp_path, 2)
    system = new_system(ops, market, config_overrides={"tickers": ("SPY", "TLT")})
    _, source = system.startup_check(cycle_time(market))
    assert source is not None and set(source.universe) == set(ops.configs.get("CFG-V1-BASELINE").sections["strategy"]["universe"])  # the strategy's own universe...
    assert system._tickers(source) == ["SPY", "TLT"]  # ...narrowed by explicit configuration only


def test_storage_failure_blocks_startup(tmp_path, monkeypatch):
    ops, market = make_env(tmp_path, 2)
    system = new_system(ops, market)
    monkeypatch.setattr("apex.ops.startup.shutil.disk_usage", lambda p: type("U", (), {"free": 1024})())
    st = {c.name: c for c in _gate(system, market).checks}["Storage"]
    assert not st.ok and st.code == "STORAGE_UNAVAILABLE_OR_CORRUPT" and "50 MB" in st.detail
    monkeypatch.undo()
    p = ops.ops_dir / "audit.jsonl"
    ops.audit.record(A.SESSION_START, "s", "v", {"a": 1}, {})
    ops.audit.record(A.SESSION_START, "s", "v", {"a": 2}, {})
    p.write_text(p.read_text().replace('"a":1', '"a":9', 1))
    assert not {c.name: c for c in _gate(new_system(ops, market), market).checks}["Storage"].ok  # a tampered audit log is a storage integrity failure


def test_clock_and_timezone_failures_block(tmp_path):
    ops, market = make_env(tmp_path, 2)
    naive = lambda: pd.Timestamp("2024-06-10 12:00:00")  # noqa: E731
    ops.clock = naive
    ck = {c.name: c for c in _gate(new_system(ops, market), market).checks}["Clock / Timezone"]
    assert not ck.ok and ck.code == "CLOCK_OR_TIMEZONE_INVALID" and "naive" in ck.detail
    ticks = iter(range(100, 0, -1))
    ops.clock = lambda: pd.Timestamp("2024-06-10 12:00:00", tz="UTC") + pd.Timedelta(seconds=next(ticks))
    assert "backwards" in {c.name: c for c in _gate(new_system(ops, market), market).checks}["Clock / Timezone"].detail


def test_market_data_check_needs_at_least_one_usable_asset_and_reports_partial_loss(tmp_path):
    ops, market = make_env(tmp_path, 2)
    t = cycle_time(market)
    down = SimulatedSource(market, faults={(tk, t): "CONNECTION" for tk in market.tickers})
    md = {c.name: c for c in _gate(new_system(ops, market, down), market).checks}["Market Data"]
    assert not md.ok and md.code == "MARKET_DATA_UNAVAILABLE"
    partial = SimulatedSource(market, faults={("SPY", t): "TIMEOUT"})
    rep = _gate(new_system(ops, market, partial), market)
    assert rep.status == "READY" and any("SPY" in w for w in rep.warnings)  # one failed asset is not a block
    assert _gate(new_system(ops, market, None), market).status == "READY"


def test_probing_market_data_does_not_consume_the_first_real_bar(tmp_path):
    ops, market = make_env(tmp_path, 2)
    system = new_system(ops, market)
    system.startup_check(cycle_time(market, 0, 0))
    assert system.feed.last_accepted == {}  # the probe left no state behind
    r = system.run_session(plan(market))
    assert r.ok and r.cycles_run == len(plan(market).cycle_times) and not ops.audit.read(A.MARKET_DATA_OUTAGE)


def test_a_corrupt_prior_session_blocks_startup(tmp_path):
    ops, market = make_env(tmp_path, 3)
    system = new_system(ops, market)
    system.run_session(plan(market, 0))
    sid = system.rt.session.session_id
    (ops.paper_dir / "sessions" / sid / "state.json").write_text("{corrupt")
    rep = _gate(new_system(ops, market), market)
    codes = {c.name: c.code for c in rep.checks}
    assert codes["Portfolio State"] == "PORTFOLIO_STATE_UNREADABLE" and codes["Position State"] == "POSITION_STATE_UNVERIFIED" and codes["Order State"] == "ORDER_STATE_UNVERIFIED"
    assert new_system(ops, market).run_session(plan(market, 1)).status == "STARTUP_BLOCKED"


def test_inconsistent_persisted_stores_are_caught_by_the_state_checks(tmp_path):
    ops, market = make_env(tmp_path, 3)
    run_sessions(new_system(ops, market), market, 1)
    p = ops.paper_dir / "stores" / "paper_fills.csv"
    p.write_text(p.read_text() + p.read_text().splitlines()[1] + "\n")  # a duplicated fill row
    rep = _gate(new_system(ops, market), market)
    assert {c.name: c.code for c in rep.checks}["Portfolio State"] == "PORTFOLIO_STATE_INCONSISTENT"


def test_a_risk_engine_that_cannot_answer_blocks_startup(tmp_path, monkeypatch):
    from apex.intraday.risk_engine import RiskEngine
    ops, market = make_env(tmp_path, 2)
    monkeypatch.setattr(RiskEngine, "evaluate_exit", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("boom")))
    rk = {c.name: c for c in _gate(new_system(ops, market), market).checks}["Risk Engine"]
    assert not rk.ok and rk.code == "RISK_ENGINE_FAILED"


def test_a_broken_execution_simulator_blocks_startup(tmp_path, monkeypatch):
    ops, market = make_env(tmp_path, 2)
    monkeypatch.setattr("apex.ops.startup.simulate_fill", lambda *a, **k: (_ for _ in ()).throw(ValueError("bad")))
    ex = {c.name: c for c in _gate(new_system(ops, market), market).checks}["Execution Simulator"]
    assert not ex.ok and ex.code == "EXECUTION_SIMULATOR_FAILED"


# ================================================================== lifecycle
def test_transitions_cover_the_documented_lifecycle():
    path = [S.INITIALIZING, S.VALIDATING, S.READY, S.PRE_MARKET, S.RUNNING, S.CLOSING, S.CLOSED]
    assert all(is_valid_transition(a, b) for a, b in zip(path, path[1:]))
    assert is_valid_transition(S.RUNNING, S.DEGRADED) and is_valid_transition(S.RUNNING, S.PAUSED)
    for a, b in ((S.INITIALIZING, S.RUNNING), (S.PRE_MARKET, S.CLOSED), (S.CLOSED, S.RUNNING), (S.VALIDATING, S.RUNNING), (S.HALTED, S.RUNNING)):
        assert not is_valid_transition(a, b), (a, b)
    assert is_valid_transition(S.RUNNING, S.RECOVERING) and is_valid_transition(S.RECOVERING, S.VALIDATING) and is_valid_transition(S.VALIDATING, S.READY)


def test_a_full_session_persists_every_state_transition_in_order(tmp_path):
    ops, market = make_env(tmp_path, 2)
    system = new_system(ops, market)
    r = system.run_session(plan(market))
    assert r.status == "CLOSED" and system.rt.state == S.CLOSED
    ev = SessionStore(ops.paper_dir, r.session_id).events.read_all()
    assert [e["to"] for e in ev] == ["VALIDATING", "READY", "PRE_MARKET", "RUNNING", "CLOSING", "CLOSED"]
    assert all(e["at"] and e["reason"] for e in ev)
    audit = [(x["ids"]["from"], x["ids"]["to"]) for x in ops.audit.read(A.SESSION_STATE_CHANGE)]
    assert audit == [("INITIALIZING", "VALIDATING"), ("VALIDATING", "READY"), ("READY", "PRE_MARKET"), ("PRE_MARKET", "RUNNING"), ("RUNNING", "CLOSING"), ("CLOSING", "CLOSED")]


def test_no_trading_happens_in_pre_market(tmp_path):
    from apex.ops.runtime import PaperRuntime, RuntimeConfig
    from apex.ops.session import SessionError
    ops, market = make_env(tmp_path, 2)
    rt = PaperRuntime(ops, RuntimeConfig())
    rt.start("SES-PRE", pre_market=True)
    assert rt.state == S.PRE_MARKET
    with pytest.raises(SessionError, match="PRE_MARKET"):
        rt.run_cycle([], {}, cycle_time(market))
    rt.begin_market()
    assert rt.state == S.RUNNING
    with pytest.raises(SessionError):
        rt.begin_market()


def test_degradation_pauses_and_recovery_are_persisted_states(tmp_path):
    ops, market = make_env(tmp_path, 2)
    system = new_system(ops, market)
    t = cycle_time(market, 0, 4)
    system.feed.source = SimulatedSource(market, faults={(tk, t): "CONNECTION" for tk in market.tickers})
    r = system.run_session(plan(market))
    to = [e["to"] for e in SessionStore(ops.paper_dir, r.session_id).events.read_all()]
    assert "DEGRADED" in to and to.index("DEGRADED") < to.index("CLOSING") and to.count("RUNNING") >= 2  # RUNNING -> DEGRADED -> RUNNING (data returned)


def test_a_recovered_session_goes_through_recovering_validating_ready_running(tmp_path):
    from apex.ops.faults import FaultInjector
    from apex.ops.runtime import SimulatedCrash
    ops, market = make_env(tmp_path, 2)
    with pytest.raises(SimulatedCrash):
        new_system(ops, market, fault_hook=FaultInjector("after_fill", 1)).run_session(plan(market))
    r = new_system(ops, market).run_session(plan(market))
    assert r.status == "CLOSED" and r.recovered
    to = [e["to"] for e in SessionStore(ops.paper_dir, r.session_id).events.read_all()]
    i = to.index("RECOVERING")
    assert to[i:i + 4] == ["RECOVERING", "VALIDATING", "READY", "RUNNING"]


def test_an_unfinished_session_from_another_date_is_refused_not_silently_replaced(tmp_path):
    from apex.ops.faults import FaultInjector
    from apex.ops.runtime import SimulatedCrash
    ops, market = make_env(tmp_path, 3)
    with pytest.raises(SimulatedCrash):
        new_system(ops, market, fault_hook=FaultInjector("after_fill", 1)).run_session(plan(market, 0))
    r = new_system(ops, market).run_session(plan(market, 1))
    assert r.status == "RECOVERY_REFUSED" and "another date" in r.detail


def test_a_closed_trading_date_is_not_run_twice(tmp_path):
    ops, market = make_env(tmp_path, 2)
    system = new_system(ops, market)
    assert system.run_session(plan(market)).status == "CLOSED"
    rows = len(stores(ops, "portfolio_states.csv"))
    again = new_system(ops, market).run_session(plan(market))
    assert again.status == "ALREADY_CLOSED" and again.ok and len(stores(ops, "portfolio_states.csv")) == rows


def stores(ops, name):
    from tests.p10_fixtures import stores as s
    return s(ops, name)


# ================================================================== official entry point
def test_official_entry_point_run_command(tmp_path):
    ops = make_ops(tmp_path)
    lines: list[str] = []
    run = lambda *a: cli.main(list(a), ops=ops, out=lines.append)  # noqa: E731
    assert run("paper", "run", "--simulated", "--sessions", "1") == cli.EXIT_FAIL and any("STARTUP_BLOCKED" in l and "ACTIVE_MANIFEST_MISSING" in l for l in lines)
    register_baseline(ops)
    lines.clear()
    assert run("paper", "startup-check", "--simulated") == cli.EXIT_OK and lines[0] == "STARTUP READY" and len([l for l in lines if "[PASS]" in l]) == 12
    lines.clear()
    assert run("paper", "run", "--simulated", "--sessions", "2", "--dry-run") == cli.EXIT_OK
    lines.clear()
    assert run("paper", "run", "--simulated", "--sessions", "2") == cli.EXIT_OK and sum("CLOSED" in l for l in lines) == 2
    lines.clear()
    assert run("paper", "evidence", "SES-20240301") == cli.EXIT_OK and "EVIDENCE OK" in lines[0]
    lines.clear()
    assert run("paper", "run", "--simulated", "--sessions", "2") == cli.EXIT_OK and all("ALREADY_CLOSED" in l for l in lines)  # idempotent


def test_run_command_persists_the_session_manifest(tmp_path):
    ops = make_ops(tmp_path)
    register_baseline(ops)
    cli.main(["paper", "run", "--simulated", "--sessions", "1"], ops=ops, out=lambda s: None)
    st = SessionStore(ops.paper_dir, "SES-20240301").read_state()
    m = st["manifest"]
    assert m["strategy_version"] == "APEX-V1" and m["model_version"] == "apex-v1-ensemble" and m["data_provider"] == "simulated" and st["counters"]["session_date"] == "2024-03-01"
    assert json.dumps(st)  # persisted, plain JSON


_ = (ValidatedFeed, make_system)
