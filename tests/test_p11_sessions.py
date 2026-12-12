"""Prospective sessions: guards, provenance, PROSPECTIVE_PAPER labeling, the daily close and immutable evidence (Phase 11 sections 3-4, 6, 9-10, 17-18, 23, 29, 33)."""

import json
import os
import stat

import pandas as pd
import pytest

from apex.ops import prospective as P
from apex.ops import reporting_ops as R
from apex.ops.audit import AuditEventType as A
from apex.ops.evidence import FILES, evidence_dir, finalize_package, verify_finalized, verify_package
from apex.ops.incidents import IncidentClass, IssueType, Severity
from apex.ops.repo_state import RepoState
from apex.ops.session import SessionStore
from apex.ops.simulation import SimulatedSource
from apex.research_lab.common import IntegrityError
from tests.ops_fixtures import COMMIT, clean_state
from tests.p10_fixtures import stores
from tests.p11_fixtures import RELEASE, make_deploy_env, plan, prospective_system, run_days


class Rec:
    def __init__(self, fail=False):
        self.payloads, self.fail = [], fail

    def send(self, p):
        self.payloads.append(p)
        if self.fail:
            raise ConnectionError("base44 down")
        return type("R", (), {"status": "SYNCED", "attempts": 1, "error": None})()


def _sessions(tmp_path, n=3, **kw):
    ops, market, dep, svc = make_deploy_env(tmp_path, max(n, 3), **kw)
    sink = Rec()
    system = prospective_system(ops, market, svc, sinks=sink)
    return ops, market, dep, svc, system, sink, run_days(system, market, n)


# ================================================================== the session manifest is the provenance root
def test_the_first_prospective_session_persists_a_full_manifest(tmp_path):
    ops, market, dep, svc, system, sink, reps = _sessions(tmp_path, 1)
    assert reps[0].status == "CLOSED" and reps[0].session_id == "SES-20240301"
    m = SessionStore(ops.paper_dir, reps[0].session_id).read_state()["manifest"]
    for f in ("session_id", "release_version", "strategy_version", "model_version", "feature_set_version", "config_version", "code_version", "active_manifest_hash", "data_provider",
              "bar_frequency", "started_at", "config_hash", "deployment_id"):
        assert m[f], f
    assert (m["release_version"], m["period_type"], m["data_provider"], m["deployment_id"]) == (RELEASE, "PROSPECTIVE_PAPER", "yfinance", dep.deployment_id)
    assert m["active_manifest_hash"] == dep.active_manifest_hash and m["config_hash"] == dep.config_hash and m["code_version"] == COMMIT == dep.git_commit  # exactly what code was running


def test_every_observation_row_is_stamped_prospective_paper_at_creation(tmp_path):
    ops, market, dep, svc, system, sink, reps = _sessions(tmp_path, 2)
    for name in ("paper_orders.csv", "paper_fills.csv", "trade_ledger.csv", "closed_trades.csv", "portfolio_states.csv", "position_snapshots.csv", "portfolio_events.csv"):
        df = stores(ops, name)
        if len(df):
            assert set(df["prov_period_type"]) == {"PROSPECTIVE_PAPER"}, name
    assert set(stores(ops, "trade_ledger.csv")["prov_session_id"]) <= {r.session_id for r in reps}


def test_a_non_deployed_home_never_produces_prospective_labels(tmp_path):
    from tests.p10_fixtures import make_env, new_system, plan as plan10, run_sessions
    ops, market = make_env(tmp_path, 2)
    run_sessions(new_system(ops, market), market, 2)
    assert set(stores(ops, "portfolio_states.csv")["prov_period_type"]) == {"ACTIVE_PAPER"}
    assert SessionStore(ops.paper_dir, "SES-20240301").read_state()["manifest"]["period_type"] == "ACTIVE_PAPER"
    _ = plan10


# ================================================================== what may NOT be prospective
def _blocked(system, market, i=0):
    r = system.run_session(plan(market, i))
    assert r.status == "STARTUP_BLOCKED" and system.rt is None
    return r, {c.name: c for c in r.startup.checks if not c.ok}


def test_a_simulated_or_replayed_feed_can_never_be_prospective(tmp_path):
    ops, market, dep, svc = make_deploy_env(tmp_path, 3)
    system = prospective_system(ops, market, svc)
    system.config.runtime.data_provider = "simulated"
    r, bad = _blocked(system, market)
    assert bad["Prospective Guard"].code == "PROSPECTIVE_GUARD" and "can never be prospective" in bad["Prospective Guard"].detail
    system.config.runtime.data_provider = "replay"
    assert "Prospective Guard" in _blocked(system, market)[1]
    assert not (ops.paper_dir / "sessions").exists()


def test_a_session_before_the_first_eligible_date_is_refused(tmp_path):
    ops, market, dep, svc = make_deploy_env(tmp_path, 3)
    ops2, _, dep2, svc2 = make_deploy_env(tmp_path / "later", 3)
    svc2.deployment = P.ProspectiveDeployment(**{**dep2.__dict__, "first_eligible_session_date": market.dates[2]})
    r, bad = _blocked(prospective_system(ops2, market, svc2), market, 0)
    assert "before the first eligible prospective session" in bad["Prospective Guard"].detail


def test_the_wall_clock_guard_refuses_a_back_dated_session(tmp_path):
    ops, market, dep, svc = make_deploy_env(tmp_path, 3, realtime=True)  # the production setting
    r, bad = _blocked(prospective_system(ops, market, svc), market)
    assert "not today" in bad["Prospective Guard"].detail and "never back-dated or replayed" in bad["Prospective Guard"].detail


def test_a_second_concurrent_process_is_refused_not_raced(tmp_path):
    """Found in production: a manually-started run and an independently-scheduled run of the SAME session both
    proceeded, each fetching its own market data and each committing its own version of the same cycle number --
    silently double-recording any state-changing event whose downstream dedup key isn't robust to it (a position
    recorded as closed twice). `run_session` now holds an exclusive OS-level lock for its session's entire
    duration; a second process attempting the identical session while the first is still inside it is refused
    outright, never allowed to race it."""
    import fcntl
    ops, market, dep, svc = make_deploy_env(tmp_path, 1)
    sid = "SES-20240301"
    lock_dir = ops.paper_dir / "locks"
    lock_dir.mkdir(parents=True, exist_ok=True)
    held = open(lock_dir / f"{sid}.lock", "w")
    fcntl.flock(held, fcntl.LOCK_EX | fcntl.LOCK_NB)  # simulates another process already running this exact session
    try:
        system = prospective_system(ops, market, svc, sinks=Rec())
        r = system.run_session(plan(market, 0))
        assert r.status == "STARTUP_BLOCKED" and "already being processed by another process" in r.detail
    finally:
        fcntl.flock(held, fcntl.LOCK_UN)
        held.close()
    # released: a real (non-concurrent) run of the same session now proceeds normally
    system2 = prospective_system(ops, market, svc, sinks=Rec())
    assert system2.run_session(plan(market, 0)).status == "CLOSED"


def test_running_code_must_be_the_deployed_release(tmp_path):
    ops, market, dep, svc = make_deploy_env(tmp_path, 3)
    ops.repo_state_provider = lambda: clean_state("e" * 40)
    r, bad = _blocked(prospective_system(ops, market, svc), market)
    assert bad["Release Integrity"].code == "RELEASE_INTEGRITY"
    ops.repo_state_provider = lambda: RepoState(COMMIT, False, "d" * 64, 2)  # right commit, dirty tree: unidentifiable code
    assert "Release Integrity" in _blocked(prospective_system(ops, market, svc), market)[1]


def test_paper_only_safety_is_part_of_the_gate(tmp_path, monkeypatch):
    ops, market, dep, svc = make_deploy_env(tmp_path, 3)
    monkeypatch.setattr(P.SA, "live_order_paths", lambda root=P.ROOT: ["apex/x.py: references the LIVE Alpaca trading host"])
    r, bad = _blocked(prospective_system(ops, market, svc), market)
    assert bad["Paper-Only Safety"].code == "PAPER_ONLY_SAFETY_FAILURE"
    assert any(a["kind"] == "PAPER_ONLY_SAFETY_FAILURE" for a in svc.alerts.all())


def test_an_unresolved_critical_incident_blocks_the_next_session_until_a_human_resolves_it(tmp_path):
    ops, market, dep, svc, system, sink, reps = _sessions(tmp_path, 1)
    inc = svc.incidents.open("test", IncidentClass.ACCOUNTING, IssueType.IMPLEMENTATION_BUG, Severity.CRITICAL, "something needs a human", session_id=reps[0].session_id)
    system2 = prospective_system(ops, market, svc, sinks=sink)
    r, bad = _blocked(system2, market, 1)
    assert bad["Incident Gate"].code == "OPEN_CRITICAL_INCIDENT" and inc.incident_id in bad["Incident Gate"].detail
    svc.incidents.resolve(inc.incident_id, "nehemiah", "reviewed; no action needed")
    assert prospective_system(ops, market, svc, sinks=sink).run_session(plan(market, 1)).status == "CLOSED"


def test_a_blocked_startup_is_recorded_as_session_not_started_with_an_incident(tmp_path):
    ops, market, dep, svc = make_deploy_env(tmp_path, 3)
    ops.repo_state_provider = lambda: clean_state("e" * 40)
    _blocked(prospective_system(ops, market, svc), market)
    inc = [i for i in svc.incidents.all() if i.component == "startup_gate"]
    assert inc and "SESSION = NOT_STARTED" in inc[0].impact and "RELEASE_INTEGRITY" in inc[0].description
    assert not (ops.paper_dir / "sessions").exists()  # nothing traded, no state created


# ================================================================== the daily close and evidence
def test_the_daily_close_runs_every_step_and_finalizes(tmp_path):
    ops, market, dep, svc, system, sink, reps = _sessions(tmp_path, 1)
    steps = [n for n, st, _ in reps[0].close.steps]
    assert steps == ["stop_new_entries", "process_supported_exits", "final_mark_to_market", "reconcile_orders_fills_positions", "performance_and_attribution", "reconcile_cash_and_equity",
                     "daily_report", "research_integrity", "evidence_package", "sync_reporting", "close_session", "finalize_evidence"]
    assert all(st == "OK" for _, st, _ in reps[0].close.steps)


def test_evidence_lives_in_the_permanent_chronological_layout(tmp_path):
    ops, market, dep, svc, system, sink, reps = _sessions(tmp_path, 3)
    for r in reps:
        y, mo, d = r.date.split("-")
        p = evidence_dir(ops, r.session_id)
        assert p == ops.root / "evidence" / y / mo / f"{r.date}-{r.session_id}" and p.exists()
    assert sorted(p.name for p in (ops.root / "evidence" / "2024" / "03").iterdir()) == ["2024-03-01-SES-20240301", "2024-03-04-SES-20240304", "2024-03-05-SES-20240305"]


def test_every_required_evidence_component_is_present_and_hashed(tmp_path):
    ops, market, dep, svc, system, sink, reps = _sessions(tmp_path, 2)
    d = evidence_dir(ops, reps[1].session_id)
    m = verify_package(d)
    required = {"session_manifest.json", "market_data_metadata.json", "signals.jsonl", "orders.csv", "fills.csv", "positions.csv", "portfolio_snapshot.json", "risk_events.json", "performance_metrics.json",
                "attribution.json", "system_health.json", "configuration.json", "model_metadata.json", "research_events.json", "daily_report.json", "release_metadata.json", "reconciliation.json",
                "prospective_trades.csv", "data_quality.json", "benchmark.json", "prospective_daily.json", "incidents.json", "drift.json"}
    assert required <= set(m["files"]) and set(FILES) <= set(m["files"]) and len(m["package_hash"]) == 64
    rel = json.loads((d / "release_metadata.json").read_text())
    assert rel["release_version"] == RELEASE and rel["git_commit"] == COMMIT and rel["active_manifest_hash"] == dep.active_manifest_hash and rel["config_hash"] == dep.config_hash
    assert json.loads((d / "reconciliation.json").read_text())["accounting"]["checks"]


def test_a_finalized_session_is_immutable(tmp_path):
    ops, market, dep, svc, system, sink, reps = _sessions(tmp_path, 2)
    d = evidence_dir(ops, reps[0].session_id)
    assert not os.access(d / "trades.csv", os.W_OK) and not (d.stat().st_mode & stat.S_IWUSR)  # read-only files, read-only directory
    with pytest.raises(PermissionError):
        (d / "trades.csv").write_text("tampered")
    with pytest.raises(PermissionError):
        (d / "new.txt").write_text("x")
    assert verify_finalized(ops) == []
    os.chmod(d, 0o755)
    os.chmod(d / "trades.csv", 0o644)
    (d / "trades.csv").write_text("tampered")  # an attacker with file access can still change bytes...
    problems = verify_finalized(ops)
    assert problems and "modified" in problems[0]  # ...but it is DETECTED, against the recorded hash
    with pytest.raises(IntegrityError):
        verify_package(d)


def test_the_finalization_chain_detects_edits(tmp_path):
    ops, market, dep, svc, system, sink, reps = _sessions(tmp_path, 2)
    p = ops.root / "prospective" / "finalized.jsonl"
    lines = p.read_text().splitlines()
    rec = json.loads(lines[0])
    rec["package_hash"] = "0" * 64
    p.write_text("\n".join([json.dumps(rec)] + lines[1:]) + "\n")
    assert any("chain broken" in x or "differs" in x for x in verify_finalized(ops))


def test_finalization_is_idempotent_and_a_rerun_of_a_closed_date_finalizes_if_needed(tmp_path):
    ops, market, dep, svc, system, sink, reps = _sessions(tmp_path, 1)
    d = evidence_dir(ops, reps[0].session_id)
    h = finalize_package(ops, d)
    assert finalize_package(ops, d) == h and len((ops.root / "prospective" / "finalized.jsonl").read_text().splitlines()) == 1
    (ops.root / "prospective" / "finalized.jsonl").write_text("")  # a crash between CLOSED and the finalization record
    again = prospective_system(ops, market, svc, sinks=Rec()).run_session(plan(market, 0))
    assert again.status == "ALREADY_CLOSED" and len((ops.root / "prospective" / "finalized.jsonl").read_text().splitlines()) == 1


def test_a_closed_sessions_original_evidence_is_never_rewritten_by_a_rerun(tmp_path):
    ops, market, dep, svc, system, sink, reps = _sessions(tmp_path, 1)
    d = evidence_dir(ops, reps[0].session_id)
    before = (d / "MANIFEST.json").read_bytes()
    prospective_system(ops, market, svc, sinks=Rec()).run_session(plan(market, 0))
    assert (d / "MANIFEST.json").read_bytes() == before


# ================================================================== Base44
def test_base44_receives_prospective_data_under_its_own_category(tmp_path):
    ops, market, dep, svc, system, sink, reps = _sessions(tmp_path, 2)
    cats = {r["reporting_category"] for p in sink.payloads for r in p["records"]}
    assert "PROSPECTIVE_PAPER" in cats and "ACTIVE_PAPER" not in cats  # prospective data is never labeled ACTIVE_PAPER
    kinds = {(r["reporting_category"], r["kind"]) for p in sink.payloads for r in p["records"]}
    for k in ("portfolio", "performance", "trading_activity", "system_status", "daily_report"):
        assert ("PROSPECTIVE_PAPER", k) in kinds, k
    for p in sink.payloads:
        R.validate_payload(p)
        for r in p["records"]:
            if r["reporting_category"] == "PROSPECTIVE_PAPER":
                assert r["period_type"] == "PROSPECTIVE_PAPER" and r["evidence_class"] == "PROSPECTIVE_PAPER" and r["session"]["release_version"] == RELEASE and r["session"]["active_manifest_hash"]


def test_prospective_records_cannot_carry_another_periods_label(tmp_path):
    ops, *_ = make_deploy_env(tmp_path, 2, deploy=False)
    for bad in ("ACTIVE_PAPER", "HISTORICAL_BACKTEST", "OUT_OF_SAMPLE", "SHADOW"):
        r = R.envelope(ops, R.ReportingCategory.PROSPECTIVE_PAPER, "k", strategy_version="APEX-V1", period_type=bad)
        with pytest.raises(Exception, match="period_type"):
            R.validate_payload({"records": [r]})
    ok = R.envelope(ops, R.ReportingCategory.PROSPECTIVE_PAPER, "k", strategy_version="APEX-V1")
    assert ok["period_type"] == "PROSPECTIVE_PAPER" and ok["evidence_class"] == "PROSPECTIVE_PAPER"
    assert R.ReportingCategory.ACTIVE_PAPER.value != R.ReportingCategory.PROSPECTIVE_PAPER.value


def test_a_base44_outage_never_changes_local_prospective_state(tmp_path):
    good = _sessions(tmp_path / "a", 3)
    bad_ops, market, dep, svc = make_deploy_env(tmp_path / "b", 3)
    sink = Rec(fail=True)
    bad_sys = prospective_system(bad_ops, market, svc, sinks=sink)
    reps = run_days(bad_sys, market, 3)
    assert all(r.status == "CLOSED" for r in reps) and len(bad_sys.sync.queue.pending()) == 18  # 3 sessions x 6 jobs queued, retried, never blocking
    ref = stores(good[0], "portfolio_states.csv")[["timestamp", "equity", "cash"]]
    pd.testing.assert_frame_equal(stores(bad_ops, "portfolio_states.csv")[["timestamp", "equity", "cash"]], ref)  # identical local state with Base44 up or down
    assert verify_finalized(bad_ops) == []


def test_sync_stays_idempotent_and_non_blocking_for_prospective_sessions(tmp_path):
    ops, market, dep, svc, system, sink, reps = _sessions(tmp_path, 2)
    n = len(sink.payloads)
    system.sync.flush()
    system.sync.flush()
    assert n == 12 and len(sink.payloads) == n


_ = (A, pd, SimulatedSource)
