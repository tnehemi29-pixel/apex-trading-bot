"""Multi-day prospective soak (restart, crash, bounded growth) and the Phase 11 CLI (sections 30, 33, 35)."""

import pytest

from apex.ops import cli
from apex.ops import continuity as C
from apex.ops import resources as RES
from apex.ops.evidence import verify_finalized
from apex.ops.faults import FaultInjector
from apex.ops.harness import make_system
from apex.ops.runtime import RuntimeConfig, SimulatedCrash
from apex.ops.simulation import SimulatedSource
from apex.research_lab.common import JsonlStore
from tests.p11_fixtures import OK_PROBE, RELEASE, make_deploy_env, plan, prospective_system, run_days


class Sink:
    def send(self, p):
        return type("R", (), {"status": "SYNCED", "attempts": 1, "error": None})()


def _cli(ops, *argv, components=None):
    lines: list[str] = []
    code = cli.main(list(argv), ops=ops, out=lines.append, components=components)
    return code, "\n".join(lines)


# ================================================================== multi-day soak
def test_a_ten_session_prospective_soak_with_restarts_and_a_crash_stays_consistent(tmp_path):
    ops, market, dep, svc = make_deploy_env(tmp_path, 10)
    sink = Sink()
    done = []
    for i in range(10):
        armed = FaultInjector("after_fill", 1) if i == 3 else None  # a process crash in the middle of day 4
        system = prospective_system(ops, market, svc, sinks=sink, fault_hook=armed)  # every day is a NEW process: nothing in memory survives
        try:
            done.append(system.run_session(plan(market, i)))
        except SimulatedCrash:
            done.append(prospective_system(ops, market, svc, sinks=sink).run_session(plan(market, i)))
    assert [r.status for r in done] == ["CLOSED"] * 10 and done[3].recovered
    assert C.validate_continuity(ops).ok and verify_finalized(ops) == []
    assert all(C.validate_session(ops, r.session_id).ok for r in done), [C.validate_session(ops, r.session_id).failures for r in done]
    assert [a["kind"] for a in svc.alerts.all()] == ["PROCESS_FAILURE"]  # market losses raised nothing; the crash raised exactly one
    inc = svc.incidents.all()
    assert all(i.severity != "CRITICAL" for i in inc) and svc.incidents.blocking() == []
    fin = JsonlStore(ops.root / "prospective" / "finalized.jsonl").read_all()
    assert len(fin) == 10 and JsonlStore(ops.root / "prospective" / "daily_performance.jsonl").read_all().__len__() == 10
    lock = [r for r in JsonlStore(ops.gov.root / "prospective_lock.jsonl").read_all() if r.get("event") == "PROSPECTIVE_SAMPLE_LOCKED"]
    assert len(lock) == 1 and len(lock[0]["sessions"]) == 5
    assert sorted(p.name for p in (ops.root / "prospective" / "reports" / "milestones").glob("*.json")) == ["milestone_001.json", "milestone_005.json", "milestone_010.json"]


def test_the_soak_ledger_is_one_record_per_session_and_growth_is_bounded(tmp_path):
    ops, market, dep, svc = make_deploy_env(tmp_path, 10)
    system = prospective_system(ops, market, svc, sinks=Sink())
    run_days(system, market, 10)
    rows = JsonlStore(ops.root / "prospective" / "resources.jsonl").read_all()
    assert len(rows) == 10 and [r["session_id"] for r in rows] == [f"SES-{d.replace('-', '')}" for d in market.dates[:10]]
    for k in ("rss_mb", "storage_bytes", "disk_free_bytes", "audit_events", "sync_queue_records", "sync_queue_pending", "research_queue_records", "research_events", "incidents"):
        assert k in rows[0], k
    a = RES.assess(rows)
    assert a["sessions"] == 10 and set(a["series"]) == set(RES.SERIES)
    assert a["concerns"] == [] and all(v["status"] in ("OK",) for v in a["series"].values()), a["concerns"]
    # per-session growth of the append-only ledgers stays roughly constant: the second half of the run costs no more than the first, within a factor
    for k in ("audit_events", "storage_bytes"):
        v = [r[k] for r in rows]
        first, second = (v[5] - v[0]) / 5, (v[9] - v[5]) / 4
        assert second < first * 2.0, (k, first, second)
    assert rows[-1]["sync_queue_pending"] == 0  # nothing accumulates undelivered


def test_assess_flags_what_it_should_and_says_insufficient_when_it_should():
    base = {"disk_free_bytes": 10 * 10**9, "sync_queue_records": 0, "sync_queue_pending": 0, "research_queue_records": 0, "research_events": 0, "incidents": 0}
    short = [{**base, "session_id": f"S{i}", "rss_mb": 100.0, "storage_bytes": 1000 * i, "audit_events": 50 * i} for i in range(3)]
    assert all(v["status"] == "INSUFFICIENT_DATA" for v in RES.assess(short)["series"].values())
    linear = [{**base, "session_id": f"S{i}", "rss_mb": 100.0, "storage_bytes": 1000 * i, "audit_events": 50 * i} for i in range(10)]
    assert RES.assess(linear)["concerns"] == []
    accel = [{**base, "session_id": f"S{i}", "rss_mb": 100.0, "storage_bytes": 1000 * i, "audit_events": 50 * i * i} for i in range(10)]
    assert "audit_events: GROWTH_ACCELERATING" in RES.assess(accel)["concerns"]
    leak = [{**base, "session_id": f"S{i}", "rss_mb": 100.0 + 20 * i, "storage_bytes": 1000 * i, "audit_events": 50 * i} for i in range(10)]
    assert "rss_mb: MEMORY_GROWING" in RES.assess(leak)["concerns"]
    full = [{**base, "session_id": f"S{i}", "rss_mb": 100.0, "storage_bytes": 10**9 * i, "audit_events": 50 * i, "disk_free_bytes": 3 * 10**9} for i in range(10)]
    assert RES.assess(full)["disk"]["status"] == "LOW" and any(c.startswith("disk") for c in RES.assess(full)["concerns"])


def test_a_disk_that_cannot_hold_the_run_raises_storage_failure(tmp_path, monkeypatch):
    ops, market, dep, svc = make_deploy_env(tmp_path, 3)
    real = RES.snapshot
    monkeypatch.setattr(RES, "snapshot", lambda *a, **k: {**real(*a, **k), "disk_free_bytes": 10 * 1024 * 1024})  # only the monitor sees the full disk; the startup gate's own check is untouched
    run_days(prospective_system(ops, market, svc, sinks=Sink()), market, 1)
    a = [x for x in svc.alerts.all() if x["kind"] == "STORAGE_FAILURE"]
    assert len(a) == 1 and "disk headroom" in a[0]["detail"] and a[0]["incident_id"]


def test_the_monitor_failing_never_fails_the_session(tmp_path, monkeypatch):
    ops, market, dep, svc = make_deploy_env(tmp_path, 3)
    monkeypatch.setattr(RES, "snapshot", lambda *a, **k: (_ for _ in ()).throw(OSError("disk read error")))
    r = run_days(prospective_system(ops, market, svc, sinks=Sink()), market, 1)[0]
    assert r.status == "CLOSED" and any(i.component == "soak_monitor" and i.incident_class == "INFRASTRUCTURE" for i in svc.incidents.all())


# ================================================================== CLI
def _pre_components(ops, market):
    """A non-prospective system for the deployment's own startup-gate check (the deployment does not exist yet)."""
    rc = RuntimeConfig(snapshot_every_n_cycles=4, data_provider="yfinance", bar_frequency=market.interval.value, max_data_age_seconds=float(market.interval.timedelta.total_seconds()) * 1.5)
    class Answering(SimulatedSource):  # the real provider adapter answers a connectivity probe when the market is closed; the plain test double has no such method
        def connectivity(self):
            return True, "test provider answers"
    return {"system": make_system(ops, market, Answering(market), sinks=Sink(), runtime=rc), "data_probe": OK_PROBE}


def test_the_cli_deploys_reports_status_and_refuses_a_second_release(tmp_path):
    ops, market, _dep, _svc = make_deploy_env(tmp_path, 4, deploy=False)
    code, out = _cli(ops, "paper", "prospective-status")
    assert code != 0 and "NOT A PROSPECTIVE DEPLOYMENT HOME" in out
    code, out = _cli(ops, "paper", "preflight", "--release", RELEASE, "--phase", "pre", components={"data_probe": OK_PROBE})
    assert "PREFLIGHT PRE: READY" in out and code == 0 and "no_live_brokerage_path" in out
    code, out = _cli(ops, "paper", "deploy", "--approver", "nehemiah", "--reason", "Phase 11 test", "--release", RELEASE, components=_pre_components(ops, market))
    assert code == 0 and "DEPLOYED DEP-" in out and "FROZEN_ACTIVE" in out and "period_type PROSPECTIVE_PAPER" in out, out
    code, out = _cli(ops, "paper", "prospective-status")
    assert code == 0 and "finalized_sessions" in out and "prospective_locked" in out and "True" in out
    code, out = _cli(ops, "paper", "deploy", "--approver", "nehemiah", "--reason", "again", "--release", RELEASE, components=_pre_components(ops, market))
    assert code == 0 and "DEPLOYED" in out  # idempotent for the same release
    with pytest.raises(Exception, match="different release|already deployed"):
        _cli(ops, "paper", "deploy", "--approver", "nehemiah", "--reason", "other", "--release", "apex-rc-other", components=_pre_components(ops, market))
    with pytest.raises(SystemExit):
        _cli(ops, "paper", "deploy", "--release", RELEASE)  # the approval metadata is mandatory


def test_a_blocked_preflight_blocks_the_deployment_and_records_why(tmp_path):
    ops, market, _dep, _svc = make_deploy_env(tmp_path, 3, deploy=False, clean=False)
    code, out = _cli(ops, "paper", "deploy", "--approver", "nehemiah", "--reason", "x", "--release", RELEASE, components=_pre_components(ops, market))
    assert code != 0 and "DEPLOYMENT BLOCKED" in out and "[FAIL]" in out
    assert not (ops.root / "prospective" / "deployment.json").exists() and not ops.gov.manifests.history("APEX-V1")  # nothing was registered
    code, out = _cli(ops, "paper", "preflight", "--release", RELEASE, "--phase", "pre", components={"data_probe": OK_PROBE})
    assert code != 0 and "FAIL" in out


def test_a_provider_that_cannot_be_reached_blocks_the_deployment(tmp_path):
    ops, market, _dep, _svc = make_deploy_env(tmp_path, 3, deploy=False)
    comp = _pre_components(ops, market)
    comp["data_probe"] = lambda: (False, "provider did not answer")
    code, out = _cli(ops, "paper", "deploy", "--approver", "nehemiah", "--reason", "x", "--release", RELEASE, components=comp)
    assert code != 0 and "DATA_PROVIDER_UNAVAILABLE" in out and not (ops.root / "prospective" / "deployment.json").exists()


def test_a_simulated_run_is_refused_in_a_deployed_home_and_writes_nothing(tmp_path):
    ops, market, dep, svc = make_deploy_env(tmp_path, 3)
    code, out = _cli(ops, "paper", "run", "--simulated", "--sessions", "1")
    assert code != 0 and "REFUSED" in out and "PROSPECTIVE" in out
    assert not (ops.paper_dir / "sessions").exists() or not any((ops.paper_dir / "sessions").iterdir())
    code, out = _cli(ops, "paper", "run", "--sessions", "1", components={"market": market})
    assert code != 0 and "REFUSED" in out  # nor can a test market be smuggled in through the component seam


def test_the_cli_run_reports_the_official_gate_outcome_when_there_is_nothing_to_run(tmp_path):
    ops, market, dep, svc = make_deploy_env(tmp_path, 3)
    system = prospective_system(ops, market, svc, sinks=Sink())
    code, out = _cli(ops, "paper", "run", components={"system": system})
    assert code == 0 and ("nothing to run" in out) and not (ops.paper_dir / "sessions").exists()  # 2024-02-29 22:00 UTC: after the close, no session is invented


def test_the_cli_reports_validates_and_records_incidents_and_corrections(tmp_path):
    ops, market, dep, svc = make_deploy_env(tmp_path, 6)
    reps = run_days(prospective_system(ops, market, svc, sinks=Sink()), market, 5)
    code, out = _cli(ops, "paper", "validate", reps[0].session_id)
    assert code == 0 and "SESSION SES-20240301 VALID" in out and "[PASS] evidence_finalized" in out
    code, out = _cli(ops, "paper", "validate", "--continuity")
    assert code == 0 and "CONTINUITY OK: 5 prospective session(s)" in out
    code, out = _cli(ops, "paper", "report", "milestone", "5")
    assert code == 0 and "already existed; immutable" in out  # produced automatically when the fifth session closed
    code, out = _cli(ops, "paper", "report", "monthly", "2024-03")
    assert code == 0 and "created" in out
    code, out = _cli(ops, "paper", "report", "weekly", "2024-W10")
    assert code == 0 and "weekly report 2024-W10" in out
    code, out = _cli(ops, "paper", "incident", "add", "--component", "operator", "--class", "DATA", "--type", "DATA_ISSUE", "--severity", "WARNING", "--description", "vendor notice: SPY bar revised",
                     "--session", reps[1].session_id)
    iid = out.split()[-1]
    assert code == 0 and iid.startswith("INC-")
    code, out = _cli(ops, "paper", "incident", "list")
    assert iid in out and "[OPEN]" in out
    code, out = _cli(ops, "paper", "incident", "resolve", iid, "--by", "nehemiah", "--resolution", "revision applied by the vendor; no APEX record affected")
    assert code == 0 and "resolved by nehemiah" in out
    code, out = _cli(ops, "paper", "correct", reps[1].session_id, "--description", "attribution regrouped", "--by", "nehemiah")
    assert code == 0 and "COR-0001" in out and "original evidence is untouched" in out
    code, out = _cli(ops, "paper", "evidence", reps[0].session_id)
    assert code == 0 and "EVIDENCE OK" in out
    code, out = _cli(ops, "paper", "prospective-status")
    assert "finalized_sessions" in out and "5" in out and "soak_concerns" in out


# ================================================================== documentation
def test_the_operator_documents_cover_the_prospective_deployment():
    from pathlib import Path
    root = Path(__file__).resolve().parents[1]
    ops_doc = (root / "research/apex_operations.md").read_text()
    rb = (root / "research/apex_runbook.md").read_text()
    for topic in ("Prospective paper deployment", "period_type = PROSPECTIVE_PAPER", "PROSPECTIVE_SAMPLE_LOCKED", "alerts_config.json", "INSUFFICIENT_DATA", "Changing the strategy"):
        assert topic in ops_doc, topic
    for h in ("## Prospective deployment (first time only)", "## Daily prospective operation", "## Startup blocked in a prospective home", "## Critical incident / halted session", "## Alerts"):
        assert h in rb, h
    from apex.ops.cli import build_parser
    p = build_parser()
    for argv in (["paper", "preflight", "--release", "r"], ["paper", "deploy", "--approver", "a", "--reason", "r", "--release", "r"], ["paper", "prospective-status"], ["paper", "report", "weekly", "2026-W39"],
                 ["paper", "validate", "--continuity"], ["paper", "incident", "list"], ["paper", "correct", "S", "--description", "d", "--by", "b"]):
        assert p.parse_args(argv)
