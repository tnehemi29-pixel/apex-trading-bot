"""Incidents, alerts, explicit halt behavior, corrections, multi-day continuity and session validation (Phase 11 sections 8, 19-23, 31-32)."""

import json
import os

import pandas as pd
import pytest

from apex.ops import continuity as C
from apex.ops.audit import AuditEventType as A
from apex.ops.evidence import evidence_dir, verify_finalized, verify_package
from apex.ops.faults import FaultInjector
from apex.ops.incidents import (ALERT_KINDS, AlertConfig, AlertManager, CorrectionLog, IncidentClass, IssueType, Severity)
from apex.ops.runtime import SimulatedCrash
from apex.ops.session import SessionStore
from apex.ops.simulation import SimulatedSource
from apex.research_lab.common import IntegrityError, hash_of
from tests.p10_fixtures import stores
from tests.p11_fixtures import make_deploy_env, plan, prospective_system, run_days
from tests.test_p10_trading_accounting import _ForceHalt


class Sink:
    def __init__(self):
        self.payloads = []

    def send(self, p):
        self.payloads.append(p)
        return type("R", (), {"status": "SYNCED", "attempts": 1, "error": None})()


def _env(tmp_path, n=6, **kw):
    ops, market, dep, svc = make_deploy_env(tmp_path, n, **kw)
    return ops, market, dep, svc, Sink()


# ================================================================== incident log
def test_incidents_carry_every_required_field_and_classification(tmp_path):
    ops, market, dep, svc, sink = _env(tmp_path)
    log = svc.incidents
    i = log.open("feed", IncidentClass.DATA, IssueType.DATA_ISSUE, Severity.WARNING, "SPY bars missing", impact="SPY excluded for 3 cycles", action_taken="backfilled",
                 session_id="SES-20240301", affected_records=["SES-20240301:cycle 4"])
    for f in ("incident_id", "timestamp", "session_id", "component", "severity", "description", "impact", "action_taken", "affected_records", "resolution"):
        assert hasattr(i, f), f
    assert i.status == "OPEN" and i.resolution is None and i.incident_class == "DATA" and i.issue_type == "DATA_ISSUE"
    assert {c.value for c in IncidentClass} == {"DATA", "ACCOUNTING", "EXECUTION", "RISK", "MODEL", "RESEARCH", "INFRASTRUCTURE", "REPORTING"}
    assert {t.value for t in IssueType} == {"IMPLEMENTATION_BUG", "DATA_ISSUE", "OPERATIONAL_ISSUE", "RESEARCH_OBSERVATION"}


def test_opening_is_idempotent_and_resolution_needs_a_named_human(tmp_path):
    ops, market, dep, svc, sink = _env(tmp_path)
    log = svc.incidents
    a = log.open("x", IncidentClass.RISK, IssueType.OPERATIONAL_ISSUE, Severity.ERROR, "halt", session_id="S", dedupe_key="k1")
    assert log.open("x", IncidentClass.RISK, IssueType.OPERATIONAL_ISSUE, Severity.ERROR, "halt again", session_id="S", dedupe_key="k1") == a and len(log.all()) == 1
    with pytest.raises(ValueError):
        log.resolve(a.incident_id, "", "fixed")
    r = log.resolve(a.incident_id, "nehemiah", "reviewed the drawdown")
    assert r.status == "RESOLVED" and r.resolution == "reviewed the drawdown" and r.resolved_by == "nehemiah" and r.resolved_at
    assert log.resolve(a.incident_id, "other", "again").resolved_by == "nehemiah"  # first resolution stands
    assert not log.open_incidents()


def test_the_incident_log_is_append_only_and_tamper_evident(tmp_path):
    ops, market, dep, svc, sink = _env(tmp_path)
    log = svc.incidents
    for k in range(3):
        log.open("c", IncidentClass.REPORTING, IssueType.OPERATIONAL_ISSUE, Severity.INFO, f"note {k}", dedupe_key=f"k{k}")
    assert log.verify_chain()
    p = ops.root / "prospective" / "incidents.jsonl"
    p.write_text(p.read_text().replace("note 1", "note X", 1))
    with pytest.raises(IntegrityError):
        log.verify_chain()


def test_secrets_are_redacted_from_incident_text(tmp_path):
    secret = "-".join(["key", "VERYSECRET", "0123456789"])  # assembled at runtime: the static audit rightly rejects secret-looking literals in source
    ops, market, dep, svc, sink = _env(tmp_path, env={"BASE44_WEBHOOK_API_KEY": secret})
    i = svc.incidents.open("sync", IncidentClass.REPORTING, IssueType.OPERATIONAL_ISSUE, Severity.WARNING, f"post to https://h.example.com/x?token=abcd1234efgh failed with {secret}")  # synthetic-secret fixture
    assert "abcd1234efgh" not in i.description and "VERYSECRET" not in i.description


# ================================================================== alerts
def test_alert_kinds_are_exactly_the_operational_ones_and_market_losses_are_not_among_them():
    assert ALERT_KINDS == ("MANIFEST_INVALID", "DATA_STALE", "ACCOUNTING_MISMATCH", "RECONCILIATION_FAILURE", "RISK_HALT", "PROCESS_FAILURE", "STORAGE_FAILURE", "RESEARCH_ISOLATION_FAILURE",
                           "PAPER_ONLY_SAFETY_FAILURE")
    with pytest.raises(ValueError, match="operational"):
        AlertConfig(enabled={"MARKET_LOSS": True})
    with pytest.raises(ValueError):
        AlertConfig(severity={"DRAWDOWN": "ERROR"})


def test_alerts_are_configurable_deduplicated_and_delivery_never_raises(tmp_path):
    ops, market, dep, svc, sink = _env(tmp_path)
    got = []
    m = AlertManager(ops, svc.incidents, AlertConfig(enabled={"DATA_STALE": False}, severity={"RISK_HALT": "CRITICAL"}), notifier=got.append)
    assert m.raise_alert("DATA_STALE", "stale", "S") is None  # disabled by configuration
    a = m.raise_alert("RISK_HALT", "MAX_DAILY_LOSS", "S", "k")
    assert a["severity"] == "CRITICAL" and got == [a] and m.raise_alert("RISK_HALT", "again", "S", "k") is None  # announced once
    boom = AlertManager(ops, svc.incidents, notifier=lambda r: (_ for _ in ()).throw(RuntimeError("smtp down")))
    assert boom.raise_alert("STORAGE_FAILURE", "disk", "S", "k2")  # the notifier failed; the alert and its incident exist
    with pytest.raises(ValueError):
        m.raise_alert("MARKET_LOSS", "down 3%", "S")


def test_an_ordinary_market_loss_raises_no_alert_and_no_incident(tmp_path):
    ops, market, dep, svc, sink = _env(tmp_path)
    system = prospective_system(ops, market, svc, sinks=sink)
    reps = run_days(system, market, 5)  # the scenario's bear turn produces real losing trades
    losses = [json.loads(l)["daily_pnl"] for l in (ops.root / "prospective" / "daily_performance.jsonl").read_text().splitlines()]
    assert any(x < 0 for x in losses) and all(r.status == "CLOSED" for r in reps)
    assert svc.alerts.all() == [] and svc.incidents.all() == []  # losing money is not a system failure


def test_a_risk_limit_halt_raises_an_alert_and_an_incident_but_the_day_still_closes(tmp_path):
    ops, market, dep, svc, sink = _env(tmp_path)
    system = prospective_system(ops, market, svc, sinks=sink)
    run_days(system, market, 1)
    f = _ForceHalt(at=3)
    try:
        r = run_days(system, market, 1, start=1)[0]
    finally:
        f.restore()
    assert r.status == "CLOSED"
    a = [x for x in svc.alerts.all() if x["kind"] == "RISK_HALT"]
    assert len(a) == 1 and "MAX_DAILY_LOSS" in a[0]["detail"] and a[0]["incident_id"]
    inc = svc.incidents.get(a[0]["incident_id"])
    assert inc.incident_class == "RISK" and inc.status == "OPEN" and inc.severity == "ERROR"


def test_a_data_outage_raises_data_stale(tmp_path):
    ops, market, dep, svc, sink = _env(tmp_path)
    ts = plan(market, 0).cycle_times
    system = prospective_system(ops, market, svc, source=SimulatedSource(market, faults={(tk, t): "CONNECTION" for tk in market.tickers for t in ts[4:7]}), sinks=sink)
    assert run_days(system, market, 1)[0].status == "CLOSED"
    assert [a["kind"] for a in svc.alerts.all()] == ["DATA_STALE"] and svc.incidents.all()[0].incident_class == "DATA"


def test_a_process_interruption_raises_process_failure_and_the_session_recovers(tmp_path):
    ops, market, dep, svc, sink = _env(tmp_path)
    with pytest.raises(SimulatedCrash):
        prospective_system(ops, market, svc, sinks=sink, fault_hook=FaultInjector("after_fill", 1)).run_session(plan(market, 0))
    r = prospective_system(ops, market, svc, sinks=sink).run_session(plan(market, 0))
    assert r.status == "CLOSED" and r.recovered
    assert [a["kind"] for a in svc.alerts.all()] == ["PROCESS_FAILURE"] and svc.incidents.all()[0].incident_class == "INFRASTRUCTURE"
    assert verify_finalized(ops) == []  # the recovered session's evidence is complete and final


# ================================================================== explicit halt behavior
def _accounting_break(system):
    def hook(p):
        if p == "during_performance":
            system.rt.engine.ledger.cash += 25.0
    return hook


def test_a_critical_integrity_failure_preserves_evidence_records_an_incident_and_halts(tmp_path):
    ops, market, dep, svc, sink = _env(tmp_path)
    run_days(prospective_system(ops, market, svc, sinks=sink), market, 1)
    system = prospective_system(ops, market, svc, sinks=sink)
    system.fault_hook = _accounting_break(system)
    r = system.run_session(plan(market, 1))
    assert r.status == "FAILED" and system.rt.state.value == "HALTED"
    halts = sorted((ops.root / "prospective" / "halts").iterdir())
    assert len(halts) == 1 and {p.name for p in halts[0].iterdir()} >= {"state.json", "journal.jsonl", "audit.jsonl", "health.json", "reconciliation.json"}
    rec = json.loads((halts[0] / "reconciliation.json").read_text())
    assert rec["status"] == "FAILED" and "cash" in rec["reason"]
    inc = [i for i in svc.incidents.all() if i.severity == "CRITICAL"]
    assert len(inc) >= 1 and any(i.incident_class == "ACCOUNTING" and i.status == "OPEN" and i.affected_records for i in inc)
    assert {a["kind"] for a in svc.alerts.all()} >= {"ACCOUNTING_MISMATCH"}
    st = SessionStore(ops.paper_dir, "SES-20240304").read_state()
    assert st["state"] == "HALTED"  # the session is left exactly as it was: not closed, not edited, not deleted
    from apex.ops.evidence import verify_package
    verify_package(evidence_dir(ops, "SES-20240304"))  # the failing session's own evidence exists and verifies


def test_resume_is_only_after_explicit_validation_and_resolution(tmp_path):
    ops, market, dep, svc, sink = _env(tmp_path)
    run_days(prospective_system(ops, market, svc, sinks=sink), market, 1)
    bad = prospective_system(ops, market, svc, sinks=sink)
    bad.fault_hook = _accounting_break(bad)
    assert bad.run_session(plan(market, 1)).status == "FAILED"
    nxt = prospective_system(ops, market, svc, sinks=sink)
    r = nxt.run_session(plan(market, 2))
    assert r.status == "STARTUP_BLOCKED" and {c.name for c in r.startup.checks if not c.ok} >= {"Incident Gate"}  # the next day does not start over an unresolved critical incident
    for i in svc.incidents.blocking():
        svc.incidents.resolve(i.incident_id, "nehemiah", "validated the ledger against the fills; the injected +25 cash error is the cause")
    after = prospective_system(ops, market, svc, sinks=sink).run_session(plan(market, 2))
    assert after.status in ("RECOVERY_REFUSED", "CLOSED", "HALTED")  # the HALTED prior-date session still needs an explicit recover/stop; the gate no longer blocks
    assert "Incident Gate" not in {c.name for c in (after.startup.checks if after.startup else []) if not c.ok}


# ================================================================== corrections
def test_a_correction_never_touches_the_original_evidence(tmp_path):
    ops, market, dep, svc, sink = _env(tmp_path)
    reps = run_days(prospective_system(ops, market, svc, sinks=sink), market, 2)
    d = evidence_dir(ops, reps[0].session_id)
    before = {p.name: p.read_bytes() for p in d.iterdir()}
    log = CorrectionLog(ops)
    rec = log.record([reps[0].session_id, reps[1].session_id], "slippage was double counted in the attribution table", "nehemiah", "prospective/corrections/COR-0001-recalc.json")
    assert rec["correction_id"] == "COR-0001" and rec["original_evidence"] == "PRESERVED_UNCHANGED" and rec["affected_sessions"] == sorted([reps[0].session_id, reps[1].session_id])
    assert {p.name: p.read_bytes() for p in d.iterdir()} == before and verify_finalized(ops) == []
    assert log.for_session(reps[1].session_id) == [json.loads(l) for l in (ops.root / "prospective" / "corrections.jsonl").read_text().splitlines()]
    with pytest.raises(ValueError):
        log.record([], "x", "n")
    with pytest.raises(ValueError):
        log.record([reps[0].session_id], "x", "  ")


# ================================================================== continuity
def test_multi_day_state_is_continuous(tmp_path):
    ops, market, dep, svc, sink = _env(tmp_path, 8)
    reps = run_days(prospective_system(ops, market, svc, sinks=sink), market, 8)
    c = C.validate_continuity(ops)
    assert c.ok and c.sessions == [r.session_id for r in reps] and c.problems == []
    assert stores(ops, "portfolio_states.csv")["prov_session_id"].nunique() == 8
    for a, b in zip(reps, reps[1:]):  # no silent reset: each day's start is the previous day's close
        sa = SessionStore(ops.paper_dir, a.session_id).read_state()
        sb = SessionStore(ops.paper_dir, b.session_id).read_state()["counters"]["start_state"]
        assert sb["order_history"] == len(C._engine_at(ops, a.session_id, sa["counters"]["last_snapshot_seq"]).order_history)


def test_a_reset_of_any_carried_state_is_detected(tmp_path):
    ops, market, dep, svc, sink = _env(tmp_path, 4)
    reps = run_days(prospective_system(ops, market, svc, sinks=sink), market, 3)
    p = ops.paper_dir / "sessions" / reps[2].session_id / "state.json"
    d = json.loads(p.read_text())
    from apex.research_lab.common import canonical_json, hash_of
    for key, val, frag in (("cash", 100_000.0, "cash"), ("cumulative_realized_pnl", 0.0, "realized P&L was reset"), ("peak_equity", 100_000.0, "peak equity")):
        st = json.loads(p.read_text())
        orig = st["state"]["counters"]["start_state"][key]
        if abs(orig - val) < 0.5:
            continue
        st["state"]["counters"]["start_state"][key] = val
        st["state_hash"] = hash_of(st["state"])
        p.write_text(canonical_json(st))
        assert any(frag in x for x in C.validate_continuity(ops).problems), key
        st["state"]["counters"]["start_state"][key] = orig
        st["state_hash"] = hash_of(st["state"])
        p.write_text(canonical_json(st))
    assert C.validate_continuity(ops).ok
    _ = d


def test_a_missed_trading_day_is_reported_and_a_model_change_needs_a_recorded_approval(tmp_path):
    ops, market, dep, svc, sink = _env(tmp_path, 6)
    system = prospective_system(ops, market, svc, sinks=sink)
    system.run_session(plan(market, 0))
    system.run_session(plan(market, 2))  # 03-05: 03-04 was never run
    c = C.validate_continuity(ops)
    assert c.ok and any("no session" in n and market.dates[1] in n for n in c.notes)  # a fact, surfaced -- never papered over
    # a model/config change with no recorded activation between the sessions is a PROBLEM
    p = ops.paper_dir / "sessions" / "SES-20240305" / "state.json"
    from apex.research_lab.common import canonical_json, hash_of
    st = json.loads(p.read_text())
    st["state"]["manifest"]["model_version"] = "some-other-model"
    st["state_hash"] = hash_of(st["state"])
    p.write_text(canonical_json(st))
    assert any("with NO recorded approval" in x for x in C.validate_continuity(ops).problems)


def test_unfinalized_or_modified_evidence_breaks_continuity(tmp_path):
    ops, market, dep, svc, sink = _env(tmp_path, 4)
    reps = run_days(prospective_system(ops, market, svc, sinks=sink), market, 2)
    d = evidence_dir(ops, reps[0].session_id)
    os.chmod(d, 0o755)
    os.chmod(d / "trades.csv", 0o644)
    (d / "trades.csv").write_text("x\n")
    assert any("evidence" in x for x in C.validate_continuity(ops).problems)


def test_a_package_built_before_integration_json_existed_still_verifies(tmp_path):
    """Phase 17 added integration.json as a new evidence file, written for every session from that point on -- but a
    real evidence package built before Phase 17 existed (or a package a future phase adds yet another new file after)
    never wrote it and never will. verify_package must not retroactively fail a package for lacking a file that
    postdates it; only files present in that package's OWN manifest are hash-verified, and only the original,
    stable Phase 10/11 file set is unconditionally required."""
    ops, market, dep, svc, sink = _env(tmp_path)
    r = run_days(prospective_system(ops, market, svc, sinks=sink), market, 1)[0]
    d = evidence_dir(ops, r.session_id)
    manifest_path = d / "MANIFEST.json"
    manifest = json.loads(manifest_path.read_text())
    assert "integration.json" in manifest["files"]  # this package DOES have it (built with current code)
    os.chmod(d, 0o755)
    os.chmod(manifest_path, 0o644)
    (d / "integration.json").unlink()
    del manifest["files"]["integration.json"]
    manifest["package_hash"] = hash_of(manifest["files"])
    manifest_path.write_text(json.dumps(manifest))
    verify_package(d)  # no longer lists or contains integration.json -- exactly like a pre-Phase-17 package -- and still verifies clean


def test_a_package_genuinely_missing_an_original_required_file_still_fails(tmp_path):
    """The fix above narrows what's unconditionally required -- it must not also excuse a package that is missing
    one of the STABLE, original files every real session has always produced."""
    ops, market, dep, svc, sink = _env(tmp_path)
    r = run_days(prospective_system(ops, market, svc, sinks=sink), market, 1)[0]
    d = evidence_dir(ops, r.session_id)
    manifest_path = d / "MANIFEST.json"
    manifest = json.loads(manifest_path.read_text())
    os.chmod(d, 0o755)
    os.chmod(manifest_path, 0o644)
    del manifest["files"]["trades.csv"]
    manifest["package_hash"] = hash_of(manifest["files"])
    manifest_path.write_text(json.dumps(manifest))
    with pytest.raises(IntegrityError):
        verify_package(d)


# ================================================================== first-session (and every-session) validation
def test_the_first_completed_session_validates_end_to_end(tmp_path):
    ops, market, dep, svc, sink = _env(tmp_path)
    r = run_days(prospective_system(ops, market, svc, sinks=sink), market, 1)[0]
    v = C.validate_session(ops, r.session_id)
    names = [n for n, _, _ in v.checks]
    for n in ("session_closed", "snapshot_exists", "cash", "ending_equity", "starting_equity", "realized_plus_unrealized", "positions", "fills_match_orders", "trades", "evidence_package",
              "evidence_ending_equity", "evidence_reconciled", "evidence_finalized", "base44_payload"):
        assert n in names, n
    assert v.ok, v.failures


def test_validation_catches_a_ledger_that_disagrees_with_its_records(tmp_path):
    ops, market, dep, svc, sink = _env(tmp_path)
    r = run_days(prospective_system(ops, market, svc, sinks=sink), market, 1)[0]
    p = ops.paper_dir / "stores" / "portfolio_states.csv"
    df = pd.read_csv(p)
    df.loc[df.index[-1], "cash"] += 500.0
    df.to_csv(p, index=False)
    v = C.validate_session(ops, r.session_id)
    assert not v.ok and any(x.startswith("cash") or x.startswith("ending_equity") for x in v.failures)


def test_validation_reports_an_open_session_as_not_closed(tmp_path):
    ops, market, dep, svc, sink = _env(tmp_path)
    with pytest.raises(SimulatedCrash):
        prospective_system(ops, market, svc, sinks=sink, fault_hook=FaultInjector("after_fill", 1)).run_session(plan(market, 0))
    v = C.validate_session(ops, "SES-20240301")
    assert not v.ok and v.failures[0].startswith("session_closed")


_ = (A,)
