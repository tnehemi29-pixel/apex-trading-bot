"""Base44 category separation, sinks that can never block local operation, the system status report, the daily operational summary,
diagnostics (secrets are CONFIGURED/MISSING/INVALID only) and the CLI entry points (Phase 9 sections 21-24, 34-35, 36 'Reporting')."""

import json
import subprocess
import sys
from pathlib import Path

import pytest

from apex.ops import cli
from apex.ops import reporting_ops as R
from apex.ops.audit import AuditEventType as A
from apex.ops.daily_summary import build_daily_operational_summary, render_daily_operational_text
from apex.ops.diagnostics import render_diagnostics_text, run_diagnostics
from apex.ops.health import ComponentStatus as CS
from apex.ops.status import build_system_status, render_status_text
from apex.performance.base44_sync import RetryPolicy
from apex.research_lab.common import GovernanceError
from tests.ops_fixtures import drive, make_ops, new_runtime, performance_payload, register_baseline, scenario
from tests.ops_lab import ops_with_baseline, run_supported
from tests.lab_fixtures import trending_source

SECRET = "sk-live-SUPERSECRET-0123456789"
URL_SECRET = "https://hooks.example.com/ingest?token=URLTOKEN123456"  # synthetic-secret: redaction fixture
ROOT = Path(__file__).resolve().parents[1]


def _rec(ops, category=R.ReportingCategory.ACTIVE_PAPER, kind="k", **kw):
    kw.setdefault("strategy_version", "APEX-V1")
    return R.envelope(ops, category, kind, **kw)


def _payload(ops, *records):
    return R.wrap(ops, list(records))


# ================================================================== category separation contract
def test_every_category_carries_the_mandatory_fields(tmp_path):
    ops, _ = ops_with_baseline(tmp_path)
    recs = [_rec(ops, R.ReportingCategory.ACTIVE_PAPER), _rec(ops, R.ReportingCategory.SHADOW, experiment_id="EXP-1"),
            _rec(ops, R.ReportingCategory.HISTORICAL_RESEARCH, experiment_id="EXP-1"), _rec(ops, R.ReportingCategory.RESEARCH_EXPERIMENT, experiment_id="EXP-1")]
    for r in recs:
        assert r["reporting_category"] and r["timestamp"] and r["system_version"] == "APEX-INTRADAY-V1-PHASE11" and r["evidence_class"]
    assert [r["evidence_class"] for r in recs] == ["PAPER_NON_PROSPECTIVE", "HYPOTHETICAL_SHADOW", "HISTORICAL_BACKTEST", "RESEARCH_METADATA"]
    assert recs[1]["portfolio_type"] == "SHADOW" and recs[0]["strategy_version"] == "APEX-V1" and recs[2]["experiment_id"] == "EXP-1"
    assert _payload(ops, *recs)["schema_version"] == R.SCHEMA_VERSION


@pytest.mark.parametrize("category", ["SHADOW", "HISTORICAL_RESEARCH", "RESEARCH_EXPERIMENT"])
@pytest.mark.parametrize("key", sorted(R.PORTFOLIO_ONLY_KEYS))
def test_non_paper_records_can_never_carry_portfolio_fields(tmp_path, category, key):
    ops, _ = ops_with_baseline(tmp_path)
    r = _rec(ops, R.ReportingCategory(category), experiment_id="EXP-1", **{key: 1.0})
    with pytest.raises(GovernanceError, match="portfolio-only"):
        R.validate_payload({"records": [r]})


def test_shadow_and_historical_results_cannot_be_labeled_prospective(tmp_path):
    ops, _ = ops_with_baseline(tmp_path)
    for cat in (R.ReportingCategory.SHADOW, R.ReportingCategory.HISTORICAL_RESEARCH):
        r = _rec(ops, cat, experiment_id="EXP-1")
        r["evidence_class"] = "PAPER_NON_PROSPECTIVE" if cat == R.ReportingCategory.SHADOW else "PROSPECTIVE_PAPER"
        with pytest.raises(GovernanceError, match="cannot be labeled prospective"):
            R.validate_payload({"records": [r]})
    r = _rec(ops, R.ReportingCategory.SHADOW, experiment_id="EXP-1")
    r["portfolio_type"] = "ACTIVE_PAPER"
    with pytest.raises(GovernanceError, match="portfolio_type=SHADOW"):
        R.validate_payload({"records": [r]})


@pytest.mark.parametrize("field", ["timestamp", "system_version", "kind", "evidence_class"])
def test_a_missing_mandatory_field_is_rejected(tmp_path, field):
    ops, _ = ops_with_baseline(tmp_path)
    r = _rec(ops)
    del r[field]
    with pytest.raises(GovernanceError, match="mandatory field"):
        R.validate_payload({"records": [r]})


def test_experiment_id_and_strategy_version_are_required_where_applicable(tmp_path):
    ops, _ = ops_with_baseline(tmp_path)
    for kind in ("experiment", "validation_result", "research_report", "historical_result"):
        cat = R.ReportingCategory.HISTORICAL_RESEARCH if kind == "historical_result" else R.ReportingCategory.RESEARCH_EXPERIMENT
        with pytest.raises(GovernanceError, match="experiment_id"):
            R.validate_payload({"records": [R.envelope(ops, cat, kind)]})
    with pytest.raises(GovernanceError, match="strategy_version"):
        R.validate_payload({"records": [R.envelope(ops, R.ReportingCategory.ACTIVE_PAPER, "performance")]})
    with pytest.raises(GovernanceError, match="invalid reporting_category"):
        R.validate_payload({"records": [{**_rec(ops), "reporting_category": "PAPER"}]})
    with pytest.raises(GovernanceError, match="records"):
        R.validate_payload({})
    assert R.envelope(ops, R.ReportingCategory.ACTIVE_PAPER, "k", strategy_version="V", x=float("nan"))["x"] is None  # the envelope nulls non-finite numbers
    with pytest.raises(GovernanceError, match="strict JSON"):
        R.validate_payload({"records": [{**_rec(ops), "x": float("nan")}]})  # ...and a hand-built record with NaN is refused


def test_only_an_active_paper_performance_payload_can_be_published_as_active_paper(tmp_path):
    ops, _ = ops_with_baseline(tmp_path)
    with pytest.raises(GovernanceError, match="ACTIVE_PAPER"):
        R.active_paper_records(ops, {"reporting_category": "SHADOW"}, None)
    with pytest.raises(GovernanceError):
        R.active_paper_records(ops, {}, None)


# ================================================================== real records from a real lab
def test_research_records_cover_all_research_categories_from_the_real_lab(tmp_path):
    ops, _ = ops_with_baseline(tmp_path)
    source = trending_source()
    exp, runner, out = run_supported(ops, source)
    from apex.ops.research_ops import PromotionWorkflow
    from tests.lab_flow import feed_shadow
    PromotionWorkflow(ops).register_shadow(exp.spec.candidate_model_version, "nehemiah")
    feed_shadow(ops.gov, exp, runner, source, n=2, active_model="apex-v1-ensemble")
    recs = R.research_records(ops)
    payload = _payload(ops, *recs)  # the whole batch passes the contract
    by = {}
    for r in payload["records"]:
        by.setdefault((r["reporting_category"], r["kind"]), []).append(r)
    assert {"experiment", "validation_result", "research_report", "model_version", "promotion_history"} <= {k for c, k in by if c == "RESEARCH_EXPERIMENT"}
    assert ("HISTORICAL_RESEARCH", "historical_result") in by and ("SHADOW", "shadow_result") in by
    hist = by[("HISTORICAL_RESEARCH", "historical_result")][0]
    assert hist["experiment_id"] == exp.experiment_id and "not prospective" in hist["note"] and hist["evidence_class"] == "HISTORICAL_BACKTEST"
    shadow = by[("SHADOW", "shadow_result")][0]
    assert "not portfolio performance" in shadow["note"] and shadow["portfolio_type"] == "SHADOW" and not (R.PORTFOLIO_ONLY_KEYS & set(shadow))
    assert not any(r["reporting_category"] == "ACTIVE_PAPER" for r in payload["records"])  # research data is never presented as the portfolio
    promo = by[("RESEARCH_EXPERIMENT", "promotion_history")][0]
    assert promo["activation_kind"] == "BASELINE" and promo["model_version"] == "apex-v1-ensemble"
    assert all(r["system_version"] and r["timestamp"] for r in payload["records"])


def test_active_paper_records_wrap_the_real_performance_payload_with_session_provenance(tmp_path):
    ops, _ = ops_with_baseline(tmp_path)
    rt = new_runtime(ops)
    rt.start()
    drive(rt, scenario(1))
    perf, _ = performance_payload(ops)
    recs = R.active_paper_records(ops, perf, {"session_id": rt.session.session_id, "strategy_version": rt.session.strategy_version})
    p = _payload(ops, *recs)
    r = p["records"][0]
    assert r["reporting_category"] == "ACTIVE_PAPER" and r["strategy_version"] == "APEX-V1" and r["performance"]["simulated"] is True
    assert r["performance"]["reporting_category"] == "ACTIVE_PAPER" and r["session"]["session_id"] == rt.session.session_id
    assert r["performance"]["integrity_ok"] is True
    assert not any(x["reporting_category"] != "ACTIVE_PAPER" for x in p["records"])  # never mixed into the same payload section


# ================================================================== base44 failure never blocks local operation
class _Boom:
    def send(self, payload):
        raise ConnectionError(f"cannot reach {URL_SECRET}")


def test_dispatch_never_raises_for_a_failing_or_misbehaving_sink_and_marks_health(tmp_path):
    ops, _ = ops_with_baseline(tmp_path, env={"BASE44_WEBHOOK_API_KEY": SECRET})
    p = _payload(ops, _rec(ops))
    res = R.dispatch(ops, _Boom(), p)
    assert res.status == "FAILED" and ops.health.status_of("base44_sync") == CS.FAILED
    a = ops.audit.read(A.BASE44_SYNC)[0]
    assert a["severity"] == "WARNING" and a["ids"]["categories"] == ["ACTIVE_PAPER"] and a["detail"]["status"] == "FAILED"
    assert "URLTOKEN123456" not in json.dumps(ops.audit.read()) and "URLTOKEN123456" not in json.dumps(ops.health.events())  # the URL's token is redacted everywhere
    assert R.dispatch(ops, R.LocalOutboxSink(tmp_path / "out.jsonl"), p).status == "SPOOLED" and ops.health.status_of("base44_sync") == CS.HEALTHY


def test_a_contract_violating_payload_is_refused_and_recorded_not_raised(tmp_path):
    ops, _ = ops_with_baseline(tmp_path)
    bad = {"records": [{**_rec(ops, R.ReportingCategory.SHADOW, experiment_id="E"), "equity": 1.0}]}
    res = R.dispatch(ops, R.LocalOutboxSink(tmp_path / "out.jsonl"), bad)
    assert res.status == "FAILED" and "portfolio-only" in res.error and not (tmp_path / "out.jsonl").exists()  # never delivered


def test_null_sink_disables_the_component_and_the_outbox_sink_spools(tmp_path):
    ops, _ = ops_with_baseline(tmp_path)
    p = _payload(ops, _rec(ops))
    assert R.dispatch(ops, R.NullSink(), p).status == "NOT_CONFIGURED" and ops.health.status_of("base44_sync") == CS.DISABLED
    sink = R.LocalOutboxSink(tmp_path / "sub" / "outbox.jsonl")
    assert sink.send(p).status == "SPOOLED" and json.loads((tmp_path / "sub" / "outbox.jsonl").read_text())["records"][0]["kind"] == "k"
    blocked = tmp_path / "file"
    blocked.write_text("x")
    assert R.LocalOutboxSink(blocked / "nested.jsonl").send(p).status == "FAILED"  # an unwritable spool is a status, not an exception


def test_base44_research_sink_retries_boundedly_and_spools_failures(tmp_path):
    ops, _ = ops_with_baseline(tmp_path)
    calls = []

    def transport(payload):
        calls.append(1)
        raise ConnectionError("down")
    sink = R.Base44ResearchSink(RetryPolicy(max_attempts=3, base_delay_seconds=0.0), transport, tmp_path / "outbox.jsonl", sleep=lambda s: None)
    res = R.dispatch(ops, sink, _payload(ops, _rec(ops)))
    assert res.status == "FAILED" and len(calls) == 3 and (tmp_path / "outbox.jsonl").exists()
    ok = R.Base44ResearchSink(RetryPolicy(max_attempts=1), lambda p: type("R", (), {"status_code": 200})(), None, sleep=lambda s: None)
    assert R.dispatch(ops, ok, _payload(ops, _rec(ops))).status == "SYNCED" and ops.health.status_of("base44_sync") == CS.HEALTHY


def test_base44_failure_does_not_stop_paper_trading(tmp_path):
    ops, _ = ops_with_baseline(tmp_path)
    rt = new_runtime(ops)
    rt.start()
    drive(rt, scenario(1)[:3])
    R.dispatch(ops, _Boom(), _payload(ops, _rec(ops)))
    assert ops.health.status_of("base44_sync") == CS.FAILED
    outs = drive(rt, scenario(1)[3:])
    assert all(o.ok for o in outs) and rt.state.value in ("RUNNING", "DEGRADED") and rt.engine is not None


# ================================================================== system status report
def test_status_before_any_session_and_before_any_baseline(tmp_path):
    ops = make_ops(tmp_path)
    s = build_system_status(ops)
    assert s["paper_session"]["state"] == "NO_SESSION" and s["manifest_status"]["status"] == "MISSING" and s["manifest_status"]["failures"]
    assert "MISSING" in render_status_text(s)
    register_baseline(ops)
    assert build_system_status(ops)["manifest_status"]["status"] == "VALID"


def test_status_reports_every_required_field_for_a_live_session(tmp_path):
    ops, _ = ops_with_baseline(tmp_path, env={"BASE44_WEBHOOK_API_KEY": SECRET, "BASE44_RESEARCH_WEBHOOK_URL": URL_SECRET})
    rt = new_runtime(ops)
    rt.start()
    drive(rt, scenario(1)[:4])
    s = build_system_status(ops)
    for k in ("system_version", "paper_session", "active_strategy", "active_model", "manifest_status", "data_feed_status", "portfolio_status", "risk_status", "research_worker",
              "research_queue", "model_versions_by_state", "performance_engine", "base44", "storage", "last_heartbeat", "last_successful_cycle", "degraded_components"):
        assert k in s, k
    sess = s["paper_session"]
    assert sess["state"] == "RUNNING" and sess["cycles"] == 4 and sess["session_id"] == rt.session.session_id and sess["working_tree_clean"] is True
    assert s["active_model"]["model_version"] == "apex-v1-ensemble" and s["manifest_status"]["status"] == "VALID" and s["model_versions_by_state"]["FROZEN_ACTIVE"] == 1
    assert s["base44"]["endpoints"]["BASE44_WEBHOOK_API_KEY"] == "CONFIGURED" and s["base44"]["endpoints"]["BASE44_WEBHOOK_URL"] == "MISSING"
    assert s["storage"]["paper_dir"]["ok"] and s["research_queue"]["tasks"]["QUEUED"] == 0
    dumped = json.dumps(s, default=str) + render_status_text(s)
    assert SECRET not in dumped and "URLTOKEN123456" not in dumped and "hooks.example.com" not in dumped


def test_status_reflects_degradation_a_corrupt_session_and_a_broken_manifest(tmp_path):
    ops, _ = ops_with_baseline(tmp_path)
    rt = new_runtime(ops)
    rt.start()
    ops.health.report_error("data_feed", "provider down")
    s = build_system_status(ops)
    assert "data_feed" in s["degraded_components"] and s["risk_status"]["entries_blocked_by"] == ["data_feed"] and "data_feed" in render_status_text(s)
    (ops.paper_dir / "sessions" / rt.session.session_id / "state.json").write_text("{corrupt")
    corrupt = build_system_status(ops)
    assert corrupt["paper_session"]["state"] == "CORRUPT" and "error" in corrupt["paper_session"]  # reported, never silently repaired
    p = ops.gov.artifacts.path_for(ops.gov.manifests.load_active("APEX-V1").artifact_hash)
    p.write_text(p.read_text() + " ")
    assert build_system_status(ops)["manifest_status"]["status"] == "INVALID"


# ================================================================== daily operational summary
def test_daily_summary_counts_come_from_the_audit_log_and_sections_are_separate(tmp_path):
    ops, _ = ops_with_baseline(tmp_path)
    rt = new_runtime(ops)
    rt.start()
    drive(rt, scenario(1))
    perf, _ = performance_payload(ops)
    s = build_daily_operational_summary(ops, "2024-06-10", perf["daily_report"]["structured"])
    assert s["trading"] == {"cycles": 6, "paper_orders": 4, "paper_fills": 4, "position_changes": 4, "entries_rejected": s["trading"]["entries_rejected"]}
    for sec in ("trading", "risk", "research", "model_status", "data_quality", "system", "active_paper_performance"):
        assert sec in s
    assert s["model_status"]["active_model_version"] == "apex-v1-ensemble" and s["system"]["uptime_seconds"] > 0 and s["risk"]["invariant_violations"] == 0
    text = render_daily_operational_text(s)
    for h in ("ACTIVE PAPER PERFORMANCE", "TRADING", "RISK", "RESEARCH", "SYSTEM", "MODEL STATUS", "DATA QUALITY"):
        assert h in text, h
    assert "equity" in text.split("TRADING")[0]  # performance is its own section
    assert build_daily_operational_summary(ops, "2030-01-01")["trading"]["cycles"] == 0
    assert "n/a" in render_daily_operational_text(build_daily_operational_summary(ops, "2030-01-01"))


def test_daily_summary_reflects_research_activity(tmp_path):
    ops, _ = ops_with_baseline(tmp_path)
    from tests.ops_lab import make_service
    from apex.research_lab.drift import ResearchEvent
    from apex.research_lab.triggers import trigger_from_event
    svc, queue, _ = make_service(ops)
    svc.start()
    queue.enqueue(trigger_from_event(ResearchEvent("EVT-1", "PERFORMANCE_DRIFT", "PERFORMANCE_DRIFT", "HIGH", "rolling_return", {}, "2024-01-02T00:00:00+00:00")))
    svc.step()
    day = str(__import__("pandas").Timestamp(ops.clock()).tz_convert("America/New_York").date())
    s = build_daily_operational_summary(ops, day)
    assert s["research"]["experiments_completed"] == 1 and s["research"]["tasks"] >= 1


# ================================================================== diagnostics + secrets
def test_diagnostics_report_secrets_only_as_configured_missing_or_invalid(tmp_path):
    env = {"BASE44_WEBHOOK_API_KEY": SECRET, "BASE44_WEBHOOK_URL": "not-a-url-but-secret-abc", "BASE44_RESEARCH_WEBHOOK_URL": URL_SECRET}
    ops, _ = ops_with_baseline(tmp_path, env=env)
    d = run_diagnostics(ops)
    st = {c["name"]: c["status"] for c in d["checks"]}
    detail = {c["name"]: c["detail"] for c in d["checks"]}
    assert detail["base44:BASE44_WEBHOOK_API_KEY"] == "CONFIGURED" and detail["base44:BASE44_WEBHOOK_URL"] == "INVALID" and detail["base44:BASE44_RESEARCH_WEBHOOK_URL"] == "CONFIGURED"
    assert detail["base44:BASE44_PERFORMANCE_WEBHOOK_URL"] == "MISSING" and st["base44:BASE44_PERFORMANCE_WEBHOOK_URL"] == "DEGRADED" and st["base44:BASE44_WEBHOOK_URL"] == "FAIL"
    text = json.dumps(d) + render_diagnostics_text(d)
    for leak in (SECRET, "URLTOKEN123456", "not-a-url-but-secret-abc", "hooks.example.com"):
        assert leak not in text


def test_diagnostics_verdicts(tmp_path):
    ops = make_ops(tmp_path)
    d = run_diagnostics(ops)
    st = {c["name"]: c["status"] for c in d["checks"]}
    assert st["active_manifest"] == "DEGRADED" and d["overall"] == "DEGRADED" and st["python_environment"] == "PASS" and st["audit_log_integrity"] == "PASS"
    register_baseline(ops)
    ok = run_diagnostics(ops)
    assert {c["name"]: c["status"] for c in ok["checks"]}["active_manifest"] == "PASS" and ok["overall"] in ("PASS", "DEGRADED")
    p = ops.gov.artifacts.path_for(ops.gov.manifests.load_active("APEX-V1").artifact_hash)
    p.write_text(p.read_text() + " ")
    bad = run_diagnostics(ops)
    assert bad["overall"] == "FAIL" and {c["name"]: c["status"] for c in bad["checks"]}["model_artifacts"] == "FAIL"


def test_diagnostics_detect_a_tampered_audit_log_and_a_dirty_tree(tmp_path):
    ops, _ = ops_with_baseline(tmp_path)
    ops.audit.record(A.SESSION_START, "s", "v", {"a": 1}, {})
    p = ops.ops_dir / "audit.jsonl"
    p.write_text(p.read_text().replace('"a":1', '"a":2', 1))
    assert {c["name"]: c["status"] for c in run_diagnostics(ops)["checks"]}["audit_log_integrity"] == "FAIL"
    dirty = make_ops(tmp_path / "dirty", clean=False)
    assert {c["name"]: c["status"] for c in run_diagnostics(dirty)["checks"]}["repository_state"] == "DEGRADED"


# ================================================================== CLI
def _run(ops, *argv, source=None):
    lines: list[str] = []
    rc = cli.main(list(argv), ops=ops, out=lines.append, source=source)
    return rc, "\n".join(lines)


def test_cli_governance_commands(tmp_path):
    ops = make_ops(tmp_path)
    rc, out = _run(ops, "governance", "validate")
    assert rc == cli.EXIT_FAIL and "INVALID" in out
    rc, out = _run(ops, "governance", "register-baseline", "--approver", "nehemiah")
    assert rc == cli.EXIT_OK and "registered: APEX-V1 FROZEN_ACTIVE" in out
    assert _run(ops, "governance", "register-baseline", "--approver", "nehemiah")[1].startswith("already registered")
    rc, out = _run(ops, "governance", "active")
    assert rc == cli.EXIT_OK and "apex-v1-ensemble" in out and "VALID" in out
    rc, out = _run(ops, "--json", "governance", "history")
    rows = json.loads(out)
    assert rows[0]["kind"] == "BASELINE" and rows[0]["approver"] == "nehemiah"
    rc, out = _run(ops, "--json", "governance", "configs")
    assert json.loads(out)[0]["config_version"] == "CFG-V1-BASELINE"
    assert _run(ops, "governance", "validate") == (cli.EXIT_OK, "VALID")


def test_cli_paper_status_dry_run_and_start_fail_closed_without_a_baseline(tmp_path):
    ops = make_ops(tmp_path)
    rc, out = _run(ops, "paper", "start", "--dry-run")
    assert rc == cli.EXIT_FAIL and "INVALID" in out
    rc, out = _run(ops, "paper", "start")
    assert rc == cli.EXIT_FAIL and out.startswith("REFUSED") and not ops.paper_dir.exists()  # the engine refused and persisted nothing
    rc, out = _run(ops, "--json", "paper", "status")
    assert rc == cli.EXIT_OK and json.loads(out)["manifest_status"]["status"] == "MISSING"


def test_cli_paper_session_lifecycle(tmp_path):
    ops, _ = ops_with_baseline(tmp_path)
    assert _run(ops, "paper", "start", "--dry-run") == (cli.EXIT_OK, "DRY RUN: manifest VALID")
    rc, out = _run(ops, "paper", "start", "--session-id", "SES-CLI")
    assert rc == cli.EXIT_OK and "SES-CLI" in out and "RUNNING" in out
    assert "PAUSED" in _run(ops, "paper", "pause", "--actor", "nehemiah", "--reason", "lunch")[1]
    assert "RUNNING" in _run(ops, "paper", "resume", "--actor", "nehemiah", "--reason", "back")[1]
    st = json.loads(_run(ops, "--json", "paper", "status")[1])
    assert st["paper_session"]["session_id"] == "SES-CLI" and st["paper_session"]["state"] == "RUNNING"
    rc, out = _run(ops, "paper", "recover")
    assert rc == cli.EXIT_OK and "recovered: RUNNING" in out
    assert "CLOSED" in _run(ops, "paper", "stop", "--actor", "nehemiah", "--reason", "eod")[1]
    assert json.loads(_run(ops, "--json", "paper", "status")[1])["paper_session"]["state"] == "CLOSED"


def test_cli_research_status_and_queue(tmp_path):
    ops, _ = ops_with_baseline(tmp_path)
    rc, out = _run(ops, "--json", "research", "status")
    assert rc == cli.EXIT_OK and json.loads(out)["status"] == "NOT_STARTED"
    assert _run(ops, "research", "queue") == (cli.EXIT_OK, "queue empty")
    rc, out = _run(ops, "research", "worker", "--steps", "2", source=trending_source())
    assert rc == cli.EXIT_OK and json.loads(_run(ops, "--json", "research", "status")[1])["status"] == "STOPPED"


def test_cli_diagnose_exit_codes_and_no_secret_output(tmp_path):
    ops, _ = ops_with_baseline(tmp_path, env={"BASE44_WEBHOOK_API_KEY": SECRET})
    rc, out = _run(ops, "diagnose")
    assert rc == cli.EXIT_OK and "APEX DIAGNOSTICS" in out and SECRET not in out
    p = ops.gov.artifacts.path_for(ops.gov.manifests.load_active("APEX-V1").artifact_hash)
    p.write_text(p.read_text() + " ")
    assert _run(ops, "diagnose")[0] == cli.EXIT_FAIL


def test_group_scripts_accept_root_and_json_anywhere_and_are_real_entry_points(tmp_path):
    for name in ("apex_paper", "apex_research", "apex_governance", "apex_diagnose"):
        assert (ROOT / "scripts" / f"{name}.py").exists()
    env = {"PATH": "/usr/bin:/bin", "APEX_HOME": str(tmp_path / "home"), "PYTHONPATH": str(ROOT)}
    r = subprocess.run([sys.executable, str(ROOT / "scripts" / "apex_governance.py"), "validate", "--root", str(tmp_path / "home")], capture_output=True, text=True, env=env, timeout=120, cwd=ROOT)
    assert r.returncode == cli.EXIT_FAIL and "INVALID" in r.stdout
    r = subprocess.run([sys.executable, str(ROOT / "scripts" / "apex_diagnose.py"), "--json", "--root", str(tmp_path / "home")], capture_output=True, text=True, env=env, timeout=120, cwd=ROOT)
    assert json.loads(r.stdout)["overall"] in ("DEGRADED", "FAIL", "PASS")
    assert cli.main_for_group("governance", ["--root", str(tmp_path / "h2"), "validate"], out=lambda s: None) == cli.EXIT_FAIL

