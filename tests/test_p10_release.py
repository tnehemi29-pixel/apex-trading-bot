"""Release manifest, integrity, release-candidate criteria, reproducibility and the OPTIONS_RESEARCH boundary (Phase 10 sections 10, 34-35, 44, 46)."""

import dataclasses
import json
import shutil
from pathlib import Path

import pandas as pd
import pytest

from apex.ops import release as REL
from apex.ops.evidence import evidence_dir
from apex.ops.options_research import UNAVAILABLE, ResearchUnavailable, options_research_availability
from apex.ops.repo_state import RepoState
from apex.ops.simulation import scenario_market
from apex.research_lab.common import ExperimentStatus, ExperimentType, IntegrityError
from tests.lab_fixtures import supported_spec
from tests.ops_fixtures import COMMIT, clean_state
from tests.p10_fixtures import make_env, new_system, plan, run_sessions, stores

ROOT = Path(__file__).resolve().parents[1]
GOOD_REPORT = {"command": "pytest tests -q", "git_commit": COMMIT, "working_tree_clean": True, "passed": 1500, "failed": 0, "errors": 0, "skipped": 0, "returncode": 0,
               "summary": "1500 passed", "run_at": "x", "report_hash": "rep-hash-1"}


def _manifest(ops, report=GOOD_REPORT, version="apex-rc-test"):
    return REL.build_release_manifest(ops, version, report)


# ================================================================== manifest
def test_the_release_manifest_has_every_required_field(tmp_path):
    ops, _ = make_env(tmp_path, 2)
    rm = _manifest(ops)
    for f in ("release_version", "git_commit", "strategy_version", "model_version", "feature_version", "config_version", "schema_version", "paper_engine_version",
              "research_engine_version", "created_at"):
        assert getattr(rm, f), f
    assert (rm.release_version, rm.git_commit, rm.strategy_version, rm.model_version, rm.config_version) == ("apex-rc-test", COMMIT, "APEX-V1", "apex-v1-ensemble", "CFG-V1-BASELINE")
    assert rm.feature_version == "V1-NO-FEATURES" or rm.feature_version and rm.paper_engine_version.startswith("paper-engine/") and rm.research_engine_version.startswith("research-engine/")
    assert set(rm.schema_version) == {"session_schema_version", "reporting_schema", "activation_schema", "evidence_schema", "release_schema"}
    assert rm.release_hash == rm.compute_hash() and len(rm.release_hash) == 64 and rm.working_tree_clean and rm.active_manifest_hash and rm.artifact_hash and rm.config_hash


def test_the_release_hash_is_deterministic_and_covers_everything_but_the_creation_time(tmp_path):
    ops, _ = make_env(tmp_path, 2)
    a, b = _manifest(ops), _manifest(ops)
    assert a.created_at != b.created_at and a.release_hash == b.release_hash
    for field, new in (("git_commit", "f" * 40), ("model_version", "other"), ("config_hash", "0" * 64), ("paper_engine_version", "paper-engine/x/000"), ("test_report_hash", "zz"),
                       ("working_tree_clean", False), ("schema_version", {"release_schema": 2})):
        assert dataclasses.replace(a, **{field: new}).compute_hash() != a.release_hash, field


def test_a_saved_candidate_is_immutable_and_tamper_evident(tmp_path):
    ops, _ = make_env(tmp_path, 2)
    rm = _manifest(ops)
    p = REL.save_release(tmp_path / "home", rm)
    assert REL.load_release(p) == rm and REL.save_release(tmp_path / "home", rm) == p  # idempotent for the same content
    changed = dataclasses.replace(rm, git_commit="e" * 40)
    changed = dataclasses.replace(changed, release_hash=changed.compute_hash())
    with pytest.raises(IntegrityError, match="NEW release candidate"):
        REL.save_release(tmp_path / "home", changed)  # same version, different content: refused
    d = json.loads(p.read_text())
    d["model_version"] = "sneaky"
    p.write_text(json.dumps(d))
    with pytest.raises(IntegrityError, match="modified"):
        REL.load_release(p)


def test_the_manifest_cannot_be_built_from_an_unverified_active_manifest(tmp_path):
    ops, _ = make_env(tmp_path, 2, baseline=False)
    with pytest.raises(IntegrityError, match="does not verify"):
        _manifest(ops)


def test_engine_fingerprints_change_when_engine_source_changes(tmp_path):
    root = tmp_path / "src"
    (root / "apex" / "intraday").mkdir(parents=True)
    f = root / "apex" / "intraday" / "a.py"
    f.write_text("x = 1\n")
    a = REL.source_fingerprint(("apex/intraday/*.py",), root)
    assert REL.source_fingerprint(("apex/intraday/*.py",), root) == a
    f.write_text("x = 2\n")
    assert REL.source_fingerprint(("apex/intraday/*.py",), root) != a


# ================================================================== integrity
def _checks(ops, rm, report=GOOD_REPORT):
    return {n: (ok, d) for n, ok, d in REL.check_release_integrity(ops, rm, report)}


def test_a_consistent_release_passes_every_integrity_check(tmp_path):
    ops, _ = make_env(tmp_path, 2)
    checks = _checks(ops, _manifest(ops))
    assert all(ok for ok, _ in checks.values()), {k: v for k, v in checks.items() if not v[0]}
    assert {"git_commit", "working_tree_clean", "active_manifest_valid", "configuration_matches", "artifacts_verify", "schema_versions", "tests_ran_on_this_commit", "tests_passed"} <= set(checks)


def test_a_new_commit_or_a_dirty_tree_invalidates_the_candidate(tmp_path):
    ops, _ = make_env(tmp_path, 2)
    rm = _manifest(ops)
    ops.repo_state_provider = lambda: clean_state("b" * 40)
    assert not _checks(ops, rm)["git_commit"][0]
    ops.repo_state_provider = lambda: RepoState(COMMIT, False, "d" * 64, 2)
    c = _checks(ops, rm)
    assert not c["working_tree_clean"][0] and "not clean" in c["working_tree_clean"][1]


def test_a_changed_active_manifest_configuration_or_artifact_invalidates_the_candidate(tmp_path):
    ops, _ = make_env(tmp_path, 2)
    rm = _manifest(ops)
    from apex.research_lab.manifest import ActiveModelManifest
    m = ops.gov.manifests.load_active("APEX-V1")
    ops.gov.manifests.append_activation("ROLLBACK", ActiveModelManifest(**{**m.__dict__, "activated_at": "2031-01-01T00:00:00+00:00"}), m.model_version,
                                        {"approver": "n", "approval_reason": "r"}, "ACT-R")
    assert not _checks(ops, rm)["active_manifest_matches"][0]  # same home: even a re-activation with a new timestamp changes the manifest hash
    ops2, _ = make_env(tmp_path / "b", 2)
    rm2 = _manifest(ops2)
    p = ops2.gov.artifacts.path_for(rm2.artifact_hash)
    p.write_text(p.read_text() + " ")
    c = _checks(ops2, rm2)
    assert not c["artifacts_verify"][0] and not c["active_manifest_valid"][0]


def test_tests_must_have_run_on_this_exact_clean_commit_and_pass(tmp_path):
    ops, _ = make_env(tmp_path, 2)
    rm = _manifest(ops)
    for report, failing in ((None, "tests_ran_on_this_commit"), ({**GOOD_REPORT, "git_commit": "c" * 40}, "tests_ran_on_this_commit"),
                            ({**GOOD_REPORT, "working_tree_clean": False}, "tests_ran_on_this_commit"), ({**GOOD_REPORT, "failed": 2}, "tests_passed"),
                            ({**GOOD_REPORT, "errors": 1}, "tests_passed"), ({**GOOD_REPORT, "passed": 0}, "tests_passed"), ({**GOOD_REPORT, "report_hash": "other"}, "test_report_bound_to_release")):
        assert not _checks(ops, rm, report)[failing][0], failing


def test_the_test_runner_records_the_whole_suite_against_the_commit(tmp_path, monkeypatch):
    class R:
        stdout = "..\n1376 passed, 3 warnings in 70.0s\n"
        returncode = 0
    seen = {}
    monkeypatch.setattr(REL.subprocess, "run", lambda cmd, **k: seen.update(cmd=cmd) or R())
    monkeypatch.setattr(REL, "get_repo_state", lambda root: clean_state(COMMIT))
    rep = REL.run_test_suite(ROOT, tmp_path)
    assert seen["cmd"][-1] == "tests" and "-k" not in seen["cmd"] and rep["passed"] == 1376 and rep["failed"] == 0 and rep["git_commit"] == COMMIT
    assert REL.load_test_report(tmp_path)["report_hash"] == rep["report_hash"]


# ================================================================== criteria
@pytest.fixture(scope="module")
def ready(tmp_path_factory):
    home = tmp_path_factory.mktemp("home")
    dec = REL.evaluate_release(sessions=8, home=home, test_report=GOOD_REPORT, release_version="apex-rc-ready", repo_state_provider=lambda: clean_state(COMMIT))
    return dec, home


def test_all_gates_pass_and_the_release_is_ready(ready):
    dec, home = ready
    assert dec.status == "READY_FOR_CONTINUOUS_PAPER", dec.reasons
    names = {g.name for g in dec.gates}
    for n in ("active_manifest_valid", "startup_safety_gate", "configuration_consistent", "data_validation", "long_run_simulation", "accounting_reconciles", "performance_reconciles",
              "entries_and_exits_work", "provenance_complete", "restart_works", "recovery_converges", "risk_engine_works", "research_isolated", "base44_sync_or_safe_degrade",
              "final_safety_audit", "live_order_submission_false", "release_integrity.tests_passed"):
        assert n in names and next(g for g in dec.gates if g.name == n).ok, n
    assert len(dec.release_hash) == 64 and dec.reasons == []


def test_a_ready_release_is_written_once_and_verifies(ready):
    dec, home = ready
    p = REL.release_path(home, "apex-rc-ready")
    rm = REL.load_release(p)
    assert rm.release_hash == dec.release_hash and rm.git_commit == COMMIT and rm.test_report_hash == "rep-hash-1"


@pytest.mark.parametrize("what,kwargs,gate", [
    ("failing tests", {"test_report": {**GOOD_REPORT, "failed": 3}}, "release_integrity.tests_passed"),
    ("no test report", {"test_report": None}, "release_integrity.tests_ran_on_this_commit"),
])
def test_a_failing_gate_blocks_the_release_with_explicit_reasons(tmp_path, what, kwargs, gate):
    args = dict(sessions=3, test_report=GOOD_REPORT, repo_state_provider=lambda: clean_state(COMMIT))
    args.update(kwargs)
    dec = REL.evaluate_release(**args)
    assert dec.status == "RELEASE_BLOCKED" and any(r.startswith(gate) for r in dec.reasons), (what, dec.reasons)


def test_a_dirty_working_tree_blocks_the_release(tmp_path):
    dec = REL.evaluate_release(sessions=3, test_report=GOOD_REPORT, repo_state_provider=lambda: RepoState(COMMIT, False, "d" * 64, 4))
    assert dec.status == "RELEASE_BLOCKED" and any("not clean" in r or "baseline registration failed" in r for r in dec.reasons)


def test_a_broken_risk_engine_gate_or_safety_audit_blocks_the_release(monkeypatch):
    monkeypatch.setattr(REL, "_risk_engine_gate", lambda *a, **k: (False, "entries were opened while the risk engine was down"))
    dec = REL.evaluate_release(sessions=3, test_report=GOOD_REPORT, repo_state_provider=lambda: clean_state(COMMIT))
    assert dec.status == "RELEASE_BLOCKED" and any(r.startswith("risk_engine_works") for r in dec.reasons)
    monkeypatch.undo()
    monkeypatch.setattr(REL.SA, "live_order_paths", lambda root=ROOT: ["apex/x.py: references the LIVE Alpaca trading host"])
    dec = REL.evaluate_release(sessions=3, test_report=GOOD_REPORT, repo_state_provider=lambda: clean_state(COMMIT))
    assert dec.status == "RELEASE_BLOCKED" and any(r.startswith("final_safety_audit") for r in dec.reasons) and any(r.startswith("live_order_submission_false") for r in dec.reasons)


def test_the_release_decision_is_never_ready_on_green_tests_alone(tmp_path):
    dec = REL.evaluate_release(sessions=3, test_report=GOOD_REPORT, repo_state_provider=lambda: clean_state(COMMIT), release_version="x")
    failing = [g for g in dec.gates if not g.ok]
    assert (dec.status == "READY_FOR_CONTINUOUS_PAPER") == (not failing)  # the decision is exactly 'every gate passes'


# ================================================================== reproducibility (44)
def _run(tmp_path, name):
    ops, _ = make_env(tmp_path / name, 12)
    market = scenario_market(12)
    system = new_system(ops, market)
    reports = run_sessions(system, market, 12)
    return ops, market, reports


def test_a_rerun_from_the_same_inputs_reproduces_signals_orders_fills_positions_pnl_metrics_and_attribution(tmp_path):
    a_ops, market, a_reports = _run(tmp_path, "a")
    b_ops, _, b_reports = _run(tmp_path, "b")
    assert all(r.ok for r in a_reports + b_reports)
    for name in ("paper_orders.csv", "paper_fills.csv", "trade_ledger.csv", "closed_trades.csv", "portfolio_states.csv", "position_snapshots.csv", "portfolio_events.csv"):
        x, y = stores(a_ops, name), stores(b_ops, name)
        x, y = x.drop(columns=["created_at"], errors="ignore"), y.drop(columns=["created_at"], errors="ignore")  # created_at is the wall-clock row stamp (documented non-deterministic)
        num = x.select_dtypes("number").columns
        assert x.shape == y.shape and x.drop(columns=num).equals(y.drop(columns=num)), name  # every non-numeric column identical...
        assert (x[num].to_numpy() == pytest.approx(y[num].to_numpy(), abs=1e-9, nan_ok=True)), name  # ...and numbers agree to 1e-9 (in practice exactly)
    ra, rb = a_reports[-1].close.performance, b_reports[-1].close.performance
    assert {k: v.value for k, v in ra.metrics.items()} == pytest.approx({k: v.value for k, v in rb.metrics.items() if v.value is not None} | {k: None for k, v in ra.metrics.items() if v.value is None})
    for dim in ("asset", "strategy", "regime", "asset_class"):
        assert [(r.group, round(r.net_pnl, 9)) for r in ra.attribution[dim].rows] == [(r.group, round(r.net_pnl, 9)) for r in rb.attribution[dim].rows]
    for s_a, s_b in zip(a_reports, b_reports):
        sa, sb = s_a.close.accounting, s_b.close.accounting
        assert (sa.ending_equity_ledger, sa.fees, sa.slippage) == (sb.ending_equity_ledger, sb.fees, sb.slippage)
    for i in (2, 6, 11):
        da, db = evidence_dir(a_ops, a_reports[i].session_id), evidence_dir(b_ops, b_reports[i].session_id)
        for f in ("trades.csv", "fills.csv", "closed_trades.csv", "orders.csv", "signals.jsonl", "accounting.json", "performance_metrics.json", "attribution.json", "positions.csv"):
            assert (da / f).read_bytes() == (db / f).read_bytes(), (i, f)  # the evidence files are bit-identical


def test_the_nondeterministic_components_are_exactly_the_documented_ones(tmp_path):
    a_ops, _, a_reports = _run(tmp_path, "a")
    b_ops, _, b_reports = _run(tmp_path, "b")
    da, db = evidence_dir(a_ops, a_reports[5].session_id), evidence_dir(b_ops, b_reports[5].session_id)
    differing = sorted(f.name for f in da.iterdir() if f.name != "MANIFEST.json" and (da / f.name).read_bytes() != (db / f.name).read_bytes())
    # wall-clock latency metrics and the wall-clock stamped health/availability snapshot; nothing that describes a decision or a number
    assert set(differing) <= {"operational_metrics.json", "system_health.json", "session_manifest.json", "configuration.json", "daily_report.md", "daily_report.json", "risk_events.json"}, differing  # (risk_events embeds portfolio_events.created_at, the wall-clock row stamp)
    assert "trades.csv" not in differing and "fills.csv" not in differing and "accounting.json" not in differing


def test_a_different_seed_produces_a_different_run(tmp_path):
    a_ops, _, _ = _run(tmp_path, "a")
    ops = make_env(tmp_path / "c", 4, seed=7)[0]
    m = scenario_market(4, seed=7)
    run_sessions(new_system(ops, m), m, 4)
    assert not stores(a_ops, "portfolio_states.csv")["equity"].head(20).equals(stores(ops, "portfolio_states.csv")["equity"].head(20))  # the equality above is not vacuous


# ================================================================== options research (10)
def test_options_research_is_reported_unavailable_with_reasons():
    a = options_research_availability(ROOT, {})
    assert a.status == UNAVAILABLE == "UNAVAILABLE" and len(a.reasons) >= 2
    assert any("CURRENT chain" in r for r in a.reasons) and any("no historical option-chain dataset" in r for r in a.reasons)
    assert {"historical option chain ingestion", "liquidity filtering", "contract selection", "cost modeling", "expiration handling", "Greeks", "implied volatility",
            "bid/ask spread", "open interest", "volume"} == set(a.capabilities_required)


def test_a_directory_of_files_is_not_mistaken_for_a_verified_historical_source(tmp_path):
    (tmp_path / "data" / "options_history").mkdir(parents=True)
    (tmp_path / "data" / "options_history" / "spy.csv").write_text("as_of,strike\n2024-01-02,500\n")
    a = options_research_availability(tmp_path, {})
    assert a.status == UNAVAILABLE and any("no ingestion / point-in-time verification" in r for r in a.reasons)
    b = options_research_availability(tmp_path / "none", {"APEX_HISTORICAL_OPTIONS_DIR": str(tmp_path / "data" / "options_history")})
    assert b.status == UNAVAILABLE


def test_an_options_research_experiment_fails_closed_with_the_explicit_unavailable_code(tmp_path):
    ops, market = make_env(tmp_path, 2)
    from tests.ops_lab import make_runner
    runner = make_runner(ops)
    from apex.ops import options_research
    options_research.install(runner)
    spec = dataclasses.replace(supported_spec(), experiment_type=ExperimentType.OPTIONS_RESEARCH)
    exp = ops.gov.experiments.preregister(spec, "tester")
    out = runner.run(exp.experiment_id)
    assert out.status == ExperimentStatus.FAILED and out.failure["code"] == "UNAVAILABLE" and "OPTIONS_RESEARCH is UNAVAILABLE" in out.failure["message"]
    assert issubclass(ResearchUnavailable, Exception) and not list((tmp_path / "apex_home").rglob("*option_chain*"))  # no synthetic chain was produced


def test_the_research_worker_service_installs_the_unavailable_handler(tmp_path):
    ops, market = make_env(tmp_path, 2)
    from tests.ops_lab import make_service
    svc, queue, runner = make_service(ops)
    assert type(runner.handlers[ExperimentType.OPTIONS_RESEARCH]).__name__ == "UnavailableOptionsHandler"


def test_the_v1_paper_system_has_no_options_entry_path(tmp_path):
    ops, market = make_env(tmp_path, 8)
    run_sessions(new_system(ops, market), market, 8)
    assert set(stores(ops, "trade_ledger.csv")["asset_class"]) == {"ETF"} and set(stores(ops, "paper_orders.csv")["asset_class"]) == {"ETF"}  # no options signal source exists


_ = (shutil, pd, plan)


# ================================================================== CLI
def test_cli_soak_and_release_verify(ready, tmp_path):
    import json as _json
    from apex.ops import cli
    from apex.ops.context import OpsContext
    from tests.ops_fixtures import make_ops, register_baseline
    ops = make_ops(tmp_path)
    register_baseline(ops)
    lines: list[str] = []
    assert cli.main(["paper", "soak", "--sessions", "3"], ops=ops, out=lines.append) == cli.EXIT_OK
    d = _json.loads("\n".join(lines))
    assert d["ok"] and d["sessions"] == 3 and d["counts"]["cycles"] == 3 * 13 and d["metrics"]["error_rate"] == 0.0 and d["problems"] == []
    dec, home = ready
    deploy = OpsContext.open(home, repo_state_provider=lambda: clean_state(COMMIT))
    # the deployment home has no baseline registered, so the candidate (built from the reference home) does not match it: release-verify must say so
    lines.clear()
    assert cli.main(["--root", str(home), "governance", "release-verify", "apex-rc-ready"], ops=deploy, out=lines.append) == cli.EXIT_FAIL
    assert any("INVALIDATED" in l for l in lines) and any("[FAIL] active_manifest_valid" in l for l in lines)
    lines.clear()
    assert cli.main(["--root", str(home), "governance", "release-verify", "no-such"], ops=deploy, out=lines.append) == cli.EXIT_FAIL and lines[0].startswith("RELEASE INVALID")


def test_progress_output_shows_failure_text_only_for_failing_gates():
    lines: list[str] = []
    dec = REL.evaluate_release(sessions=3, test_report={**GOOD_REPORT, "failed": 1}, repo_state_provider=lambda: clean_state(COMMIT), progress=lines.append)
    passing = [l for l in lines if l.startswith("PASS")]
    failing = [l for l in lines if l.startswith("FAIL")]
    assert passing and failing and all(len(l.split("  ")) <= 2 or l.split("  ")[1] for l in passing)
    assert all("not clean" not in l and "does not match" not in l and "differs" not in l for l in passing)  # no leftover failure wording on a PASS line
    assert any("release_integrity.tests_passed" in l for l in failing) and dec.status == "RELEASE_BLOCKED"


def test_a_candidate_verifies_in_another_home_once_the_same_baseline_is_registered_there(tmp_path):
    """Deployment: the candidate is built in a reference home; a deployment home has its own activation time, so only the PORTABLE identity is compared there."""
    ref, _ = make_env(tmp_path / "ref", 2)
    rm = _manifest(ref)
    from tests.ops_fixtures import TickClock, make_ops, register_baseline
    deploy = make_ops(tmp_path / "deploy", clock=TickClock("2024-07-01 09:00:00"))  # a later wall clock: the activation time (part of the manifest hash) differs
    assert not _checks(deploy, rm)["active_manifest_valid"][0]  # nothing registered yet: not deployable
    register_baseline(deploy)
    assert deploy.gov.manifests.load_active("APEX-V1").manifest_hash() != rm.active_manifest_hash  # different activated_at -> different manifest hash...
    c = _checks(deploy, rm)
    assert all(ok for ok, _ in c.values()), {k: v for k, v in c.items() if not v[0]}  # ...but the SAME artifact / model / config / feature identity verifies
    other, _ = make_env(tmp_path / "other", 2)
    changed = dataclasses.replace(rm, artifact_hash="0" * 64)
    assert not _checks(other, dataclasses.replace(changed, release_hash=changed.compute_hash()))["active_manifest_matches"][0]
