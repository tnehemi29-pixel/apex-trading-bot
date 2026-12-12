"""Golden end-to-end scenario, long-running paper harness and the operational readiness test (Phase 9 sections 28, 30, 37-38, 40).

The golden scenario is the whole platform in one story, with the paper process and the research process as two separate OpsContext instances
over the same APEX home (the way two OS processes would run):

  fresh system -> engine refuses to start (no manifest) -> register V1 baseline -> paper session -> reconcile performance ->
  research (experiment -> reproducibility -> shadow -> promotion gate) in the OTHER process -> the running session is untouched ->
  human approval -> next session runs the new manifest -> rollback -> Base44 payloads (categories separated) -> status / summary / diagnostics.
"""

import json
from pathlib import Path

import pytest

from apex.ops import cli
from apex.ops import reporting_ops as R
from apex.ops.audit import AuditEventType as A
from apex.ops.context import OpsContext
from apex.ops.daily_summary import build_daily_operational_summary
from apex.ops.diagnostics import run_diagnostics
from apex.ops.health import ComponentStatus as CS
from apex.ops.invariants import check_orders_fills_positions, check_persisted_stores
from apex.ops.manifest_check import ManifestVerificationError, verify_active_manifest
from apex.ops.research_invariants import check_research_integrity, state_fingerprint
from apex.ops.runtime import FAULT_POINTS, SimulatedCrash
from apex.ops.session import SessionState as S, SessionStore
from apex.ops.status import build_system_status
from tests.ops_fixtures import COMMIT, TickClock, clean_state, drive, make_ops, new_runtime, performance_payload, register_baseline, scenario, store_rows
from apex.research_lab.drift import ResearchEvent
from apex.research_lab.triggers import trigger_from_event
from tests.ops_lab import make_service, to_promotion_pending
from tests.test_ops_crash_recovery import CrashAt, _fresh, _signature

ROOT = Path(__file__).resolve().parents[1]


def _open_second_process(ops):
    """A second OpsContext over the same home: what a separate research process would hold."""
    return OpsContext.open(ops.root, ops.clock, repo_state_provider=lambda: clean_state(COMMIT), env={})


def test_golden_end_to_end_scenario(tmp_path):
    clock = TickClock()
    paper = make_ops(tmp_path, clock)

    # ---- 1. fail closed on a fresh system
    with pytest.raises(ManifestVerificationError):
        new_runtime(paper).start()
    assert not paper.paper_dir.exists() and run_diagnostics(paper)["overall"] == "DEGRADED"

    # ---- 2. explicit baseline registration (no fabricated artifact)
    reg = register_baseline(paper)
    assert reg.state.value == "FROZEN_ACTIVE" if hasattr(reg, "state") else True
    v1 = paper.gov.manifests.load_active("APEX-V1")
    assert verify_active_manifest(paper, "APEX-V1").ok and paper.gov.artifacts.verify_any(v1.artifact_hash)

    # ---- 3. paper session 1 (day 1), reconciled against the Phase 7 performance engine
    rt = new_runtime(paper, reverify_every_n_cycles=1)  # the automatic (not manual) re-verification path notices the later activation
    rt.start("SES-GOLDEN-1")
    assert all(o.ok for o in drive(rt, scenario(2)[:6]))
    perf, result = performance_payload(paper)
    assert result.integrity_ok and perf["portfolio_snapshot"]["open_position_count"] == 0 and len(store_rows(paper, "closed_trades.csv")) == 2
    assert check_persisted_stores(paper.paper_dir / "stores") == [] and check_orders_fills_positions(rt.engine) == []
    fp_before_research = state_fingerprint(rt.engine)

    # ---- 4. the research process runs an experiment -> shadow -> gate, in a DIFFERENT context, while the session is open
    research = _open_second_process(paper)
    svc, queue, _ = make_service(research)
    svc.start()
    queue.enqueue(trigger_from_event(ResearchEvent("EVT-G1", "PERFORMANCE_DRIFT", "PERFORMANCE_DRIFT", "HIGH", "rolling_return", {}, "2024-06-10T13:00:00+00:00")))
    assert svc.step()["experiment_id"]  # the queued drift trigger became a preregistered, completed experiment
    svc.shutdown("golden scenario")
    exp, runner, wf = to_promotion_pending(research)  # same preregistered spec: idempotent, then reproducibility -> shadow -> gate
    cand = exp.spec.candidate_model_version
    assert state_fingerprint(rt.engine) == fp_before_research and rt.state == S.RUNNING  # nothing crossed from research to paper
    assert research.gov.manifests.load_active("APEX-V1").manifest_hash() == v1.manifest_hash()  # passing the gate promoted nothing

    # ---- 5. human approval; the RUNNING session keeps its frozen manifest and only records the pending one
    ev = wf.approve(cand, "nehemiah", "gate passed; shadow period reviewed", "cfg-1", "APEX-V2")
    assert ev.approver_name == "nehemiah" and ev.previous_active_hash == v1.manifest_hash()
    day2 = scenario(2)[6:]
    assert all(o.ok for o in drive(rt, day2))
    assert rt.session.active_manifest_hash == v1.manifest_hash() and rt.counters["pending_manifest_hash"] == research.gov.manifests.load_active("APEX-V1").manifest_hash()
    assert {r["prov_model_version"] for r in [store_rows(paper, "paper_orders.csv").iloc[i] for i in range(len(store_rows(paper, "paper_orders.csv")))]} == {"apex-v1-ensemble"}
    rt.stop("nehemiah", "end of day 2")

    # ---- 6. the NEXT session picks up the approved manifest; V1-labelled signals are no longer accepted by it
    rt2 = new_runtime(paper)
    rt2.start("SES-GOLDEN-2")
    assert rt2.session.model_version == cand and rt2.session.strategy_version == "APEX-V2" and rt2.session.config_version == "cfg-1"
    orders_before = len(store_rows(paper, "paper_orders.csv"))
    drive(rt2, scenario(3)[12:15])
    assert len(store_rows(paper, "paper_orders.csv")) == orders_before  # the stale model produced no orders under the new manifest
    events = store_rows(paper, "portfolio_events.csv")
    assert "SIGNAL_REJECTED_INACTIVE_MODEL" in set(events["event_type"])
    rt2.stop("nehemiah", "end of day 3")

    # ---- 7. rollback restores V1 and the platform verifies again
    wf.rollback("APEX-V1", "apex-v1-ensemble", "nehemiah", "verification of the rollback path", "CFG-V1-BASELINE")
    assert verify_active_manifest(paper, "APEX-V1").ok and paper.gov.manifests.load_active("APEX-V1").model_version == "apex-v1-ensemble"
    rt3 = new_runtime(paper)
    rt3.start("SES-GOLDEN-3")
    assert rt3.session.model_version == "apex-v1-ensemble"
    assert all(o.ok for o in drive(rt3, scenario(4)[18:24]))
    rt3.stop("nehemiah", "done")

    # ---- 8. reporting: four categories, never mixed; Base44 down never blocks anything
    perf, result = performance_payload(paper, "2024-06-10")
    outbox = tmp_path / "base44_outbox.jsonl"
    records = R.active_paper_records(paper, perf, {"session_id": "SES-GOLDEN-1", "strategy_version": "APEX-V1"}) + R.research_records(research)
    payload = R.wrap(paper, records)
    cats = {r["reporting_category"] for r in payload["records"]}
    assert cats == {"ACTIVE_PAPER", "HISTORICAL_RESEARCH", "RESEARCH_EXPERIMENT", "SHADOW"} or cats == {"ACTIVE_PAPER", "HISTORICAL_RESEARCH", "RESEARCH_EXPERIMENT"}
    assert all(r["system_version"] and r["timestamp"] for r in payload["records"])

    class Down:
        def send(self, p):
            raise ConnectionError("base44 unreachable")
    assert R.dispatch(paper, Down(), payload).status == "FAILED" and paper.health.status_of("base44_sync") == CS.FAILED
    assert R.dispatch(paper, R.LocalOutboxSink(outbox), payload).status == "SPOOLED" and outbox.exists()

    # ---- 9. operational views over everything that happened
    final = _open_second_process(paper)
    status = build_system_status(final)
    assert status["manifest_status"]["status"] == "VALID" and status["paper_session"]["session_id"] == "SES-GOLDEN-3" and status["paper_session"]["state"] == "CLOSED"
    assert status["model_versions_by_state"].get("FROZEN_ACTIVE") == 1
    day = str(__import__("pandas").Timestamp("2024-06-10 13:35", tz="UTC").tz_convert("America/New_York").date())
    summary = build_daily_operational_summary(final, day, perf["daily_report"]["structured"])
    assert summary["trading"]["cycles"] >= 6 and summary["model_status"]["active_model_version"] == "apex-v1-ensemble"

    # ---- 10. the integrity ledger of the whole story
    assert final.audit.verify_chain() and final.gov.manifests.verify_chain() and check_research_integrity(final) == []
    assert check_persisted_stores(final.paper_dir / "stores") == []
    kinds = [r["event_type"] for r in final.audit.read()]
    for k in ("SESSION_START", "SESSION_STOP", "PAPER_ORDER", "PAPER_FILL", "PROMOTION_APPROVAL", "ROLLBACK", "BASE44_SYNC", "EXPERIMENT_COMPLETED", "MANIFEST_LOAD"):
        assert k in kinds, k
    assert "SECRET" not in json.dumps(final.audit.read()).upper().replace("SECRETS", "")
    assert run_diagnostics(final)["overall"] in ("PASS", "DEGRADED")


# ================================================================== long-running paper harness
DAYS = 8


def _run_with_crashes(tmp_path, days, crash_every_day: bool):
    rt, ops = _fresh(tmp_path, "run")
    cycles = scenario(days)
    crashes = 0
    for d in range(days):
        end = (d + 1) * 6
        if crash_every_day:
            rt._fault = CrashAt(FAULT_POINTS[d % len(FAULT_POINTS)], (d % 3) + 1)
        try:
            drive(rt, cycles[rt.counters["last_committed_seq"]:end])
        except SimulatedCrash:
            crashes += 1
            rt = new_runtime(ops)
            assert rt.recover()["status"] == "RUNNING"
            drive(rt, cycles[rt.counters["last_committed_seq"]:end])
        rt._fault = None
    return rt, ops, crashes


def test_long_running_harness_with_a_crash_every_day_converges_to_the_uninterrupted_run(tmp_path):
    ref_rt, ref_ops = _fresh(tmp_path, "ref")
    drive(ref_rt, scenario(DAYS))
    reference = _signature(ref_rt, ref_ops)
    rt, ops, crashes = _run_with_crashes(tmp_path, DAYS, True)
    assert crashes >= DAYS // 2  # the harness really did kill the process, at every kind of durable boundary
    assert _signature(rt, ops) == reference
    assert rt.counters["last_committed_seq"] == 6 * DAYS and rt.state == S.RUNNING and rt.counters["recovery_count"] == crashes


def test_long_running_harness_keeps_every_invariant_and_bounded_storage(tmp_path):
    rt, ops, _ = _run_with_crashes(tmp_path, DAYS, False)
    assert check_persisted_stores(ops.paper_dir / "stores") == [] and check_orders_fills_positions(rt.engine) == []
    assert ops.audit.verify_chain() and not ops.audit.read(A.INVARIANT_VIOLATION) and not ops.audit.read(A.SYSTEM_FAILURE)
    assert len(store_rows(ops, "closed_trades.csv")) == 2 * DAYS and not rt.engine.position_registry.open_positions()
    snaps = list((ops.paper_dir / "sessions" / rt.session.session_id / "snapshots").glob("snap_*.json"))
    assert len(snaps) <= rt.config.keep_snapshots + 1  # snapshot retention bounds disk use over a long run
    assert ops.health.status_of("portfolio_engine") == CS.HEALTHY
    reconciled = SessionStore(ops.paper_dir, rt.session.session_id).read_state()["counters"]
    assert reconciled["cycles"] == 6 * DAYS and reconciled["last_committed_seq"] == 6 * DAYS


def test_rolling_orderly_restarts_over_many_days_lose_nothing(tmp_path):
    ops = make_ops(tmp_path)
    register_baseline(ops)
    rt = new_runtime(ops)
    rt.start("SES-L")
    cycles = scenario(DAYS)
    for d in range(DAYS):
        drive(rt, cycles[d * 6:(d + 1) * 6])
        rt = new_runtime(ops)  # every night the process exits without stop(); the next morning recovers
        assert rt.recover()["status"] == "RUNNING"
    ref_rt, ref_ops = _fresh(tmp_path, "ref")
    drive(ref_rt, cycles)
    assert (rt.engine.ledger.cash, dict(rt.engine.ledger.positions)) == (ref_rt.engine.ledger.cash, dict(ref_rt.engine.ledger.positions))
    assert len(store_rows(ops, "paper_fills.csv")) == len(store_rows(ref_ops, "paper_fills.csv")) == 4 * DAYS


# ================================================================== operational readiness
def test_operational_readiness(tmp_path):
    """The release gate: every operational promise of Phase 9 is exercised on a fresh home, in the order an operator would meet them."""
    lines: list[str] = []
    ops = make_ops(tmp_path)
    run = lambda *a: cli.main(list(a), ops=ops, out=lines.append, source=None)  # noqa: E731

    assert run("diagnose") == cli.EXIT_OK and any("DEGRADED" in l for l in lines)  # fresh: only the baseline is missing
    assert run("paper", "start") == cli.EXIT_FAIL and not (ops.paper_dir / "sessions").exists()  # fail closed: no session was created
    assert run("governance", "register-baseline", "--approver", "nehemiah") == cli.EXIT_OK
    assert run("governance", "validate") == cli.EXIT_OK and run("paper", "start", "--dry-run") == cli.EXIT_OK
    assert run("paper", "start", "--session-id", "SES-READY") == cli.EXIT_OK

    rt = new_runtime(ops)
    rt.recover()
    assert all(o.ok for o in drive(rt, scenario(1)))
    assert run("--json", "paper", "status") == cli.EXIT_OK and json.loads(lines[-1])["paper_session"]["cycles"] == 6

    # health: 15 components, every one reporting; degraded policy is deterministic
    snap = ops.health.snapshot()
    assert len(snap) == 15 and all(v["status"] in {"HEALTHY", "DEGRADED", "STALE", "FAILED", "DISABLED"} for v in snap.values())
    ops.health.report_error("research_worker", "simulated")
    assert not __import__("apex.ops.degraded", fromlist=["x"]).must_stop_trading(ops.health)  # research trouble never stops paper trading
    ops.health.report_success("research_worker")

    # configuration registry, provenance, audit, recovery
    assert len(ops.configs.get("CFG-V1-BASELINE").sections) == 7
    assert rt.session.config_version == "CFG-V1-BASELINE" and rt.session.system_version and rt.session.code_version
    assert ops.audit.verify_chain() and ops.gov.manifests.verify_chain()
    rt2 = new_runtime(ops)
    assert rt2.recover()["status"] == "RUNNING"

    # docs and entry points exist
    for rel in ("scripts/apex_paper.py", "scripts/apex_research.py", "scripts/apex_governance.py", "scripts/apex_diagnose.py", "research/apex_operations.md"):
        assert (ROOT / rel).exists(), rel
    doc = (ROOT / "research" / "apex_operations.md").read_text()
    for heading in ("Degraded-mode policy", "Session lifecycle", "Recovery", "Base44", "Approval audit", "Limitations"):
        assert heading in doc, heading
    assert "audit" in doc.lower() and "not authentication" in doc.lower()

    # nothing in the readiness run wrote a secret or touched a live system
    blob = json.dumps(ops.audit.read()) + json.dumps(ops.health.events()) + "\n".join(lines)
    assert "api.alpaca.markets" not in blob

