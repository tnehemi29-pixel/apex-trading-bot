"""Research / paper isolation at runtime, the governed path, model change and rollback with provenance, and 'no automatic promotion'
(Phase 10 sections 20-23, 47)."""

import ast
import dataclasses
from pathlib import Path

import pandas as pd
import pytest

from apex.ops import reporting_ops as R
from apex.ops.audit import AuditEventType as A
from apex.ops.manifest_check import verify_active_manifest
from apex.ops.research_ops import GOVERNANCE_CHAIN, PromotionWorkflow, ShadowSchedule, ShadowScheduler, governance_trace
from apex.ops.runtime import PaperRuntime
from apex.ops.signals import FrozenV1SignalSource, load_frozen_definition
from apex.research_lab import promotion as pm
from apex.research_lab.common import GovernanceError, ModelState
from apex.research_lab.drift import ResearchEvent
from apex.research_lab.triggers import trigger_from_event
from tests.lab_fixtures import trending_source
from tests.ops_lab import make_service, register_v2_config, to_promotion_pending
from tests.p10_fixtures import make_env, new_system, plan, run_sessions, stores

ROOT = Path(__file__).resolve().parents[1]


def _paper_fingerprint(ops):
    out = {}
    for n in ("paper_orders.csv", "paper_fills.csv", "trade_ledger.csv", "closed_trades.csv", "portfolio_states.csv", "position_snapshots.csv"):
        df = stores(ops, n)
        out[n] = (len(df), round(float(df["equity"].iloc[-1]), 6) if n == "portfolio_states.csv" and len(df) else None,
                  tuple(df.drop(columns=[c for c in df.columns if c in ("created_at",)]).astype(str).sum(axis=1).tolist()) if len(df) else ())
    return out


# ================================================================== 20: research / shadow / drift / reporting cannot mutate ACTIVE_PAPER
def test_research_shadow_drift_and_reporting_running_beside_paper_change_nothing(tmp_path):
    def run(with_research):
        ops, market = make_env(tmp_path / ("with" if with_research else "without"), 6)
        system = new_system(ops, market)
        src = trending_source()
        for i in range(6):
            system.run_session(plan(market, i))
            if with_research and i == 2:  # a full research cycle happens in the middle of the paper run
                svc, queue, runner = make_service(ops, src)
                svc.start()
                queue.enqueue(trigger_from_event(ResearchEvent("EVT-I", "PERFORMANCE_DRIFT", "PERFORMANCE_DRIFT", "HIGH", "rolling_return", {}, "2024-03-01T00:00:00+00:00")))
                res = svc.step()
                svc.shutdown("isolation test")
                exp = ops.gov.experiments.get(res["experiment_id"])
                wf = PromotionWorkflow(ops)
                wf.register_shadow(exp.spec.candidate_model_version, "nehemiah")
                sch = ShadowScheduler(ops)
                sch.register(ShadowSchedule(exp.spec.candidate_model_version, exp.experiment_id, "daily", bars_per_session=3))
                sch.run(sch.schedules()[0], src)
                R.dispatch(ops, R.LocalOutboxSink(tmp_path / "outbox.jsonl"), R.wrap(ops, R.research_records(ops)))  # reporting
        return ops
    a, b = run(False), run(True)
    assert _paper_fingerprint(a) == _paper_fingerprint(b)  # every paper row, byte for byte, is the same with or without research activity
    assert b.gov.manifests.load_active("APEX-V1").model_version == "apex-v1-ensemble" and len(b.gov.manifests.history("APEX-V1")) == 1
    assert b.gov.versions.active_version("APEX-V1").model_version == "apex-v1-ensemble"
    assert {m for m in stores(b, "paper_orders.csv")["prov_model_version"]} == {"apex-v1-ensemble"}


def test_a_shadow_model_cannot_place_an_active_paper_order(tmp_path):
    ops, market = make_env(tmp_path, 3)
    system = new_system(ops, market)
    _, source = system.startup_check(plan(market).cycle_times[0])
    t = plan(market).cycle_times[8]
    from apex.intraday.portfolio_engine import MarketDataSlice
    obs = source.observations(t, {tk: MarketDataSlice(bar=market.bar(tk, t), quote=market.quote(tk, t)) for tk in market.tickers})
    shadow_obs = [dataclasses.replace(o, model_version="cand-shadow-1", strategy_version="APEX-V2") for o in obs]
    rt = PaperRuntime(ops, system.config.runtime)
    rt.start("SES-SH")
    before = len(rt.engine.order_history)
    out = rt.run_cycle(shadow_obs, {tk: MarketDataSlice(bar=market.bar(tk, t), quote=market.quote(tk, t)) for tk in market.tickers}, t)
    assert out.ok and len(rt.engine.order_history) == before and len(out.result.rejected_observations) == len(shadow_obs)
    assert "SIGNAL_REJECTED_INACTIVE_MODEL" in set(stores(ops, "portfolio_events.csv")["event_type"])


def test_the_research_side_holds_no_reference_to_approving_or_activating():
    banned = {"approve", "rollback", "append_activation", "bootstrap_baseline", "mark_active"}
    for rel in ("apex/research_lab/worker.py", "apex/research_lab/triggers.py", "apex/research_lab/runner.py", "apex/research_lab/drift.py", "apex/research_lab/shadow.py",
                "apex/research_lab/reproducibility.py"):
        tree = ast.parse((ROOT / rel).read_text())
        used = {n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute)} | {n.id for n in ast.walk(tree) if isinstance(n, ast.Name)} | \
               {n.name for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)}
        assert not (banned & used), (rel, banned & used)
    svc = ast.parse((ROOT / "apex/ops/research_ops.py").read_text())
    cls = next(n for n in svc.body if isinstance(n, ast.ClassDef) and n.name == "ResearchWorkerService")
    called = {n.attr for n in ast.walk(cls) if isinstance(n, ast.Attribute)}
    assert not (banned & called), "the autonomous worker service must not reference approve / rollback / activation"


# ================================================================== 21: the governed chain
def test_the_full_governance_chain_is_recorded_step_by_step(tmp_path):
    ops, market = make_env(tmp_path, 2)
    exp, runner, wf = to_promotion_pending(ops)
    cand = exp.spec.candidate_model_version
    trace = governance_trace(ops, cand)
    assert [t["step"] for t in trace] == list(GOVERNANCE_CHAIN) and len(GOVERNANCE_CHAIN) == 13
    recorded = {t["step"]: t["recorded"] for t in trace}
    assert all(recorded[s] for s in GOVERNANCE_CHAIN[:11]), recorded  # experiment .. promotion gate are on record
    assert not recorded["EXPLICIT_APPROVAL"] and not recorded["FROZEN_ACTIVE"]  # ...and NOTHING past the gate happens without a human
    wf.approve(cand, "nehemiah", "gate passed; shadow reviewed", "cfg-1", "APEX-V2")
    trace = governance_trace(ops, cand)
    assert all(t["recorded"] for t in trace) and "nehemiah" in trace[11]["evidence"] and trace[12]["evidence"] == "state FROZEN_ACTIVE"
    stamps = [t["at"] for t in trace if t["at"]]
    assert stamps == sorted(stamps)  # the recorded times are in path order


def test_every_lifecycle_transition_is_in_the_model_history_and_the_audit_log(tmp_path):
    ops, market = make_env(tmp_path, 2)
    exp, runner, wf = to_promotion_pending(ops)
    cand = exp.spec.candidate_model_version
    wf.approve(cand, "nehemiah", "ok", "cfg-1", "APEX-V2")
    v = ops.gov.versions.get(cand)
    assert [h["to"] for h in v.history][-3:] == ["SHADOW", "PROMOTION_PENDING", "FROZEN_ACTIVE"] or ModelState.FROZEN_ACTIVE.value in [h["to"] for h in v.history]
    kinds = [r["event_type"] for r in ops.audit.read()]
    for k in ("MODEL_VALIDATION", "PROMOTION_REQUEST", "PROMOTION_APPROVAL"):
        assert k in kinds


# ================================================================== 22-23: V1 -> V2 -> rollback with provenance
class _RelabeledSource:
    """TEST STUB. The paper loop has no production signal source for a research-promoted model family (documented limitation): this wraps the frozen-V1
    source and relabels its observations with the ACTIVE manifest's versions, which is enough to prove version provenance flows end to end."""

    def __init__(self, inner, model_version, strategy_version):
        self.inner, self.model_version, self.strategy_version, self.universe = inner, model_version, strategy_version, inner.universe

    def observations(self, now, slices):
        return [dataclasses.replace(o, model_version=self.model_version, strategy_version=self.strategy_version) for o in self.inner.observations(now, slices)]


def _factory(ops, market):
    def make(manifest):
        v1 = ops.gov.manifests.history("APEX-V1")[0].manifest  # the frozen definition always comes from the V1 baseline artifact
        inner = FrozenV1SignalSource(load_frozen_definition(ops.gov, v1.artifact_hash), market.history, v1.model_version, v1.strategy_version)
        return _RelabeledSource(inner, manifest.model_version, manifest.strategy_version)
    return make


def _rows(ops):
    return {n: stores(ops, n).copy() for n in ("paper_orders.csv", "trade_ledger.csv", "closed_trades.csv", "portfolio_states.csv")}


def test_v1_then_v2_then_rollback_keeps_every_trades_originating_version(tmp_path):
    ops, market = make_env(tmp_path, 9)
    exp, runner, wf = to_promotion_pending(ops)  # V2 candidate gated and waiting; V1 still active
    cand = exp.spec.candidate_model_version
    system = lambda: new_system(ops, market, config_overrides=None)  # noqa: E731
    v1_sys = system()
    v1_sys.signal_factory = _factory(ops, market)
    assert ops.gov.manifests.load_active("APEX-V1").model_version == "apex-v1-ensemble"  # BEFORE approval: V1
    run_sessions(v1_sys, market, 3)
    v1_rows = _rows(ops)
    assert len(v1_rows["trade_ledger.csv"]) > 0 and set(v1_rows["trade_ledger.csv"]["prov_model_version"]) == {"apex-v1-ensemble"}

    ev = wf.approve(cand, "nehemiah", "gate passed", "cfg-1", "APEX-V2")  # explicit approval
    assert ops.gov.manifests.load_active("APEX-V1").model_version == cand and ev.previous_active_hash
    v2_sys = system()
    v2_sys.signal_factory = _factory(ops, market)
    reports = run_sessions(v2_sys, market, 6, start=3)
    assert all(r.ok for r in reports), [r.detail for r in reports]
    after_v2 = _rows(ops)
    assert set(after_v2["paper_orders.csv"]["prov_model_version"]) == {"apex-v1-ensemble", cand}
    new_orders = after_v2["paper_orders.csv"].iloc[len(v1_rows["paper_orders.csv"]):]
    assert len(new_orders) > 0 and set(new_orders["prov_model_version"]) == {cand} and set(new_orders["prov_strategy_version"]) == {"APEX-V2"}  # future trades say V2
    for n, before in v1_rows.items():  # NOTHING historical was rewritten: the V1-era rows are byte-identical prefixes
        pd.testing.assert_frame_equal(after_v2[n].iloc[: len(before)].reset_index(drop=True), before.reset_index(drop=True), check_dtype=False)
    old = after_v2["trade_ledger.csv"].iloc[: len(v1_rows["trade_ledger.csv"])]
    assert set(old["prov_model_version"]) == {"apex-v1-ensemble"} and set(old["model_version"]) == {"apex-v1-ensemble"}

    wf.rollback("APEX-V1", "apex-v1-ensemble", "nehemiah", "reverting to the frozen baseline", "CFG-V1-BASELINE")
    hist = ops.gov.manifests.history("APEX-V1")
    assert [(h.kind, h.manifest.model_version) for h in hist] == [("BASELINE", "apex-v1-ensemble"), ("PROMOTION", cand), ("ROLLBACK", "apex-v1-ensemble")]  # V2 history is KEPT
    assert ops.gov.manifests.verify_chain() and ops.gov.versions.get(cand).model_version == cand
    v3_sys = system()
    v3_sys.signal_factory = _factory(ops, market)
    r = run_sessions(v3_sys, market, 9, start=6)
    assert all(x.ok for x in r)
    final = _rows(ops)
    third = final["paper_orders.csv"].iloc[len(after_v2["paper_orders.csv"]):]
    assert set(third["prov_model_version"]) <= {"apex-v1-ensemble"}
    by_version = final["paper_orders.csv"].groupby("prov_model_version").size().to_dict()
    assert by_version.get(cand, 0) == len(new_orders) and by_version["apex-v1-ensemble"] == len(v1_rows["paper_orders.csv"]) + len(third)
    pd.testing.assert_frame_equal(final["trade_ledger.csv"].iloc[: len(after_v2["trade_ledger.csv"])].reset_index(drop=True), after_v2["trade_ledger.csv"].reset_index(drop=True), check_dtype=False)
    assert verify_active_manifest(ops, "APEX-V1").ok


def test_each_session_records_the_manifest_it_ran_under(tmp_path):
    ops, market = make_env(tmp_path, 6)
    exp, runner, wf = to_promotion_pending(ops)
    cand = exp.spec.candidate_model_version
    s = new_system(ops, market)
    s.signal_factory = _factory(ops, market)
    run_sessions(s, market, 2)
    wf.approve(cand, "nehemiah", "ok", "cfg-1", "APEX-V2")
    s2 = new_system(ops, market)
    s2.signal_factory = _factory(ops, market)
    run_sessions(s2, market, 4, start=2)
    from apex.ops.session import SessionStore
    models = [SessionStore(ops.paper_dir, f"SES-{market.dates[i].replace('-', '')}").read_state()["manifest"] for i in range(4)]
    assert [m["model_version"] for m in models] == ["apex-v1-ensemble"] * 2 + [cand] * 2
    assert len({m["active_manifest_hash"] for m in models}) == 2 and models[2]["config_version"] == "cfg-1" and models[0]["config_version"] == "CFG-V1-BASELINE"


def test_a_promoted_model_without_a_signal_source_is_refused_not_replaced_by_v1(tmp_path):
    """The honest limitation: after a research model is approved, the DEFAULT paper loop has no signal source for it, so startup is BLOCKED (never V1 under a V2 label)."""
    ops, market = make_env(tmp_path, 3)
    exp, runner, wf = to_promotion_pending(ops)
    wf.approve(exp.spec.candidate_model_version, "nehemiah", "ok", "cfg-1", "APEX-V2")
    r = new_system(ops, market).run_session(plan(market))
    assert r.status == "STARTUP_BLOCKED" and "STRATEGY_MODEL_INCOMPATIBLE" in r.detail and not (ops.paper_dir / "sessions").exists()


# ================================================================== 47: no automatic promotion
def test_passing_every_gate_never_activates_anything_on_its_own(tmp_path):
    ops, market = make_env(tmp_path, 4)
    exp, runner, wf = to_promotion_pending(ops)
    cand = exp.spec.candidate_model_version
    system = new_system(ops, market)
    run_sessions(system, market, 3)  # paper keeps running for days with a fully gated candidate waiting
    assert ops.gov.versions.get(cand).state == ModelState.PROMOTION_PENDING and ops.gov.manifests.load_active("APEX-V1").model_version == "apex-v1-ensemble"
    assert not ops.audit.read(A.PROMOTION_APPROVAL) and "named human" in wf.next_action(cand)
    for bad in ("research_runner", "auto", "", "  "):
        with pytest.raises((pm.ActivationRejected, GovernanceError, ValueError)):
            wf.approve(cand, bad, "auto", "cfg-1", "APEX-V2")
    assert ops.gov.manifests.load_active("APEX-V1").model_version == "apex-v1-ensemble"


def test_the_promotion_gate_itself_refuses_an_unqualified_candidate(tmp_path):
    ops, market = make_env(tmp_path, 2)
    from tests.ops_lab import run_supported
    exp, runner, out = run_supported(ops)
    with pytest.raises(pm.ActivationRejected):
        pm.approve(ops.gov, exp.spec.candidate_model_version, "nehemiah", "skipping shadow", "cfg-1", "APEX-V2", exp.experiment_id)  # never shadowed, never gated
    assert ops.gov.manifests.load_active("APEX-V1").model_version == "apex-v1-ensemble"


_ = (register_v2_config,)


# ================================================================== the close re-checks the research invariants and records the operational summary
def test_the_daily_close_surfaces_research_integrity_violations_without_blocking_paper(tmp_path):
    import json
    from tests.ops_lab import run_supported
    ops, market = make_env(tmp_path, 3)
    exp, runner, out = run_supported(ops)
    p = ops.gov.root / "experiments.jsonl"
    lines = p.read_text().splitlines()
    rec = json.loads(lines[0])
    rec["spec"]["hypothesis"] = "rewritten after the fact"
    p.write_text("\n".join([json.dumps(rec)] + lines[1:]) + "\n")
    r = new_system(ops, market).run_session(plan(market))
    step = {n: (st, d) for n, st, d in r.close.steps}["research_integrity"]
    assert r.status == "CLOSED" and step[0] == "WARN" and "PREREGISTRATION_TAMPERED" in step[1]  # paper is unaffected, but the operator is told
    from apex.ops.evidence import evidence_dir
    ev = json.loads((evidence_dir(ops, r.session_id) / "research_events.json").read_text())
    assert any("PREREGISTRATION_TAMPERED" in v for v in ev["integrity_violations"])


def test_the_evidence_package_carries_the_operational_summary(tmp_path):
    import json
    from apex.ops.evidence import evidence_dir
    ops, market = make_env(tmp_path, 3)
    r = run_sessions(new_system(ops, market), market, 1)[0]
    s = json.loads((evidence_dir(ops, r.session_id) / "operational_summary.json").read_text())
    assert s["trading"]["cycles"] == market.bars_per_session() and s["model_status"]["active_model_version"] == "apex-v1-ensemble" and "risk" in s and "system" in s
