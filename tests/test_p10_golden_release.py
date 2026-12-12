"""THE final integration regression fixture (Phase 10 section 45): one release-candidate scenario in which every major subsystem participates --
startup gate, multiple assets, entries, exits, risk blocks, a data interruption, a mid-session crash and recovery, daily close, performance, Base44 down then up,
a research trigger, shadow observations, promotion to V2 and rollback to V1, a restart, and a final reconciliation of the whole run."""

import dataclasses

import pandas as pd
import pytest

from apex.intraday.order import Fill, PaperOrder
from apex.ops import daily_close as DC
from apex.ops import reporting_ops as R
from apex.ops.audit import AuditEventType as A
from apex.ops.evidence import evidence_dir, verify_package
from apex.ops.faults import FaultInjector
from apex.ops.manifest_check import verify_active_manifest
from apex.ops.research_invariants import check_research_integrity
from apex.ops.research_ops import GOVERNANCE_CHAIN, PromotionWorkflow, ShadowSchedule, ShadowScheduler, governance_trace
from apex.ops.runtime import SimulatedCrash
from apex.ops.session import SessionStore
from apex.ops.simulation import SimulatedSource, scenario_market
from apex.ops.startup import load_prior_engine
from apex.research_lab.drift import ResearchEvent
from apex.research_lab.triggers import trigger_from_event
from tests.lab_fixtures import trending_source
from tests.lab_flow import feed_shadow
from tests.ops_lab import make_service, register_v2_config
from tests.p10_fixtures import make_env, new_system, plan, stores
from tests.test_p10_governance import _factory


class Base44:
    def __init__(self):
        self.up, self.delivered = False, []

    def send(self, payload):
        if not self.up:
            raise ConnectionError("base44 unreachable")
        self.delivered.append(payload)
        return type("R", (), {"status": "SYNCED", "attempts": 1, "error": None})()


@pytest.fixture(scope="module")
def story(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("golden")
    ops, _ = make_env(tmp, 12, baseline=False)
    market = scenario_market(12)
    base44 = Base44()
    log: dict = {"reports": {}, "notes": []}

    def system(hook=None, source=None):
        s = new_system(ops, market, source or SimulatedSource(market), sinks=base44, fault_hook=hook)
        s.signal_factory = _factory(ops, market)  # frozen-V1 rule, labelled with whatever manifest is ACTIVE (see test_p10_governance for the stub's status)
        return s

    # ---- 1. fail closed on a fresh system, then register the frozen baseline
    log["blocked"] = system().run_session(plan(market, 0))
    from tests.ops_fixtures import register_baseline
    register_baseline(ops)
    v1 = ops.gov.manifests.load_active("APEX-V1")
    log["startup_ready"], _ = system().startup_check(plan(market, 0).cycle_times[0])

    # ---- 2. session 0: multiple assets trade; the provider drops out mid-day; the process dies after a fill; recovery finishes the day
    ts0 = plan(market, 0).cycle_times
    src0 = SimulatedSource(market, faults={(tk, ts0[t]): "CONNECTION" for tk in market.tickers for t in (6, 7)})
    try:
        system(FaultInjector("after_fill", 2), src0).run_session(plan(market, 0))
    except SimulatedCrash:
        log["crashed"] = True
    s0 = system(None, src0)
    log["reports"][0] = s0.run_session(plan(market, 0))

    # ---- 3. sessions 1-2 with Base44 DOWN, then up: the backlog is delivered
    s1 = system()
    for i in (1, 2):
        log["reports"][i] = s1.run_session(plan(market, i))
    log["queued_while_down"] = len(s1.sync.queue.pending())
    base44.up = True
    log["flush"] = s1.sync.flush()

    # ---- 4. research: a drift trigger -> experiment -> shadow observations -> gate (a human is still needed)
    src = trending_source()
    svc, queue, runner = make_service(ops, src)
    svc.start()
    queue.enqueue(trigger_from_event(ResearchEvent("EVT-G", "PERFORMANCE_DRIFT", "PERFORMANCE_DRIFT", "HIGH", "rolling_return", {}, "2024-03-05T00:00:00+00:00")))
    res = svc.step()
    svc.shutdown("golden")
    exp = ops.gov.experiments.get(res["experiment_id"])
    cand = exp.spec.candidate_model_version
    from apex.research_lab.reproducibility import check_reproducibility
    assert check_reproducibility(runner, exp.experiment_id).verdict == "REPRODUCIBLE"
    wf = PromotionWorkflow(ops)
    wf.register_shadow(cand, "nehemiah")
    sch = ShadowScheduler(ops)
    sch.register(ShadowSchedule(cand, exp.experiment_id, "daily", bars_per_session=3))
    sch.run(sch.schedules()[0], src)
    feed_shadow(ops.gov, exp, runner, src, n=4, active_model="apex-v1-ensemble")
    wf.request_promotion(cand, "gate-bot")
    register_v2_config(ops)
    log["research"] = {"experiment_id": exp.experiment_id, "candidate": cand, "pending_state": ops.gov.versions.get(cand).state.value,
                       "active_before": ops.gov.manifests.load_active("APEX-V1").model_version, "trace_before": governance_trace(ops, cand)}

    # ---- 5. explicit approval: V2 trades sessions 3-4; rollback: V1 again; a restart in the middle of session 5
    log["approval"] = wf.approve(cand, "nehemiah", "gate passed; shadow reviewed", "cfg-1", "APEX-V2")
    sv2 = system()
    for i in (3, 4):
        log["reports"][i] = sv2.run_session(plan(market, i))
    log["trace_after"] = governance_trace(ops, cand)
    wf.rollback("APEX-V1", "apex-v1-ensemble", "nehemiah", "verification of the rollback path", "CFG-V1-BASELINE")
    try:
        system(FaultInjector("after_commit", 6)).run_session(plan(market, 5))
    except SimulatedCrash:
        log["restarted"] = True
    sv1 = system()
    for i in range(5, 12):
        log["reports"][i] = sv1.run_session(plan(market, i))
    log["last_system"] = sv1
    return ops, market, base44, log, v1


def test_startup_gate_blocked_then_ready(story):
    ops, market, base44, log, v1 = story
    assert log["blocked"].status == "STARTUP_BLOCKED" and "ACTIVE_MANIFEST_MISSING" in log["blocked"].detail
    assert log["startup_ready"].status == "READY" and [c.code for c in log["startup_ready"].checks] == ["OK"] * 12


def test_every_session_closed_and_reconciled_through_every_event(story):
    ops, market, base44, log, v1 = story
    reps = log["reports"]
    assert sorted(reps) == list(range(12)) and all(r.status == "CLOSED" for r in reps.values()), {i: (r.status, r.detail) for i, r in reps.items() if r.status != "CLOSED"}
    assert log.get("crashed") and log.get("restarted") and reps[0].recovered and reps[5].recovered
    for r in reps.values():
        assert r.close.accounting.ok and [st for _, st, _ in r.close.steps] == ["OK"] * 11


def test_multiple_assets_entries_exits_and_risk_blocks_occurred(story):
    ops, market, base44, log, v1 = story
    led, cl, ev = stores(ops, "trade_ledger.csv"), stores(ops, "closed_trades.csv"), stores(ops, "portfolio_events.csv")
    assert len(set(led["ticker"])) >= 4 and len(led) >= 8 and len(cl) >= 8
    assert (ev["event_type"] == "ALLOCATION_REJECTED").sum() > 0  # the risk engine blocked entries that exceed its limits
    assert cl["fees"].sum() > 0 and cl["slippage"].sum() != 0  # cost drag
    o = PaperOrder("o1", "c1", "SPY", "ETF", "APEX-V1", "buy", 100.0, pd.Timestamp("2024-03-01", tz="UTC"), 500.0)  # partial fills (accounting level; the simulator fills whole orders)
    o.apply_fill(Fill("f1", "o1", 40.0, 500.0, pd.Timestamp("2024-03-01", tz="UTC")))
    o.apply_fill(Fill("f2", "o1", 60.0, 501.0, pd.Timestamp("2024-03-01", tz="UTC")))
    assert o.remaining_quantity == 0 and o.execution_price == pytest.approx(500.6)


def test_the_data_interruption_was_detected_degraded_and_recovered(story):
    ops, market, base44, log, v1 = story
    assert ops.audit.read(A.MARKET_DATA_OUTAGE) and ops.audit.read(A.MARKET_DATA_RECOVERED)
    to = [e["to"] for e in SessionStore(ops.paper_dir, "SES-20240301").events.read_all()]
    assert "DEGRADED" in to and "RECOVERING" in to and to[-1] == "CLOSED"


def test_base44_was_down_then_up_and_nothing_was_lost_or_duplicated(story):
    ops, market, base44, log, v1 = story
    assert log["queued_while_down"] >= 12 and log["flush"]["pending"] == 0 and log["flush"]["delivered"] >= 12
    keys = list(log["last_system"].sync.queue.state())
    assert len(keys) == len(set(keys)) and all(v["status"] == "DELIVERED" for v in log["last_system"].sync.queue.state().values())
    cats = {r["reporting_category"] for p in base44.delivered for r in p["records"]}
    assert cats == {"ACTIVE_PAPER", "RESEARCH_EXPERIMENT", "SHADOW", "HISTORICAL_RESEARCH"}  # all four categories reached the dashboard, in separate records
    for p in base44.delivered:
        R.validate_payload(p)


def test_research_ran_shadowed_and_stopped_at_the_gate_until_a_human_approved(story):
    ops, market, base44, log, v1 = story
    r = log["research"]
    assert r["pending_state"] == "PROMOTION_PENDING" and r["active_before"] == "apex-v1-ensemble"
    steps = {t["step"]: t["recorded"] for t in r["trace_before"]}
    assert all(steps[s] for s in GOVERNANCE_CHAIN[:11]) and not steps["EXPLICIT_APPROVAL"] and not steps["FROZEN_ACTIVE"]
    assert all(t["recorded"] for t in log["trace_after"]) and ops.gov.shadow.observation_count(r["candidate"]) > 0
    assert log["approval"].approver_name == "nehemiah" and log["approval"].previous_active_hash == v1.manifest_hash()


def test_provenance_v1_then_v2_then_v1_with_nothing_rewritten(story):
    ops, market, base44, log, v1 = story
    cand = log["research"]["candidate"]
    models = [SessionStore(ops.paper_dir, log["reports"][i].session_id).read_state()["manifest"]["model_version"] for i in range(12)]
    assert models == ["apex-v1-ensemble"] * 3 + [cand] * 2 + ["apex-v1-ensemble"] * 7
    orders = stores(ops, "paper_orders.csv")
    by_session = orders.groupby("prov_session_id")["prov_model_version"].agg(set)
    for i, m in enumerate(models):
        sid = log["reports"][i].session_id
        assert by_session.get(sid, {m}) == {m}, (i, by_session.get(sid))
    assert [(h.kind, h.manifest.model_version) for h in ops.gov.manifests.history("APEX-V1")] == [("BASELINE", "apex-v1-ensemble"), ("PROMOTION", cand), ("ROLLBACK", "apex-v1-ensemble")]
    assert ops.gov.manifests.verify_chain() and verify_active_manifest(ops, "APEX-V1").ok


def test_the_final_reconciliation_of_the_entire_run(story):
    ops, market, base44, log, v1 = story
    system = log["last_system"]
    from apex.ops.daily_close import structural_reconciliation
    assert structural_reconciliation(system.rt) == []
    acct = log["reports"][11].close.accounting
    assert acct.ok and abs(acct.unexplained_equity) <= DC.TOL and abs(acct.unexplained_cash) <= DC.TOL
    eng, info = load_prior_engine(ops)
    assert info["state"] == "CLOSED" and not [x for x in eng.ledger._reservations.values() if x.status.name == "ACTIVE"] and eng.ledger.cash >= -0.05
    assert not SessionStore(ops.paper_dir, info["session_id"]).pending_cycles()
    assert ops.audit.verify_chain() and check_research_integrity(ops) == []
    for i in range(12):
        verify_package(evidence_dir(ops, log["reports"][i].session_id))
    ps = stores(ops, "portfolio_states.csv")
    assert (ps["available_cash"] >= -0.05).all() and len(ps) == 12 * market.bars_per_session()  # exactly one snapshot per cycle, through the outage, both crashes and both recoveries
    assert not ops.audit.read(A.INVARIANT_VIOLATION)


def test_no_duplicate_orders_fills_or_trades_after_two_process_deaths(story):
    ops, market, base44, log, v1 = story
    for name, key in (("paper_orders.csv", "order_id"), ("paper_fills.csv", "fill_id"), ("trade_ledger.csv", "candidate_id")):
        assert not stores(ops, name).duplicated(subset=[key]).any(), name
    fills = stores(ops, "paper_fills.csv")
    orders = stores(ops, "paper_orders.csv")
    assert len(fills) == len(orders) == 2 * len(stores(ops, "closed_trades.csv")) + (len(stores(ops, "trade_ledger.csv")) - len(stores(ops, "closed_trades.csv")))


def test_the_whole_story_stayed_paper_only(story):
    ops, market, base44, log, v1 = story
    from apex.ops import static_audit as SA
    assert SA.live_order_submission_possible() is False
    assert {r["prov_system_version"] for r in stores(ops, "paper_orders.csv").to_dict("records")} == {"APEX-INTRADAY-V1-PHASE11"}


_ = dataclasses
