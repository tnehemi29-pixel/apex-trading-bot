"""Restart and the crash-injection matrix through the WHOLE system loop (Phase 10 sections 14-15): a process death at each of twelve points must recover to
exactly the uninterrupted result, with no duplicate orders / fills and every recovery recorded."""

import json

import pandas as pd
import pytest

from apex.ops.audit import AuditEventType as A
from apex.ops.faults import MATRIX_POINTS, FaultInjector, run_matrix
from apex.ops.research_invariants import state_fingerprint
from apex.ops.release import _final_signature
from apex.ops.runtime import SimulatedCrash
from apex.ops.session import S, SessionStore
from apex.ops import reporting_ops as R
from tests.p10_fixtures import make_env, new_system, plan, stores


class _Sink:
    def __init__(self):
        self.calls = []

    def send(self, payload):
        self.calls.append(payload["records"][0]["kind"])
        return type("R", (), {"status": "SYNCED", "attempts": 1, "error": None})()


def _env(tmp_path, name, sessions=2):
    ops, market = make_env(tmp_path / name, sessions)
    return ops, market


@pytest.fixture(scope="module")
def reference(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("crash_ref")
    ops, market = make_env(tmp / "ref", 2)
    system = new_system(ops, market, sinks=_Sink())
    r = system.run_session(plan(market))
    assert r.status == "CLOSED"
    return _final_signature(ops), state_fingerprint(system.rt.engine), len(stores(ops, "paper_orders.csv"))


# ================================================================== restart mid-session
@pytest.mark.parametrize("after_cycles", [3, 7, 12])
def test_a_restart_during_an_active_session_reloads_everything_and_resumes(tmp_path, reference, after_cycles):
    ops, market = _env(tmp_path, "r")
    with pytest.raises(SimulatedCrash):
        new_system(ops, market, sinks=_Sink(), fault_hook=FaultInjector("after_commit", after_cycles)).run_session(plan(market))
    st = SessionStore(ops.paper_dir, "SES-20240301").read_state()
    assert st["state"] in ("RUNNING", "DEGRADED") and st["manifest"]["session_id"] == "SES-20240301"  # the session manifest survived the 'process'
    journal = SessionStore(ops.paper_dir, "SES-20240301").journal()
    assert sum(1 for j in journal if j["kind"] == "CYCLE_COMMIT") == after_cycles  # (the state file may lag one cycle behind the journal, which is authoritative)
    second = new_system(ops, market, sinks=_Sink())
    r = second.run_session(plan(market))
    assert r.status == "CLOSED" and r.recovered
    rt = second.rt
    assert rt.session.session_id == "SES-20240301" and rt.session.model_version == "apex-v1-ensemble"  # session manifest + active model reloaded
    assert rt.engine.manifest_guard.manifest_hash == rt.session.active_manifest_hash  # ...and the model is the one the session started with
    assert r.cycles_run == len(plan(market).cycle_times) - after_cycles  # resumed from the correct market state: no cycle repeated, none skipped
    sig, fp, n_orders = reference
    assert _final_signature(ops) == sig and state_fingerprint(rt.engine) == fp  # positions, orders, reservations, cash: identical to never having crashed
    assert len(stores(ops, "paper_orders.csv")) == n_orders  # no duplicate orders
    assert len(stores(ops, "paper_fills.csv")) == len(stores(ops, "paper_orders.csv"))


def test_recovery_reloads_positions_orders_reservations_and_reconciles_cash(tmp_path):
    ops, market = _env(tmp_path, "held", 4)
    s0 = new_system(ops, market)
    s0.run_session(plan(market, 0))
    s0.run_session(plan(market, 1))
    held_before = {p.ticker: p.quantity for p in s0.rt.engine.position_registry.open_positions()}
    with pytest.raises(SimulatedCrash):
        new_system(ops, market, fault_hook=FaultInjector("after_commit", 6)).run_session(plan(market, 2))
    s2 = new_system(ops, market)
    r = s2.run_session(plan(market, 2))
    assert r.status == "CLOSED" and r.recovered
    from apex.ops.daily_close import rebuild_cash, structural_reconciliation
    assert structural_reconciliation(s2.rt) == []
    cash, problems = rebuild_cash(s2.rt.engine, 100_000.0, s2.rt.stores_dir)
    assert not problems and s2.rt.engine.ledger.cash == pytest.approx(cash, abs=0.02)  # cash reconciled after recovery
    assert set(held_before) <= {p.ticker for p in s2.rt.engine.position_registry.open_positions()} | set(stores(ops, "closed_trades.csv")["ticker"])  # carried positions survived
    assert not [x for x in s2.rt.engine.ledger._reservations.values() if x.status.name == "ACTIVE"]
    assert ops.audit.verify_chain()


def test_a_second_restart_after_a_recovery_is_also_safe(tmp_path, reference):
    ops, market = _env(tmp_path, "twice")
    with pytest.raises(SimulatedCrash):
        new_system(ops, market, sinks=_Sink(), fault_hook=FaultInjector("after_commit", 4)).run_session(plan(market))
    with pytest.raises(SimulatedCrash):
        new_system(ops, market, sinks=_Sink(), fault_hook=FaultInjector("after_commit", 5)).run_session(plan(market))
    r = new_system(ops, market, sinks=_Sink()).run_session(plan(market))
    assert r.status == "CLOSED" and _final_signature(ops) == reference[0]
    assert SessionStore(ops.paper_dir, "SES-20240301").read_state()["counters"]["recovery_count"] >= 2


# ================================================================== the crash-injection matrix
@pytest.fixture(scope="module")
def matrix(tmp_path_factory, reference):
    tmp = tmp_path_factory.mktemp("matrix")
    homes = {}

    def env_factory(point):
        ops, market = make_env(tmp / point, 2)
        homes[point] = ops
        return ops, (lambda hook: new_system(ops, market, sinks=_Sink(), fault_hook=hook)), plan(market)
    nth = lambda p: 5 if p in ("after_market_data", "after_signal_creation", "before_portfolio_snapshot", "after_portfolio_snapshot") else 1  # noqa: E731
    return run_matrix(env_factory, nth=nth), homes


def test_the_matrix_covers_exactly_the_twelve_required_points():
    assert MATRIX_POINTS == ("startup", "after_market_data", "after_signal_creation", "before_order", "after_order_creation", "after_fill", "after_position_update",
                             "before_portfolio_snapshot", "after_portfolio_snapshot", "during_performance", "during_base44_sync", "during_shutdown") and len(MATRIX_POINTS) == 12


def test_every_point_actually_killed_the_process_and_recovered_to_closed(matrix):
    records, homes = matrix
    assert [r.failure_point for r in records] == list(MATRIX_POINTS)
    for r in records:
        assert "restart -> recover" in r.recovery_action, r.failure_point  # the fault really fired
        assert r.final_state == "CLOSED" and r.reconciled and r.session_id == "SES-20240301", (r.failure_point, r.final_state, r.detail)


def test_every_recovery_converges_to_the_uninterrupted_result(matrix, reference):
    records, homes = matrix
    sig, _, n_orders = reference
    for point, ops in homes.items():
        assert _final_signature(ops) == sig, point
        assert len(stores(ops, "paper_orders.csv")) == n_orders and len(stores(ops, "paper_fills.csv")) == n_orders, point  # never a duplicate order or fill


def test_the_records_store_point_session_timestamp_action_and_final_state(matrix):
    records, homes = matrix
    for point, ops in homes.items():
        rows = [json.loads(l) for l in (ops.ops_dir / "fault_matrix.jsonl").read_text().splitlines()]
        assert len(rows) == 1 and set(rows[0]) >= {"failure_point", "session_id", "timestamp", "recovery_action", "final_state", "reconciled"}
        assert rows[0]["failure_point"] == point and rows[0]["timestamp"] and rows[0]["final_state"] == "CLOSED"
        assert ops.audit.read(A.FAULT_INJECTED)[0]["ids"]["failure_point"] == point


def test_recovery_left_a_consistent_audit_trail_and_evidence_for_every_point(matrix):
    from apex.ops.evidence import evidence_dir, verify_package
    records, homes = matrix
    for point, ops in homes.items():
        assert ops.audit.verify_chain(), point
        verify_package(evidence_dir(ops, "SES-20240301"))
        kinds = [r["event_type"] for r in ops.audit.read()]
        assert kinds.count("SESSION_STOP") == 1 and kinds.count("DAILY_CLOSE") == 1 and kinds.count("EVIDENCE_PACKAGE") == 1, point
        if point != "startup":
            assert "SESSION_RECOVERY" in kinds or "SYSTEM_RECOVERY" in kinds, point
        ids = [json.dumps(e["ids"], sort_keys=True) for e in ops.audit.read(A.PAPER_ORDER)]
        assert len(ids) == len(set(ids)), point


def test_a_crash_during_base44_sync_never_duplicates_a_delivery(tmp_path):
    ops, market = _env(tmp_path, "sync")
    sink = _Sink()
    with pytest.raises(SimulatedCrash):
        new_system(ops, market, sinks=sink, fault_hook=FaultInjector("during_base44_sync", 1)).run_session(plan(market))
    assert sink.calls == []  # died before the first job was even queued
    r = new_system(ops, market, sinks=sink).run_session(plan(market))
    assert r.status == "CLOSED" and len(sink.calls) == 6 and len(set(k for k in sink.calls)) >= 5
    again = new_system(ops, market, sinks=sink)
    again.sync.flush()
    assert len(sink.calls) == 6


def test_a_crash_in_the_middle_of_queueing_is_healed_by_the_idempotent_keys(tmp_path):
    ops, market = _env(tmp_path, "midqueue")
    sink = _Sink()
    system = new_system(ops, market, sinks=sink)
    system.run_session(plan(market))
    q = system.sync.queue
    lines = q.path.read_text().splitlines()
    q.path.write_text("\n".join(lines[:3]) + "\n" + lines[3][: len(lines[3]) // 2])  # jobs 4-5 lost, the tail torn: exactly a crash mid-append
    assert len(q.pending()) < 5
    n = len(sink.calls)
    system.sync.enqueue_session(system.rt, __import__("apex.ops.daily_close", fromlist=["x"]).compute_performance(system.rt.stores_dir, "apex-intraday-v1", 100_000.0), {"available": False}, "", "2024-03-01")
    assert len(q.pending()) >= 1 and len(sink.calls) == n  # the missing keys are re-queued, delivered ones are not


_ = (R, pd, S)
