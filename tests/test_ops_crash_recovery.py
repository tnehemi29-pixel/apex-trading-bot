"""Fault injection over the paper runtime's durable boundaries (Phase 9 section 29): after a crash at each point, recovery yields the
SAME final state as an uninterrupted run -- no duplicate trades/fills, no lost positions, no wrong cash or reservations, intact provenance."""

import hashlib
import json

import pytest

from apex.ops.audit import AuditEventType as A
from apex.ops.invariants import check_persisted_stores
from apex.ops.research_invariants import state_fingerprint
from apex.ops.runtime import FAULT_POINTS, SimulatedCrash
from apex.ops.session import SessionCorrupt, SessionState as S, SessionStore
from apex.research_lab.common import IntegrityError
from tests.ops_fixtures import drive, make_ops, new_runtime, register_baseline, scenario, store_rows

SID = "SES-FIXED"
STORES = ("paper_orders.csv", "paper_fills.csv", "trade_ledger.csv", "closed_trades.csv", "portfolio_states.csv", "position_snapshots.csv", "portfolio_events.csv")


class CrashAt:
    """Raises a simulated process death at the Nth occurrence of a named fault point."""

    def __init__(self, point: str, nth: int):
        self.point, self.nth, self.count = point, nth, 0

    def __call__(self, point: str) -> None:
        if point == self.point:
            self.count += 1
            if self.count == self.nth:
                raise SimulatedCrash(f"{point}#{self.nth}")


def _fresh(tmp_path, name, **cfg):
    ops = make_ops(tmp_path / name)
    register_baseline(ops)
    rt = new_runtime(ops, **cfg)
    rt.start(SID)
    return rt, ops


def _signature(rt, ops):
    frames = {}
    for name in STORES:
        df = store_rows(ops, name)
        if len(df):
            df = df.drop(columns=[c for c in ("created_at",) if c in df.columns])  # events tables stamp wall-clock created_at; everything else must match exactly
            df = df.sort_values(list(df.columns[:3])).reset_index(drop=True)
        frames[name] = hashlib.sha256(df.to_csv().encode()).hexdigest()
    return {"stores": frames, "engine": state_fingerprint(rt.engine), "cash": rt.engine.ledger.cash, "positions": dict(rt.engine.ledger.positions),
            "reservations": len(rt.engine.ledger._reservations)}


@pytest.fixture(scope="module")
def reference(tmp_path_factory):
    rt, ops = _fresh(tmp_path_factory.mktemp("ref"), "ref")
    drive(rt, scenario(1))
    return _signature(rt, ops)


def _crash_and_recover(tmp_path, point, cycle_index, **cfg):
    rt, ops = _fresh(tmp_path, "crash", **cfg)
    cycles = scenario(1)
    rt._fault = CrashAt(point, cycle_index + 1)
    with pytest.raises(SimulatedCrash):
        drive(rt, cycles)
    rt2 = new_runtime(ops, **cfg)
    res = rt2.recover()
    assert res["status"] == "RUNNING", res
    drive(rt2, cycles[rt2.counters["last_committed_seq"]:])  # continue with whatever the journal says is still to do
    return rt2, ops


@pytest.mark.parametrize("point", FAULT_POINTS)
@pytest.mark.parametrize("cycle_index", [1, 3, 5])  # entry cycle, exit cycle, final quiet cycle
def test_crash_at_every_durable_boundary_recovers_to_the_uninterrupted_result(tmp_path, reference, point, cycle_index):
    rt2, ops = _crash_and_recover(tmp_path, point, cycle_index)
    assert _signature(rt2, ops) == reference
    assert check_persisted_stores(ops.paper_dir / "stores") == []  # no duplicate rows, no fill without an order, provenance on every row
    from apex.ops.invariants import check_orders_fills_positions
    assert check_orders_fills_positions(rt2.engine) == []
    assert rt2.state == S.RUNNING and rt2.counters["last_committed_seq"] == 6 and rt2.counters["recovery_count"] == 1


@pytest.mark.parametrize("point", FAULT_POINTS)
def test_no_duplicate_trades_fills_orders_or_audit_records_after_a_crash(tmp_path, point):
    rt2, ops = _crash_and_recover(tmp_path, point, 1)
    assert len(store_rows(ops, "trade_ledger.csv")) == 2 and len(store_rows(ops, "paper_fills.csv")) == 4 and len(store_rows(ops, "paper_orders.csv")) == 4
    audit = ops.audit.read()
    keys = [(r["event_type"], json.dumps(r["ids"], sort_keys=True)) for r in audit if r["event_type"] in ("PAPER_ORDER", "PAPER_FILL", "POSITION_CHANGE", "CYCLE_COMMIT")]
    assert len(keys) == len(set(keys)) and ops.audit.verify_chain()
    assert [r["ids"]["cycle_seq"] for r in audit if r["event_type"] == "CYCLE_COMMIT"] == [1, 2, 3, 4, 5, 6]


@pytest.mark.parametrize("point", FAULT_POINTS)
def test_provenance_is_intact_and_unchanged_after_a_crash(tmp_path, point):
    rt2, ops = _crash_and_recover(tmp_path, point, 3)
    for name in STORES:
        df = store_rows(ops, name)
        assert len(df) and set(df["prov_session_id"]) == {SID} and set(df["prov_model_version"]) == {rt2.session.model_version} and not df.filter(like="prov_").isna().any().any(), name
    assert rt2.session.active_manifest_hash == ops.gov.manifests.load_active("APEX-V1").manifest_hash()


def test_crash_between_the_snapshot_and_the_commit_marker_is_completed_by_recovery(tmp_path):
    rt, ops = _fresh(tmp_path, "c")
    rt._fault = CrashAt("before_commit", 2)
    with pytest.raises(SimulatedCrash):
        drive(rt, scenario(1))
    store = SessionStore(ops.paper_dir, SID)
    assert store.snapshot_seqs()[-1] == 2 and [p["seq"] for p in store.pending_cycles()] == [2]  # snapshot durable, COMMIT missing
    rt2 = new_runtime(ops)
    rt2.recover()
    assert rt2.counters["last_committed_seq"] == 2 and not SessionStore(ops.paper_dir, SID).pending_cycles()
    assert [j["seq"] for j in SessionStore(ops.paper_dir, SID).journal() if j["kind"] == "CYCLE_BEGIN"] == [1, 2]  # cycle 2 was not begun twice


def test_torn_snapshot_write_leaves_the_previous_snapshot_authoritative(tmp_path):
    rt, ops = _fresh(tmp_path, "c")
    rt._fault = CrashAt("during_snapshot", 3)
    with pytest.raises(SimulatedCrash):
        drive(rt, scenario(1))
    snaps = SessionStore(ops.paper_dir, SID).dir / "snapshots"
    assert list(snaps.glob("*.tmp")) and SessionStore(ops.paper_dir, SID).snapshot_seqs()[-1] == 2  # the half-written file never became a snapshot
    assert new_runtime(ops).recover()["status"] == "RUNNING"


def test_a_corrupt_latest_snapshot_falls_back_to_an_older_one_and_replays(tmp_path, reference):
    rt, ops = _fresh(tmp_path, "c", keep_snapshots=5)
    cycles = scenario(1)
    drive(rt, cycles[:4])
    newest = SessionStore(ops.paper_dir, SID).snapshot_seqs()[-1]
    (SessionStore(ops.paper_dir, SID).dir / "snapshots" / f"snap_{newest:08d}.json").write_text('{"seq": 4, "engine": {}, "engine_hash": "bad"}')
    rt2 = new_runtime(ops, keep_snapshots=5)
    res = rt2.recover()
    assert res["status"] == "RUNNING" and ("SESSION_RECOVERY" in [r["event_type"] for r in ops.audit.read()])
    assert any(r["severity"] == "WARNING" and "corrupt" in str(r["detail"]) for r in ops.audit.read(A.SESSION_RECOVERY))
    drive(rt2, cycles[rt2.counters["last_committed_seq"]:])
    assert _signature(rt2, ops) == reference


def test_every_snapshot_corrupt_is_a_clear_failure(tmp_path):
    rt, ops = _fresh(tmp_path, "c")
    drive(rt, scenario(1)[:2])
    for p in (SessionStore(ops.paper_dir, SID).dir / "snapshots").glob("snap_*.json"):
        p.write_text("garbage")
    with pytest.raises(SessionCorrupt, match="no valid engine snapshot"):
        new_runtime(ops).recover()


def test_a_torn_journal_tail_is_tolerated_but_corruption_elsewhere_is_not(tmp_path):
    rt, ops = _fresh(tmp_path, "c")
    drive(rt, scenario(1)[:2])
    jp = SessionStore(ops.paper_dir, SID).dir / "journal.jsonl"
    jp.write_text(jp.read_text() + '{"kind": "CYCLE_BEGIN", "seq": 3, "inp')  # process died mid-append
    assert new_runtime(ops).recover()["status"] == "RUNNING"
    lines = jp.read_text().splitlines()
    jp.write_text("garbage\n" + "\n".join(lines[1:]) + "\n")
    with pytest.raises(IntegrityError):
        new_runtime(ops).recover()


def test_journaled_inputs_that_were_tampered_with_are_detected(tmp_path):
    rt, ops = _fresh(tmp_path, "c")
    rt._fault = CrashAt("after_order_creation", 2)
    with pytest.raises(SimulatedCrash):
        drive(rt, scenario(1))
    jp = SessionStore(ops.paper_dir, SID).dir / "journal.jsonl"
    rows = [json.loads(l) for l in jp.read_text().splitlines()]
    rows[-1]["inputs"]["__dict__"]["market_open"] = False
    jp.write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    with pytest.raises(SessionCorrupt, match="hash check"):
        new_runtime(ops).recover()


def test_crash_during_shutdown_is_recoverable_and_the_session_can_be_closed_again(tmp_path):
    rt, ops = _fresh(tmp_path, "c")
    drive(rt, scenario(1)[:3])
    rt._fault = CrashAt("during_snapshot", 1)
    with pytest.raises(SimulatedCrash):
        rt.stop("nehemiah", "end of day")
    assert SessionStore(ops.paper_dir, SID).read_state()["state"] == "CLOSING"
    rt2 = new_runtime(ops)
    assert rt2.recover()["status"] == "RUNNING"
    drive(rt2, scenario(1)[3:])
    rt2.stop("nehemiah", "end of day")
    assert rt2.state == S.CLOSED and not check_persisted_stores(ops.paper_dir / "stores")


def test_repeated_crashes_and_recoveries_still_converge(tmp_path, reference):
    rt, ops = _fresh(tmp_path, "c")
    cycles = scenario(1)
    rt._fault = CrashAt("after_fill", 1)
    with pytest.raises(SimulatedCrash):
        drive(rt, cycles)
    for point in ("after_position_update", "before_commit"):
        r = new_runtime(ops)
        r.recover()
        r._fault = CrashAt(point, 1)  # crash again during the very next cycle
        with pytest.raises(SimulatedCrash):
            drive(r, cycles[r.counters["last_committed_seq"]:])
    final = new_runtime(ops)
    final.recover()
    drive(final, cycles[final.counters["last_committed_seq"]:])
    assert _signature(final, ops) == reference and final.counters["recovery_count"] == 3 and ops.audit.verify_chain()


def test_recovery_after_a_crash_in_the_middle_of_a_multi_day_run_keeps_working(tmp_path):
    ref_rt, ref_ops = _fresh(tmp_path, "ref")
    cycles = scenario(3)
    drive(ref_rt, cycles)
    rt, ops = _fresh(tmp_path, "c")
    rt._fault = CrashAt("after_fill", 9)  # somewhere on day 2
    with pytest.raises(SimulatedCrash):
        drive(rt, cycles)
    rt2 = new_runtime(ops)
    rt2.recover()
    drive(rt2, cycles[rt2.counters["last_committed_seq"]:])
    assert _signature(rt2, ops) == _signature(ref_rt, ref_ops)


def test_base44_sync_crash_or_outage_never_touches_local_state(tmp_path):
    from apex.ops.reporting_ops import Base44ResearchSink, dispatch, wrap
    rt, ops = _fresh(tmp_path, "c")
    drive(rt, scenario(1))
    before = _signature(rt, ops)
    payload = wrap(ops, [])
    from apex.performance.base44_sync import RetryPolicy
    down = Base44ResearchSink(RetryPolicy(max_attempts=2, base_delay_seconds=0.0), transport=lambda p: (_ for _ in ()).throw(ConnectionError("down")), sleep=lambda s: None)
    assert dispatch(ops, down, payload).status == "FAILED" and ops.health.status_of("base44_sync").value == "FAILED"

    def dies(p):
        raise SimulatedCrash("process killed during the HTTP call")
    with pytest.raises(SimulatedCrash):
        dispatch(ops, Base44ResearchSink(RetryPolicy(max_attempts=1), transport=dies), payload)
    assert _signature(rt, ops) == before and new_runtime(ops).recover()["status"] == "RUNNING"  # paper state is independent of the dashboard
