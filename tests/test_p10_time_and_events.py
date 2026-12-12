"""Clock / timestamp integrity, causality of the event loop, and event idempotency (Phase 10 sections 5-7)."""

import pandas as pd
import pytest

from apex.intraday.entry_store import append_paper_fill, append_paper_order
from apex.intraday.portfolio_engine import MarketDataSlice
from apex.ops import timeutil as T
from apex.ops.audit import AuditEventType as A
from apex.ops.feed import FeedIssueCode
from apex.ops.runtime import PaperRuntime, RuntimeConfig
from apex.ops.session import S, SessionStore
from apex.ops.simulation import SimulatedSource, SyntheticMarket
from apex.ops.system import regular_session_plan
from apex.research_lab.common import GovernanceError, TaskStatus
from apex.research_lab.drift import ResearchEvent
from apex.research_lab.triggers import ResearchQueue, trigger_from_event
from tests.ops_fixtures import BEAR, cycle_inputs, drive, make_ops, md, new_runtime, obs, register_baseline, scenario, store_rows
from tests.p10_fixtures import cycle_time, make_env, new_system, plan, stores

UTC = "UTC"


# ================================================================== tz-awareness and the three timestamps
def test_naive_timestamps_are_refused_never_assumed_utc():
    with pytest.raises(T.TimeIntegrityError, match="naive"):
        T.require_aware(pd.Timestamp("2024-06-10 15:00"), "market_timestamp")
    with pytest.raises(T.TimeIntegrityError, match="missing"):
        T.require_aware(None, "x")
    assert T.require_aware(pd.Timestamp("2024-06-10 11:00", tz="America/New_York")) == pd.Timestamp("2024-06-10 15:00", tz=UTC)


@pytest.mark.parametrize("m,r,e,frag", [
    ("2024-06-10 15:00", "2024-06-10 15:00", "2024-06-10 15:00", None),  # equality is allowed
    ("2024-06-10 15:00", "2024-06-10 15:00:01", "2024-06-10 15:00:05", None),
    ("2024-06-10 15:00:05", "2024-06-10 15:00:05", "2024-06-10 15:00:00", "after evaluation_timestamp"),
    ("2024-06-10 15:00:02", "2024-06-10 15:00:01", "2024-06-10 15:00:05", "after received_timestamp"),
    ("2024-06-10 15:00:00", "2024-06-10 15:00:09", "2024-06-10 15:00:05", "received_timestamp"),
])
def test_market_le_received_le_evaluation(m, r, e, frag):
    t = T.EventTimes(pd.Timestamp(m, tz=UTC), pd.Timestamp(e, tz=UTC), pd.Timestamp(r, tz=UTC))
    problems = T.event_time_problems(t)
    assert (not problems) if frag is None else any(frag in p for p in problems)


def test_an_evaluation_later_than_the_cycle_time_is_look_ahead():
    now = pd.Timestamp("2024-06-10 15:00", tz=UTC)
    t = T.EventTimes(now, now + pd.Timedelta(seconds=1))
    assert any("later timestamp" in p for p in T.event_time_problems(t, now))


def test_the_runtime_refuses_naive_and_future_inputs_before_journaling_anything(tmp_path):
    ops = make_ops(tmp_path)
    register_baseline(ops)
    rt = new_runtime(ops)
    rt.start("SES-T")
    t = pd.Timestamp("2024-06-10 15:00", tz=UTC)
    o, m = cycle_inputs(t, {"SPY": 0.6}, {"SPY": 500.0})
    for bad_obs, bad_m, now, frag in (
        (o, m, pd.Timestamp("2024-06-10 15:00"), "naive"),
        ([obs("SPY", 0.6, t + pd.Timedelta(minutes=1))], m, t, "later timestamp"),
        (o, {"SPY": md("SPY", 500.0, t + pd.Timedelta(minutes=5))}, t, "future"),
    ):
        with pytest.raises(T.TimeIntegrityError, match={"naive": "naive", "later timestamp": "later timestamp", "future": "is after evaluation_timestamp"}[frag]):
            rt.run_cycle(bad_obs, bad_m, now)
    assert rt.counters["last_committed_seq"] == 0 and SessionStore(ops.paper_dir, "SES-T").journal() == []  # nothing began
    assert rt.state == S.RUNNING and rt.run_cycle(o, m, t).ok


def test_every_persisted_decision_row_keeps_market_le_evaluation(tmp_path):
    ops, market = make_env(tmp_path, 4)
    new_system(ops, market).run(plan(market, i) for i in range(4))
    led = stores(ops, "trade_ledger.csv")
    cl = stores(ops, "closed_trades.csv")
    assert len(led) and len(cl)
    for df in (led, cl):
        m, e = pd.to_datetime(df["market_timestamp"], utc=True), pd.to_datetime(df["evaluation_timestamp"], utc=True)
        assert (m <= e).all() and m.dt.tz is not None
    pos = stores(ops, "portfolio_states.csv")
    assert (pd.to_datetime(pos["market_timestamp"].dropna(), utc=True) <= pd.to_datetime(pos.loc[pos["market_timestamp"].notna(), "timestamp"], utc=True)).all()


def test_signals_carry_all_three_timestamps(tmp_path):
    ops, market = make_env(tmp_path, 2)
    system = new_system(ops, market)
    system._tickers = lambda s: ["SPY"]
    _, source = system.startup_check(cycle_time(market))
    t = cycle_time(market, 0, 5)
    sl = {"SPY": MarketDataSlice(bar=market.bar("SPY", t), quote=market.quote("SPY", t))}
    [o] = source.observations(t, sl)
    assert o.market_timestamp == sl["SPY"].bar.market_timestamp and o.evaluation_timestamp == t and o.received_timestamp == sl["SPY"].bar.received_timestamp
    assert T.event_time_problems(T.EventTimes(o.market_timestamp, o.evaluation_timestamp, o.received_timestamp), t) == []


# ================================================================== calendar boundaries
def test_weekends_and_holidays_have_no_session():
    assert T.session_bounds("2024-03-02") is None and T.session_bounds("2024-03-03") is None  # Saturday, Sunday
    assert T.session_bounds("2024-07-04") is None and T.session_bounds("2024-12-25") is None  # holidays
    with pytest.raises(GovernanceError, match="not a trading day"):
        regular_session_plan("2024-07-04")


def test_dst_changes_move_the_utc_open_but_not_the_local_open():
    before, after = T.session_bounds("2024-03-08"), T.session_bounds("2024-03-11")  # US DST began 2024-03-10
    assert before[0].hour == 14 and after[0].hour == 13 and before[0].minute == after[0].minute == 30
    for b in (before, after):
        local = b[0].tz_convert(T.MARKET_TZ)
        assert (local.hour, local.minute) == (9, 30)


def test_early_close_sessions_are_honored():
    b = T.session_bounds("2024-11-29")  # day after Thanksgiving: 13:00 ET close
    assert b[1].tz_convert(T.MARKET_TZ).hour == 13
    full = regular_session_plan("2024-11-27")
    half = regular_session_plan("2024-11-29")
    assert len(half.cycle_times) < len(full.cycle_times) and half.cycle_times[-1] == b[1]


def test_market_open_close_and_date_boundary_classification():
    o, c = T.session_bounds("2024-06-10")
    assert T.is_regular_session(o) and not T.is_regular_session(o - pd.Timedelta(seconds=1)) and T.is_regular_session(c - pd.Timedelta(seconds=1)) and not T.is_regular_session(c)
    late = pd.Timestamp("2024-06-11 02:30", tz=UTC)  # 22:30 ET on the 10th: still the 10th's trading date
    assert T.session_date(late) == "2024-06-10"
    assert T.session_date(pd.Timestamp("2024-06-11 04:00", tz=UTC)) == "2024-06-11"  # midnight ET is the boundary


def test_the_plan_never_leaves_the_regular_session():
    p = regular_session_plan("2024-06-10")
    o, c = T.session_bounds("2024-06-10")
    assert p.cycle_times[0] > o and p.cycle_times[-1] == c and all(a < b for a, b in zip(p.cycle_times, p.cycle_times[1:]))


# ================================================================== delayed / duplicated / out-of-order data reaching the loop
def test_delayed_and_naive_data_never_reaches_a_decision(tmp_path):
    ops, market = make_env(tmp_path, 2)
    t = plan(market).cycle_times[5]
    faults = {("SPY", t): "NAIVE", ("TLT", t): "FUTURE", ("IWM", t): "DUPLICATE"}
    system = new_system(ops, market, SimulatedSource(market, faults=faults))
    r = system.run_session(plan(market))
    assert r.ok
    codes = [(e["ids"]["ticker"], e["ids"]["code"]) for e in ops.audit.read(A.DATA_QUALITY)]
    assert ("SPY", "TIME_INTEGRITY") in codes and ("TLT", "TIME_INTEGRITY") in codes and ("IWM", "DUPLICATE_BAR") in codes


def test_the_loop_is_causal_no_stage_sees_a_later_timestamp(tmp_path):
    ops, market = make_env(tmp_path, 3)
    seen: list[tuple[pd.Timestamp, pd.Timestamp]] = []
    src = SimulatedSource(market)
    system = new_system(ops, market, src)
    orig = system.rt.__class__.run_cycle if system.rt else None  # noqa: F841
    real = PaperRuntime.run_cycle

    def spy(self, observations, market_data, now, *a, **k):
        for o in observations:
            seen.append((o.market_timestamp, now))
            assert o.evaluation_timestamp <= now and o.market_timestamp <= o.evaluation_timestamp
        for s in market_data.values():
            assert s.bar.market_timestamp <= now and s.quote.market_timestamp <= now
        return real(self, observations, market_data, now, *a, **k)
    PaperRuntime.run_cycle = spy  # type: ignore[method-assign]
    try:
        system.run_session(plan(market, 0))
    finally:
        PaperRuntime.run_cycle = real  # type: ignore[method-assign]
    assert len(seen) > 20 and all(m <= n for m, n in seen)


def test_a_leaky_history_provider_is_detected_as_lookahead(tmp_path):
    ops, market = make_env(tmp_path, 2)
    system = new_system(ops, market)
    _, source = system.startup_check(cycle_time(market))
    source.history = lambda tk, day: market.daily_closes(tk)  # includes the session date and later: look-ahead
    t = cycle_time(market, 0, 5)
    with pytest.raises(GovernanceError, match="look-ahead"):
        source.observations(t, {"SPY": MarketDataSlice(bar=market.bar("SPY", t), quote=market.quote("SPY", t))})


def test_stage_order_within_a_cycle_is_data_then_signal_then_execution(tmp_path):
    ops, market = make_env(tmp_path, 2)
    order: list[str] = []
    system = new_system(ops, market, fault_hook=order.append)
    system.run_session(plan(market))
    assert order[0] == "startup" and order.index("after_market_data") < order.index("after_signal_creation") < order.index("before_order") if "before_order" in order else True
    cyc = [p for p in order if p in ("after_market_data", "after_signal_creation", "before_portfolio_snapshot", "after_portfolio_snapshot", "before_commit", "after_commit")]
    i = cyc.index("after_market_data")
    assert cyc[i:i + 6] == ["after_market_data", "after_signal_creation", "before_portfolio_snapshot", "after_portfolio_snapshot", "before_commit", "after_commit"]


# ================================================================== idempotency
def test_duplicate_market_events_are_ignored_by_the_feed(tmp_path):
    ops, market = make_env(tmp_path, 2)
    t = plan(market).cycle_times[4]
    src = SimulatedSource(market, faults={(tk, t): "DUPLICATE" for tk in market.tickers})
    system = new_system(ops, market, src)
    fr = None
    for tt in plan(market).cycle_times[:5]:
        fr = system.feed.poll(system._tickers(None) or list(market.tickers), tt)
    assert fr is not None and fr.slices == {} and {i.code for i in fr.issues} == {FeedIssueCode.DUPLICATE_BAR}  # the repeated bar produced no second slice
    assert set(system.feed.last_accepted.values()) == {plan(market).cycle_times[3]}


def test_the_same_cycle_processed_twice_changes_nothing(tmp_path):
    ops, market = make_env(tmp_path, 2)
    system = new_system(ops, market)
    system.run_session(plan(market, 0))
    system2 = new_system(ops, market)
    rep, source = system2.startup_check(cycle_time(market, 1, 0))
    rt = new_runtime(ops)
    rt.start("SES-DUP")
    system2.rt = rt
    t = plan(market, 1).cycle_times[2]
    system2.metrics.start()
    a = system2._one_cycle(rt, source, t, False, pd.Timedelta(minutes=30))
    before = (rt.engine.ledger.cash, dict(rt.engine.ledger.positions), len(rt.engine.order_history), rt.counters["last_committed_seq"])
    b = system2._one_cycle(rt, source, t, False, pd.Timedelta(minutes=30))  # the identical market event again
    after = (rt.engine.ledger.cash, dict(rt.engine.ledger.positions), len(rt.engine.order_history), rt.counters["last_committed_seq"])
    assert a.ok and b.ok and before == after and system2.metrics.counters["skipped_duplicates"] == 1 and rep.status == "READY"


def test_duplicate_signal_observations_create_no_duplicate_orders(tmp_path):
    ops = make_ops(tmp_path)
    register_baseline(ops)
    rt_a, rt_b = new_runtime(ops), None
    rt_a.start("SES-A")
    for t, sig, px in scenario(1)[:3]:
        o, m = cycle_inputs(t, sig, px)
        rt_a.run_cycle(o + o, m, t)  # every observation delivered twice
    ops2 = make_ops(tmp_path / "b")
    register_baseline(ops2)
    rt_b = new_runtime(ops2)
    rt_b.start("SES-B")
    drive(rt_b, scenario(1)[:3])
    assert len(rt_a.engine.order_history) == len(rt_b.engine.order_history) == 2 and rt_a.engine.ledger.cash == rt_b.engine.ledger.cash


def test_repeated_qualifying_cycles_never_stack_entries_or_exits(tmp_path):
    ops = make_ops(tmp_path)
    register_baseline(ops)
    rt = new_runtime(ops)
    rt.start("SES-R")
    base = scenario(1)
    drive(rt, base[:3])
    held = dict(rt.engine.ledger.positions)
    for k in range(4):  # the same entry-qualifying signal keeps arriving
        t = base[2][0] + pd.Timedelta(minutes=5 * (k + 1))
        o, m = cycle_inputs(t, base[2][1], base[2][2])
        rt.run_cycle(o, m, t)
    assert dict(rt.engine.ledger.positions) == held and len(rt.engine.order_history) == 2
    t = base[2][0] + pd.Timedelta(hours=2)
    for k in range(3):  # ...and the same exit-qualifying signal keeps arriving after the position is gone
        o, m = cycle_inputs(t + pd.Timedelta(minutes=5 * k), {"SPY": (0.6, BEAR), "TLT": (-0.5, BEAR)}, {"SPY": 510.0, "TLT": 88.0})
        rt.run_cycle(o, m, t + pd.Timedelta(minutes=5 * k))
    assert not rt.engine.position_registry.open_positions() and len(rt.engine.order_history) == 4


def test_orders_fills_and_snapshots_are_never_duplicated_by_repeated_writes(tmp_path):
    ops = make_ops(tmp_path)
    register_baseline(ops)
    rt = new_runtime(ops)
    rt.start("SES-W")
    drive(rt, scenario(1)[:3])
    o = rt.engine.order_history[0]
    sd = rt.stores_dir
    n_orders, n_fills = len(store_rows(ops, "paper_orders.csv")), len(store_rows(ops, "paper_fills.csv"))
    prov = rt.session.provenance()
    for _ in range(3):
        append_paper_order(sd / "paper_orders.csv", o, pd.Timestamp("2024-06-10 15:00", tz=UTC), prov)
        append_paper_fill(sd / "paper_fills.csv", o.fills[0], prov)
    assert (len(store_rows(ops, "paper_orders.csv")), len(store_rows(ops, "paper_fills.csv"))) == (n_orders, n_fills)
    from apex.intraday.portfolio_store import append_portfolio_state
    ps = len(store_rows(ops, "portfolio_states.csv"))
    st = rt.engine._snapshot(pd.Timestamp(rt.counters["last_cycle_at"]), {})
    append_portfolio_state(sd / "portfolio_states.csv", st, prov)
    append_portfolio_state(sd / "portfolio_states.csv", st, prov)
    assert len(store_rows(ops, "portfolio_states.csv")) in (ps, ps + 1)  # at most the one legitimately new instant, never two


def test_base44_sync_requests_are_idempotent(tmp_path):
    ops, market = make_env(tmp_path, 2)
    delivered: list[str] = []

    class Sink:
        def send(self, payload):
            delivered.append(payload["records"][0]["kind"])
            return type("R", (), {"status": "SYNCED", "attempts": 1, "error": None})()
    system = new_system(ops, market, sinks=Sink())
    system.run_session(plan(market))
    assert len(delivered) == 6 and {"portfolio", "performance", "system_status", "daily_report"} <= set(delivered)
    system.sync.flush()
    system.sync.flush()
    assert len(delivered) == 6  # nothing pending: re-flushing sends nothing
    keys = list(system.sync.queue.state())
    assert len(keys) == 6 and all(k.split(":")[1] == "SES-20240301" for k in keys)
    assert system.sync.queue.enqueue(keys[0], "portfolio", {"records": []}) is False  # the same (kind, session, date) key is refused
    system.sync.flush()
    assert len(delivered) == 6


def test_duplicate_research_triggers_create_one_task(tmp_path):
    ops, _ = make_env(tmp_path, 2)
    q = ResearchQueue(ops.gov.root / "research_queue.jsonl", ops.clock)
    ev = ResearchEvent("EVT-1", "PERFORMANCE_DRIFT", "PERFORMANCE_DRIFT", "HIGH", "rolling_return", {}, "2024-01-02T00:00:00+00:00")
    a, b = q.enqueue(trigger_from_event(ev)), q.enqueue(trigger_from_event(ev))
    other = q.enqueue(trigger_from_event(ResearchEvent("EVT-2", "PERFORMANCE_DRIFT", "PERFORMANCE_DRIFT", "HIGH", "rolling_return", {}, "2024-01-03T00:00:00+00:00")))
    assert a.task_id == b.task_id == other.task_id and len(q.all()) == 1 and q.all()[0].status == TaskStatus.QUEUED  # an open task absorbs repeats


def test_replaying_a_recovered_cycle_creates_no_duplicate_rows(tmp_path):
    from apex.ops.faults import FaultInjector
    from apex.ops.runtime import SimulatedCrash
    ops, market = make_env(tmp_path, 2)
    ref_ops, _ = make_env(tmp_path / "ref", 2)
    ref = new_system(ref_ops, market)
    ref.run_session(plan(market))
    with pytest.raises(SimulatedCrash):
        new_system(ops, market, fault_hook=FaultInjector("after_fill", 1)).run_session(plan(market))
    new_system(ops, market).run_session(plan(market))
    for name in ("paper_orders.csv", "paper_fills.csv", "trade_ledger.csv", "closed_trades.csv", "portfolio_states.csv"):
        assert len(stores(ops, name)) == len(stores(ref_ops, name)), name


_ = (RuntimeConfig, SyntheticMarket)


def test_a_realtime_start_only_schedules_cycles_that_have_not_happened_yet():
    from apex.ops.system import remaining_plan
    full = regular_session_plan("2024-06-10")
    mid = full.cycle_times[20]
    rest = remaining_plan(full, mid)
    assert rest.cycle_times[0] == mid and rest.cycle_times[-1] == full.cycle_times[-1] and len(rest.cycle_times) == len(full.cycle_times) - 20  # the closing cycle is always kept
    assert remaining_plan(full, full.cycle_times[-1] + pd.Timedelta(minutes=1)).cycle_times == ()  # after the close: nothing to run
    with pytest.raises(T.TimeIntegrityError):
        remaining_plan(full, pd.Timestamp("2024-06-10 15:00"))  # a naive 'now' is refused
