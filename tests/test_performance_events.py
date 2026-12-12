"""Performance event log (spec section 24)."""

import pandas as pd
import pytest

from apex.performance.common import PerformanceConfig
from apex.performance.events import (
    PerformanceEventType as T, append_performance_events, load_performance_events,
)
from tests.perf_frames import daily_states, evaluate, golden_frames


@pytest.fixture(scope="module")
def res():
    return evaluate(golden_frames())


def _types(r):
    return [e.event_type for e in r.events]


def test_golden_events_match_the_hand_history(res):
    ev = res.events
    highs = [e for e in ev if e.event_type == T.NEW_EQUITY_HIGH]
    assert [e.value for e in highs] == pytest.approx([100_220.0, 100_360.6, 100_905.65, 100_965.65, 100_985.65])  # D3 (100_335.10) is not a high
    dd = [e for e in ev if e.event_type == T.NEW_MAX_DRAWDOWN]
    assert len(dd) == 1 and dd[0].value == pytest.approx(100_335.10 / 100_360.60 - 1)
    rec = [e for e in ev if e.event_type == T.DRAWDOWN_RECOVERY]
    assert len(rec) == 1 and rec[0].timestamp == pd.Timestamp("2024-06-13T20:00:00Z")


def test_best_and_worst_trade_events_track_running_extremes(res):
    best = [(e.data["ticker"], e.value) for e in res.events if e.event_type == T.BEST_TRADE]
    worst = [(e.data["ticker"], e.value) for e in res.events if e.event_type == T.WORST_TRADE]
    # exit order: T2 -209.90 (first trade: worst only, it is not a "best" since it lost), T1 +949.50 (best), T3 +191.10 (neither)
    assert best == [("SPY", pytest.approx(949.5))] and worst == [("IWM", pytest.approx(-209.9))]


def test_month_high_low_events_need_a_prior_observation_in_the_month(res):
    hi = [e for e in res.events if e.event_type == T.NEW_MONTH_HIGH]
    lo = [e for e in res.events if e.event_type == T.NEW_MONTH_LOW]
    # 4 highs (D2, D4, D5, D6); D3's 100_335.10 is above the month's running low (D1's 100_220), so there is no month low
    assert len(hi) == 4 and lo == []


def test_month_low_event_when_equity_falls_below_the_months_running_low():
    frames = {"portfolio_states": daily_states([100_500, 100_100, 99_800]), "position_snapshots": pd.DataFrame(), "trade_ledger": pd.DataFrame(), "closed_trades": pd.DataFrame()}
    lows = [e for e in evaluate(frames, benchmark=False).events if e.event_type == T.NEW_MONTH_LOW]
    assert [e.value for e in lows] == [100_100, 99_800]


def test_events_are_deterministic_and_persistence_is_idempotent(res, tmp_path):
    again = evaluate(golden_frames())
    assert [e.event_id for e in again.events] == [e.event_id for e in res.events]
    path = tmp_path / "events.csv"
    n1 = append_performance_events(path, res.events)
    n2 = append_performance_events(path, again.events)
    assert n1 == len(res.events) and n2 == 0  # re-running an evaluation never duplicates events
    loaded = load_performance_events(path)
    assert len(loaded) == len(res.events) and set(loaded["event_type"]) <= {t.value for t in T}


def test_only_anomalies_alert_and_unfavorable_events_are_plain_log_records(res):
    assert not any(e.alert for e in res.events)  # golden has no anomaly
    unfavorable = {T.NEW_MAX_DRAWDOWN, T.WORST_TRADE, T.NEW_MONTH_LOW}
    assert any(e.event_type in unfavorable for e in res.events) and all(not e.alert for e in res.events if e.event_type in unfavorable)


def test_anomaly_threshold_reuses_the_existing_v1_constant_and_flags_big_moves():
    from apex.execution.anomaly_check import DAILY_PNL_PCT_THRESHOLD
    assert PerformanceConfig().anomaly_return_threshold == DAILY_PNL_PCT_THRESHOLD
    r = evaluate({"portfolio_states": daily_states([100_500, 89_000, 89_500]), "position_snapshots": pd.DataFrame(), "trade_ledger": pd.DataFrame(),
                  "closed_trades": pd.DataFrame()}, benchmark=False)
    anomalies = [e for e in r.events if e.event_type == T.PERFORMANCE_ANOMALY and "daily return" in e.detail]  # (the bare state frame also trips a ledger-vs-trades integrity alert)
    assert len(anomalies) == 1 and anomalies[0].alert and anomalies[0].value == pytest.approx(89_000 / 100_500 - 1)


def test_risk_adjusted_metric_updated_fires_at_each_milestone_reached():
    eq = [100_000 * (1 + 0.001 * (i % 3 - 0.9)) ** 1 for i in range(1, 35)]
    r = evaluate({"portfolio_states": daily_states(eq), "position_snapshots": pd.DataFrame(), "trade_ledger": pd.DataFrame(), "closed_trades": pd.DataFrame()},
                 PerformanceConfig(), benchmark=False)
    updates = [e for e in r.events if e.event_type == T.RISK_ADJUSTED_METRIC_UPDATED]
    assert [e.data["milestone"] for e in updates] == [30]  # 34 days: only the 30-day milestone is reached
    assert updates[0].timestamp == pd.Timestamp(r.equity.daily["last_timestamp"].iloc[29])


def test_integrity_errors_raise_a_performance_anomaly_alert():
    f = golden_frames()
    f["closed_trades"] = f["closed_trades"].iloc[1:]
    r = evaluate(f)
    assert any(e.alert and e.event_type == T.PERFORMANCE_ANOMALY and "integrity" in e.detail for e in r.events)


def test_all_required_event_types_exist():
    required = {"NEW_EQUITY_HIGH", "NEW_MAX_DRAWDOWN", "DRAWDOWN_RECOVERY", "BEST_TRADE", "WORST_TRADE", "NEW_MONTH_HIGH", "NEW_MONTH_LOW",
                "RISK_ADJUSTED_METRIC_UPDATED", "PERFORMANCE_ANOMALY"}
    assert required == {t.value for t in T}
