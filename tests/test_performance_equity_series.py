"""Canonical equity series: daily/cumulative P&L, aggregation rules,
timezone boundaries, duplicates, look-ahead (spec sections 3, 29, 31)."""

import pandas as pd
import pytest

from apex.performance.common import PerformanceConfig
from apex.performance.equity_series import build_equity_series, local_date, parse_utc
from tests.perf_frames import daily_states

CFG = PerformanceConfig()


def _codes(es):
    return {i.code for i in es.issues}


def test_daily_pnl_return_cumulative_and_first_day_base():
    es = build_equity_series(daily_states([101_000, 99_990, 101_989.8]), CFG, initial_equity=100_000)
    d = es.daily
    assert d["equity"].tolist() == [101_000, 99_990, 101_989.8]
    assert d["daily_pnl"].tolist() == pytest.approx([1000, -1010, 1999.8])
    assert d["daily_return"].tolist() == pytest.approx([0.01, -0.01, 0.02])  # first day measured against initial equity
    assert d["cumulative_return"].tolist() == pytest.approx([0.01, -0.0001, 0.019898])
    assert d["drawdown"].tolist() == pytest.approx([0.0, 99_990 / 101_000 - 1, 0.0])
    assert es.initial_equity == 100_000 and not es.issues


def test_initial_equity_is_derived_from_the_ledger_identity_when_not_given():
    es = build_equity_series(daily_states([101_000, 102_000]), CFG)
    assert es.initial_equity == 100_000.0


def test_snapshot_level_record_has_every_required_field():
    es = build_equity_series(daily_states([101_000]), CFG, initial_equity=100_000)
    for col in ("timestamp", "market_timestamp", "equity", "cash", "gross_exposure", "net_exposure", "daily_pnl", "daily_return", "cumulative_return", "drawdown"):
        assert col in es.snapshots.columns, col
    assert es.snapshots["timestamp"].dt.tz is not None


def test_multiple_snapshots_same_day_use_the_last_one_deterministically():
    rows = daily_states([100_500, 100_800, 101_000])
    rows["timestamp"] = ["2024-06-10T14:00:00+00:00", "2024-06-10T17:00:00+00:00", "2024-06-10T20:00:00+00:00"]
    rows["market_timestamp"] = ["2024-06-10T13:59:00+00:00", "2024-06-10T16:59:00+00:00", "2024-06-10T19:59:00+00:00"]
    es = build_equity_series(rows, CFG, initial_equity=100_000)
    assert len(es.snapshots) == 3 and len(es.daily) == 1
    assert es.daily["equity"].iloc[0] == 101_000 and es.daily["snapshot_count"].iloc[0] == 3
    # intraday snapshot-level daily_pnl is measured from the previous close (here: initial equity)
    assert es.snapshots["daily_pnl"].tolist() == pytest.approx([500, 800, 1000])


def test_shuffled_input_is_sorted_and_reported():
    rows = daily_states([101_000, 102_000, 103_000]).iloc[[2, 0, 1]]
    es = build_equity_series(rows, CFG, initial_equity=100_000)
    assert es.daily["equity"].tolist() == [101_000, 102_000, 103_000]
    assert "SNAPSHOTS_OUT_OF_ORDER" in _codes(es)


def test_timezone_boundary_uses_market_local_date_not_utc_midnight():
    rows = daily_states([101_000, 102_000])
    # 02:00Z on Jun 11 is 22:00 EDT on Jun 10 -> belongs to Jun 10 in market time, although the UTC date is Jun 11.
    rows["timestamp"] = ["2024-06-10T15:00:00+00:00", "2024-06-11T02:00:00+00:00"]
    rows["market_timestamp"] = ["2024-06-10T14:59:00+00:00", "2024-06-11T01:59:00+00:00"]
    es = build_equity_series(rows, CFG, initial_equity=100_000)
    assert [str(d.date()) for d in es.daily.index] == ["2024-06-10"]
    assert es.daily["equity"].iloc[0] == 102_000
    # ...while 04:00Z on Jun 11 is 00:00 EDT Jun 11: a new market day
    rows["timestamp"] = ["2024-06-10T15:00:00+00:00", "2024-06-11T04:00:00+00:00"]
    rows["market_timestamp"] = ["2024-06-10T14:59:00+00:00", "2024-06-11T03:59:00+00:00"]
    assert [str(d.date()) for d in build_equity_series(rows, CFG, initial_equity=100_000).daily.index] == ["2024-06-10", "2024-06-11"]


def test_dst_change_shifts_the_day_boundary_correctly():
    # Winter (EST, UTC-5): 04:00Z is still the previous local day (23:00); 05:00Z is midnight local.
    s = parse_utc(pd.Series(["2024-01-16T04:00:00+00:00", "2024-01-16T05:00:00+00:00"]), "t", [])
    assert [str(d.date()) for d in local_date(s, "America/New_York")] == ["2024-01-15", "2024-01-16"]
    # Summer (EDT, UTC-4)
    s = parse_utc(pd.Series(["2024-07-16T03:00:00+00:00", "2024-07-16T04:00:00+00:00"]), "t", [])
    assert [str(d.date()) for d in local_date(s, "America/New_York")] == ["2024-07-15", "2024-07-16"]


def test_naive_timestamps_are_flagged_not_silently_converted():
    rows = daily_states([101_000])
    rows["timestamp"] = ["2024-06-10T20:00:00"]  # no UTC offset
    es = build_equity_series(rows, CFG, initial_equity=100_000)
    assert "NAIVE_TIMESTAMP_ASSUMED_UTC" in _codes(es)


def test_unparseable_timestamps_are_dropped_and_reported():
    rows = daily_states([101_000, 102_000])
    rows.loc[1, "timestamp"] = "not-a-date"
    es = build_equity_series(rows, CFG, initial_equity=100_000)
    assert "UNPARSEABLE_TIMESTAMP" in _codes(es) and len(es.daily) == 1


def test_duplicate_snapshots_are_deduplicated_last_wins():
    rows = daily_states([101_000, 101_000])
    rows.loc[1, "timestamp"] = rows.loc[0, "timestamp"]
    rows.loc[1, "market_timestamp"] = rows.loc[0, "market_timestamp"]
    rows.loc[1, "equity"] = 101_500
    rows.loc[1, "total_pnl"] = 1_500
    es = build_equity_series(rows, CFG, initial_equity=100_000)
    assert len(es.snapshots) == 1 and es.snapshots["equity"].iloc[0] == 101_500
    assert "DUPLICATE_SNAPSHOT" in _codes(es)


def test_lookahead_snapshot_is_excluded_and_flagged():
    rows = daily_states([101_000, 102_000])
    rows.loc[1, "market_timestamp"] = "2024-06-12T20:00:00+00:00"  # market data from AFTER the snapshot's own time
    es = build_equity_series(rows, CFG, initial_equity=100_000)
    assert "LOOKAHEAD_MARKET_TIMESTAMP" in _codes(es)
    assert len(es.snapshots) == 1 and es.daily["equity"].iloc[0] == 101_000


def test_as_of_excludes_future_snapshots():
    rows = daily_states([101_000, 102_000, 103_000])
    es = build_equity_series(rows, CFG, initial_equity=100_000, as_of=pd.Timestamp("2024-06-11T23:00:00Z"))
    assert es.daily["equity"].tolist() == [101_000, 102_000]


def test_equity_identity_violation_is_reported():
    rows = daily_states([101_000, 102_000])
    rows.loc[1, "total_pnl"] = 5_000.0  # ledger says 5000, equity says 2000
    assert "EQUITY_IDENTITY_MISMATCH" in _codes(build_equity_series(rows, CFG, initial_equity=100_000))


def test_multiple_portfolios_are_flagged_never_silently_mixed():
    a, b = daily_states([101_000, 102_000]), daily_states([50_000], portfolio_id="other", initial=50_000)
    es = build_equity_series(pd.concat([a, b], ignore_index=True), CFG, initial_equity=100_000)
    assert "MULTIPLE_PORTFOLIOS" in _codes(es) and es.portfolio_id == "p" and len(es.daily) == 2
    assert build_equity_series(pd.concat([a, b], ignore_index=True), CFG, initial_equity=50_000, portfolio_id="other").daily["equity"].tolist() == [50_000]


def test_empty_and_missing_columns_do_not_fabricate_data():
    assert build_equity_series(pd.DataFrame(), CFG).daily.empty
    es = build_equity_series(pd.DataFrame({"timestamp": ["2024-06-10T20:00:00+00:00"]}), CFG)
    assert "MISSING_COLUMNS" in _codes(es) and es.daily.empty


def test_realized_and_unrealized_columns_are_carried_from_the_ledger():
    rows = daily_states([101_000])
    rows["realized_pnl"], rows["unrealized_pnl"], rows["total_pnl"] = 700.0, 300.0, 1000.0
    es = build_equity_series(rows, CFG, initial_equity=100_000)
    assert (es.daily["realized_pnl"].iloc[0], es.daily["unrealized_pnl"].iloc[0], es.daily["total_pnl"].iloc[0]) == (700.0, 300.0, 1000.0)


def test_parse_utc_preserves_the_input_index_so_filtered_frames_stay_aligned():
    # Regression: parse_utc used to reset the index, so assigning its result back onto a filtered frame
    # (index [1, 2]) shifted values by one row and turned the last row's timestamp into NaT.
    frame = pd.DataFrame({"t": ["2024-06-10T15:00:00+00:00", "2024-06-11T15:00:00+00:00", "2024-06-12T15:00:00+00:00"]}).iloc[1:]
    parsed = parse_utc(frame["t"], "t", [])
    assert list(parsed.index) == [1, 2] and parsed.notna().all()
    frame["t"] = parsed
    assert frame["t"].iloc[1] == pd.Timestamp("2024-06-12T15:00:00Z")
