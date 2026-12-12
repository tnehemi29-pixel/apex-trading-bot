"""Drawdown engine (spec section 12): deterministic episode records."""

import pandas as pd
import pytest

from apex.performance.drawdown import analyze_drawdowns


def _eq(values, start="2024-06-10"):
    return pd.Series(values, index=pd.bdate_range(start, periods=len(values)), dtype=float)


def test_single_recovered_episode_hand_values():
    dd = analyze_drawdowns(_eq([110, 99, 105, 110, 121]), initial_equity=100)
    assert dd.episode_count == 1 and dd.recovered_count == 1 and dd.recovery_rate == 1.0
    e = dd.episodes[0]
    assert (e.peak_equity, e.trough_equity) == (110, 99) and e.drawdown == pytest.approx(-0.1)
    assert e.peak_timestamp == pd.Timestamp("2024-06-10") and e.trough_timestamp == pd.Timestamp("2024-06-11")
    assert e.recovery_timestamp == pd.Timestamp("2024-06-13") and e.recovered
    assert e.drawdown_duration_observations == 3 and e.recovery_duration_observations == 2
    assert e.drawdown_duration_days == 3 and e.recovery_duration_days == 2
    assert dd.max_drawdown == pytest.approx(-0.1) and dd.current_drawdown == 0.0


def test_ongoing_drawdown_has_no_recovery():
    dd = analyze_drawdowns(_eq([100, 120, 108, 102]), initial_equity=100)
    e = dd.episodes[0]
    assert not e.recovered and e.recovery_timestamp is None and e.recovery_duration_observations is None
    assert e.trough_equity == 102 and dd.current_drawdown == pytest.approx(102 / 120 - 1)
    assert dd.recovery_rate == 0.0 and e.drawdown_duration_observations == 2


def test_multiple_episodes_largest_vs_longest_and_recovery_rate():
    # ep1: 100->90->100 (-10%, 2 obs); ep2: 120 peak ->115->112->108->120 (-10% too? no: 108/120-1 = -10%); use distinct depths
    values = [100, 90, 100, 120, 118, 117, 116, 115, 121, 100]
    dd = analyze_drawdowns(_eq(values), initial_equity=100)
    assert dd.episode_count == 3
    assert dd.largest.trough_equity == 90 or dd.largest.trough_equity == 100  # largest depth is the last episode: 100/121-1 = -17.4%
    assert dd.largest.drawdown == pytest.approx(100 / 121 - 1)
    assert dd.longest.drawdown_duration_observations == max(e.drawdown_duration_observations for e in dd.episodes)
    assert dd.recovered_count == 2 and dd.recovery_rate == pytest.approx(2 / 3)
    # deterministic: same input, same records
    assert analyze_drawdowns(_eq(values), initial_equity=100).episodes == dd.episodes


def test_drawdown_below_initial_equity_from_the_first_observation():
    dd = analyze_drawdowns(_eq([95, 90, 100]), initial_equity=100)
    e = dd.episodes[0]
    assert e.peak_timestamp is None and e.peak_equity == 100 and e.trough_equity == 90
    assert e.recovered and e.recovery_timestamp == pd.Timestamp("2024-06-12")
    assert dd.max_drawdown == pytest.approx(-0.1)


def test_monotonic_rise_has_no_drawdown_but_reports_zero_not_none():
    dd = analyze_drawdowns(_eq([101, 102, 103]), initial_equity=100)
    assert dd.episode_count == 0 and dd.max_drawdown == 0.0 and dd.recovery_rate is None and dd.largest is None


def test_empty_series_returns_empty_analysis():
    dd = analyze_drawdowns(pd.Series(dtype=float))
    assert dd.episode_count == 0 and dd.max_drawdown is None


def test_without_initial_equity_the_first_observation_is_the_first_peak():
    dd = analyze_drawdowns(_eq([100, 90, 100]))
    assert dd.episodes[0].peak_timestamp == pd.Timestamp("2024-06-10") and dd.max_drawdown == pytest.approx(-0.1)


def test_series_columns_are_consistent():
    dd = analyze_drawdowns(_eq([110, 99, 105]), initial_equity=100)
    assert dd.series["peak"].tolist() == [110, 110, 110]
    assert dd.series["drawdown"].tolist() == pytest.approx([0.0, -0.1, 105 / 110 - 1])
