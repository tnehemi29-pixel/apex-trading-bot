"""Attribution by strategy/asset/asset-class/regime/trade/cost, buckets,
provenance and version attribution (spec sections 6-11, 18-19, 31)."""

import dataclasses

import pandas as pd
import pytest

from apex.performance.attribution import HOLDING_BUCKETS, UNBUCKETED, edges_bucket, holding_bucket
from apex.performance.common import MetricStatus, PerformanceConfig
from apex.performance.provenance import ResearchLabel, ResearchPeriod, classify, validate_periods
from tests.perf_frames import LOW_CFG, evaluate, golden_frames


@pytest.fixture(scope="module")
def res():
    return evaluate(golden_frames())


# ------------------------------------------------------------ strategy / asset / class / regime / trade
def test_strategy_attribution_hand_values(res):
    row = res.attribution["strategy"].by_group()["APEX-V1"]
    assert row.net_pnl == pytest.approx(985.65) and row.position_count == 4 and row.closed_count == 3 and row.open_count == 1
    assert row.realized_net == pytest.approx(949.5 - 209.9 + 191.1)  # = 930.70
    assert row.unrealized_net == pytest.approx(54.95)
    assert row.win_rate.value == pytest.approx(2 / 3) and row.profit_factor.value == pytest.approx(1140.6 / 209.9)
    assert row.average_trade.value == pytest.approx((949.5 - 209.9 + 191.1) / 3)
    assert row.return_contribution == pytest.approx(985.65 / 100_000)
    assert row.share_of_total_pnl == pytest.approx(1.0)
    assert row.capital_used == pytest.approx(500 * 100 + 200 * 50 + 90 * 100 + 505 * 20)
    assert row.capital_efficiency == pytest.approx(985.65 / row.capital_used)


def test_asset_attribution_covers_expected_assets_even_without_trades(res):
    rows = res.attribution["asset"].by_group()
    for asset in ("SPY", "IWM", "VEA", "XLF", "TLT", "IEF", "SHY", "AGG"):
        assert asset in rows
    assert rows["SPY"].net_pnl == pytest.approx(949.5 + 54.95) and rows["SPY"].position_count == 2 and rows["SPY"].open_count == 1
    assert rows["IWM"].net_pnl == pytest.approx(-209.90) and rows["TLT"].net_pnl == pytest.approx(191.10)
    xlf = rows["XLF"]  # no trades: P&L is 0 because nothing happened, statistics are INSUFFICIENT_DATA (never a fake 0%)
    assert xlf.net_pnl == 0.0 and xlf.position_count == 0 and xlf.win_rate.value is None and xlf.win_rate.status == MetricStatus.INSUFFICIENT_DATA
    assert "no positions" in xlf.note


def test_asset_class_attribution_keeps_etf_options_and_cash_separate(res):
    rows = res.attribution["asset_class"].by_group()
    assert set(rows) == {"ETF", "OPTION", "CASH"}
    assert rows["ETF"].net_pnl == pytest.approx(985.65) and rows["OPTION"].net_pnl == 0.0 and rows["OPTION"].position_count == 0
    assert rows["CASH"].net_pnl == 0.0 and "not modeled" in rows["CASH"].note
    assert rows["CASH"].exposure > 0 and rows["ETF"].exposure > 0 and rows["OPTION"].exposure == 0.0
    assert res.attribution["asset_class"].reconciles


def test_regime_attribution_uses_the_stored_entry_regime(res):
    rows = res.attribution["regime"].by_group()
    assert rows["Bull / Low Vol"].net_pnl == pytest.approx(949.5 - 209.9 + 54.95)
    assert rows["Bear / Low Vol"].net_pnl == pytest.approx(191.10) and rows["Bear / Low Vol"].closed_count == 1
    combo = res.attribution["regime_by_asset"].by_group()
    assert combo["Bull / Low Vol | SPY"].net_pnl == pytest.approx(949.5 + 54.95) and combo["Bear / Low Vol | TLT"].net_pnl == pytest.approx(191.1)
    assert res.attribution["regime_by_strategy"].by_group()["Bear / Low Vol | APEX-V1"].net_pnl == pytest.approx(191.1)


def test_direction_and_exit_reason_dimensions(res):
    d = res.attribution["direction"].by_group()
    assert d["short"].net_pnl == pytest.approx(191.1) and d["long"].net_pnl == pytest.approx(985.65 - 191.1)
    er = res.attribution["exit_reason"].by_group()
    assert er["REGIME_CHANGE"].closed_count == 3 and er["NOT_CLOSED"].net_pnl == pytest.approx(54.95)


def test_every_dimension_reconciles_to_the_portfolio_total(res):
    for dim, table in res.attribution.items():
        assert table.total_net_pnl == pytest.approx(985.65), dim
        assert table.reconciles, dim


def test_group_sleeve_paths_add_up_to_portfolio_total_pnl_each_day(res):
    daily_total = res.equity.daily["total_pnl"]
    for dim in ("strategy", "asset", "asset_class", "regime"):
        assert res.group_paths[dim].sum(axis=1).tolist() == pytest.approx(daily_total.tolist(), abs=0.02), dim


def test_drawdown_window_contribution_explains_the_portfolio_drawdown(res):
    rows = res.attribution["asset"].by_group()
    # portfolio drawdown window D2 -> D3 lost 25.50 in equity: IWM realized -209.90 (D2), SPY realized... compute per asset from paths
    total = sum(r.drawdown_window_contribution for r in rows.values() if r.drawdown_window_contribution is not None)
    assert total == pytest.approx(100_335.10 - 100_360.60)
    assert rows["TLT"].drawdown_window_contribution == pytest.approx((-404.5) - 95.5)  # short TLT marked against us: 95.50 -> -404.50


def test_sleeve_sharpe_is_insufficient_below_minimum_observations(res):
    from apex.performance.common import MetricConfig
    strict = evaluate(golden_frames(), PerformanceConfig(metrics=MetricConfig()))  # default: 30 observations
    assert strict.attribution["strategy"].rows[0].sharpe.status == MetricStatus.INSUFFICIENT_DATA
    assert strict.metrics["sharpe_ratio"].value is None


def test_trade_level_record_has_every_required_field(res):
    row = res.positions[res.positions["position_key"] == "C-T1"].iloc[0]
    for field in ("entry_timestamp", "exit_timestamp", "ticker", "asset_class", "strategy_id", "direction", "quantity_closed", "entry_price", "exit_price",
                  "gross_pnl_mid", "fees", "slippage", "net_pnl", "return_pct", "holding_seconds", "regime_at_entry", "regime_at_exit", "signal_strength", "confidence"):
        assert field in row.index and pd.notna(row[field]), field
    assert row["strategy_id"] == "APEX-V1" and row["regime_at_exit"] == "Bear / Low Vol" and row["signal_strength"] == pytest.approx(0.6)
    assert row["exit_price"] == pytest.approx(510.0) and row["quantity_closed"] == 100 and row["confidence"] == pytest.approx(0.9)


def test_cost_attribution_by_strategy_and_asset_class(res):
    strat = {r.group: r for r in res.costs.by_strategy}["APEX-V1"]
    klass = {r.group: r for r in res.costs.by_asset_class}["ETF"]
    for row in (strat, klass):
        assert (row.gross_pnl_mid, row.slippage, row.fees, row.net_pnl) == pytest.approx((1077.95, 17.95, 74.35, 985.65))
        assert row.gross_return == pytest.approx(1077.95 / 100_000) and row.net_return == pytest.approx(985.65 / 100_000)
        assert row.cost_drag_return == pytest.approx(92.3 / 100_000) and row.edge_survives_costs is True
        assert row.avg_spread == pytest.approx(0.2)


# ------------------------------------------------------------ buckets
def test_signal_buckets_have_no_default_edges_and_never_invent_boundaries(res):
    assert set(res.positions["signal_bucket"]) == {UNBUCKETED} and set(res.positions["confidence_bucket"]) == {UNBUCKETED}
    assert set(res.attribution["signal_strength"].by_group()) == {UNBUCKETED}
    assert PerformanceConfig().signal_strength_edges == () and PerformanceConfig().confidence_edges == ()


def test_configured_edges_bucket_signal_strength_and_confidence():
    cfg = PerformanceConfig(metrics=LOW_CFG.metrics, signal_strength_edges=(0.35, 0.55), confidence_edges=(0.45,), bootstrap_resamples=50)
    r = evaluate(golden_frames(), cfg)
    sig = r.attribution["signal_strength"].by_group()
    # |signal|: T1 0.6, T2 0.3, T3 0.4, O1 0.5
    assert sig[">= 0.55"].net_pnl == pytest.approx(949.5)
    assert sig["< 0.35"].net_pnl == pytest.approx(-209.9)
    assert sig["0.35 to < 0.55"].net_pnl == pytest.approx(191.1 + 54.95)
    conf = r.attribution["confidence"].by_group()  # confidences 0.9, 0.4, 0.5, 0.8
    assert conf["< 0.45"].net_pnl == pytest.approx(-209.9) and conf[">= 0.45"].net_pnl == pytest.approx(949.5 + 191.1 + 54.95)
    assert set(r.attribution["forecast_volatility"].by_group()) == {UNBUCKETED}


def test_edges_bucket_boundaries_are_half_open_and_nan_is_unavailable():
    assert edges_bucket(0.35, (0.35, 0.55)) == "0.35 to < 0.55" and edges_bucket(0.3499, (0.35, 0.55)) == "< 0.35"
    assert edges_bucket(0.55, (0.35, 0.55)) == ">= 0.55" and edges_bucket(float("nan"), (0.35,)) == "UNAVAILABLE"
    assert edges_bucket(0.4, ()) == UNBUCKETED
    assert edges_bucket(0.4, (0.55, 0.35)) == "0.35 to < 0.55"  # unsorted config is normalized


@pytest.mark.parametrize("seconds,label", [
    (0, "<1h"), (3599, "<1h"), (3600, "1h to <4h"), (4 * 3600 - 1, "1h to <4h"), (4 * 3600, "4h to <1d"), (86399, "4h to <1d"),
    (86400, "1d to 3d"), (4 * 86400 - 1, "1d to 3d"), (4 * 86400, "4d to 7d"), (8 * 86400 - 1, "4d to 7d"), (8 * 86400, "8d to 19d"),
    (20 * 86400 - 1, "8d to 19d"), (20 * 86400, "20d+"), (400 * 86400, "20d+"),
])
def test_holding_period_buckets_are_fixed_and_half_open(seconds, label):
    assert holding_bucket(seconds, False) == label


def test_holding_bucket_edge_cases_and_bucket_table_is_contiguous():
    assert holding_bucket(float("nan"), False) == "UNAVAILABLE" and holding_bucket(5.0, True) == "OPEN"
    for (_, _, hi), (_, lo, _) in zip(HOLDING_BUCKETS, HOLDING_BUCKETS[1:]):
        assert hi == lo


def test_holding_period_attribution_on_golden(res):
    rows = res.attribution["holding_period"].by_group()
    # T1 = 2d+1h, T2 = 1d+1h, T3 = 2d+1h -> all "1d to 3d"; O1 open
    assert rows["1d to 3d"].closed_count == 3 and rows["1d to 3d"].net_pnl == pytest.approx(930.70)
    assert rows["OPEN"].position_count == 1 and rows["OPEN"].closed_count == 0


# ------------------------------------------------------------ provenance and versions
PERIODS = (
    ResearchPeriod(ResearchLabel.OUT_OF_SAMPLE, pd.Timestamp("2024-06-01", tz="UTC"), pd.Timestamp("2024-06-12", tz="UTC"), "test-registry"),
    ResearchPeriod(ResearchLabel.PROSPECTIVE_PAPER, pd.Timestamp("2024-06-12", tz="UTC"), None, "test-registry"),
)


def test_research_labels_come_only_from_configuration_and_are_never_blended():
    cfg = PerformanceConfig(metrics=LOW_CFG.metrics, research_periods=PERIODS, bootstrap_resamples=50)
    r = evaluate(golden_frames(), cfg)
    labels = r.positions.set_index("position_key")["research_label"].to_dict()
    assert labels == {"C-T1": "OUT_OF_SAMPLE", "C-T2": "OUT_OF_SAMPLE", "C-T3": "OUT_OF_SAMPLE", "C-O1": "PROSPECTIVE_PAPER"}
    by = r.metrics_by_research_label
    assert set(by) == {"OUT_OF_SAMPLE", "PROSPECTIVE_PAPER"}
    assert by["OUT_OF_SAMPLE"]["observation_days"] == 2 and by["PROSPECTIVE_PAPER"]["observation_days"] == 4  # split on the day boundary
    assert by["OUT_OF_SAMPLE"]["closed_trades"] == 3 and by["PROSPECTIVE_PAPER"]["closed_trades"] == 0
    assert by["OUT_OF_SAMPLE"]["metrics"]["win_rate"].value == pytest.approx(2 / 3)
    assert by["PROSPECTIVE_PAPER"]["metrics"]["win_rate"].value is None  # no closed trades => unavailable, not 0
    assert r.attribution["research_period"].by_group()["OUT_OF_SAMPLE"].net_pnl == pytest.approx(930.70)


def test_unmatched_and_ambiguous_timestamps_are_unclassified():
    assert classify(pd.Timestamp("2020-01-01", tz="UTC"), PERIODS) == ResearchLabel.UNCLASSIFIED
    assert classify(pd.Timestamp("2024-06-12", tz="UTC"), PERIODS) == ResearchLabel.PROSPECTIVE_PAPER  # end is exclusive
    assert classify(pd.NaT, PERIODS) == ResearchLabel.UNCLASSIFIED
    assert classify(pd.Timestamp("2024-06-05"), PERIODS) == ResearchLabel.UNCLASSIFIED  # naive: refuse to guess
    overlapping = PERIODS + (ResearchPeriod(ResearchLabel.VALIDATION, pd.Timestamp("2024-06-05", tz="UTC"), pd.Timestamp("2024-06-15", tz="UTC")),)
    assert classify(pd.Timestamp("2024-06-06", tz="UTC"), overlapping) == ResearchLabel.UNCLASSIFIED
    assert any(i.code == "RESEARCH_PERIOD_OVERLAP" for i in validate_periods(overlapping))
    assert not validate_periods(PERIODS[:1])


def test_periods_are_frozen_so_history_cannot_be_reclassified():
    with pytest.raises(dataclasses.FrozenInstanceError):
        PERIODS[0].label = ResearchLabel.TRAINING  # type: ignore[misc]


def test_version_comparison_does_not_rewrite_history(res):
    v = res.attribution["version"].by_group()
    assert v["APEX-V1 / m1"].net_pnl == pytest.approx(949.5 - 209.9 + 54.95) and v["APEX-V1 / m2"].net_pnl == pytest.approx(191.1)
    # T3 (m2) keeps its entry-time version even though later trades used m1
    pos = res.positions.set_index("position_key")
    assert pos.loc["C-T3", "model_version"] == "m2" and pos.loc["C-O1", "model_version"] == "m1"
