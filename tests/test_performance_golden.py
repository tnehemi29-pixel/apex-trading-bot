"""Golden-portfolio regression test (spec section 32). The fixture's
expected values were worked out by hand and asserted against an independent
mini-ledger in tests/fixtures/generate_golden_portfolio.py -- the engine is
never used to produce them. Metric expectations that need a formula
(Sharpe, Sortino, beta, ...) are recomputed here with plain numpy so the test
is an independent check of the engine's implementation, not a copy of it.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from apex.performance.common import MetricConfig, MetricStatus, PerformanceConfig
from apex.performance.engine import PerformanceEngine, PerformanceInputs

FIXTURE = json.loads((Path(__file__).parent / "fixtures" / "golden_portfolio.json").read_text())
EXP = FIXTURE["expected"]
CFG = PerformanceConfig(metrics=MetricConfig(min_obs_volatility=5, min_obs_risk_adjusted=5, min_obs_annualized=5, min_obs_beta=5, min_trades_distribution=3,
                                              min_trades_bootstrap=3), bootstrap_resamples=200)
CLOSES = pd.Series(FIXTURE["benchmark_spy_closes"])
CLOSES.index = pd.to_datetime(CLOSES.index)


@pytest.fixture(scope="module")
def result():
    inputs = PerformanceInputs(
        portfolio_states=pd.DataFrame(FIXTURE["portfolio_states"]), position_snapshots=pd.DataFrame(FIXTURE["position_snapshots"]),
        trade_ledger=pd.DataFrame(FIXTURE["trade_ledger"]), closed_trades=pd.DataFrame(FIXTURE["closed_trades"]),
        benchmark_closes={"SPY": CLOSES}, initial_equity=FIXTURE["initial_cash"],
    )
    return PerformanceEngine(CFG).evaluate(inputs)


def test_fixture_and_engine_are_clean(result):
    assert result.integrity_ok, [i for i in result.issues if i.severity == "ERROR"]
    assert result.reconciled
    assert result.reconciliation["difference"] == pytest.approx(0.0, abs=1e-6)


def test_equity_series_and_pnl(result):
    daily = result.equity.daily
    assert [str(d.date()) for d in daily.index] == list(EXP["daily_equity"])
    assert daily["equity"].tolist() == pytest.approx(list(EXP["daily_equity"].values()))
    assert daily["daily_pnl"].tolist() == pytest.approx(list(EXP["daily_pnl"].values()), abs=1e-6)
    assert result.ending_equity == pytest.approx(EXP["ending_equity"])
    assert result.metrics["total_return"].value == pytest.approx(EXP["total_return"], abs=1e-12)
    # cumulative_return column equals equity/initial - 1 on every day
    assert daily["cumulative_return"].tolist() == pytest.approx([e / 100_000 - 1 for e in EXP["daily_equity"].values()])


def test_returns_metrics_match_independent_numpy(result):
    eq = np.array([100_000.0] + list(EXP["daily_equity"].values()))
    r = eq[1:] / eq[:-1] - 1
    sharpe = r.mean() / r.std(ddof=1) * np.sqrt(252)
    neg = r[r < 0]
    sortino = r.mean() / neg.std(ddof=1) if len(neg) > 1 else None
    assert result.metrics["sharpe_ratio"].value == pytest.approx(sharpe)
    assert result.metrics["volatility"].value == pytest.approx(r.std(ddof=1))
    assert result.metrics["annualized_volatility"].value == pytest.approx(r.std(ddof=1) * np.sqrt(252))
    assert result.metrics["annualized_return"].value == pytest.approx((eq[-1] / eq[0]) ** (252 / len(r)) - 1)
    # only ONE negative daily return in the golden series => downside deviation undefined (needs >= 2), never a made-up number
    assert sortino is None
    assert result.metrics["sortino_ratio"].status == MetricStatus.UNDEFINED and result.metrics["sortino_ratio"].value is None


def test_drawdown(result):
    dd = result.drawdowns
    assert dd.max_drawdown == pytest.approx(EXP["max_drawdown"])
    assert result.metrics["maximum_drawdown"].value == pytest.approx(EXP["max_drawdown"])
    ep = dd.episodes[0]
    assert dd.episode_count == 1 and dd.recovery_rate == 1.0
    assert str(ep.peak_timestamp.date()) == EXP["drawdown_peak_date"]
    assert str(ep.trough_timestamp.date()) == EXP["drawdown_trough_date"]
    assert str(ep.recovery_timestamp.date()) == EXP["drawdown_recovery_date"]
    assert ep.trough_equity == pytest.approx(100335.10) and ep.peak_equity == pytest.approx(100360.60)
    assert dd.current_drawdown == 0.0


def test_trade_metrics(result):
    m = result.metrics
    assert m["trade_count"].value == EXP["trade_count"]  # T1,T2,T3 closed; O1 still open
    assert m["win_rate"].value == pytest.approx(EXP["win_rate"])
    assert m["profit_factor"].value == pytest.approx(EXP["profit_factor"])
    assert m["average_win"].value == pytest.approx(EXP["average_win"])
    assert m["average_loss"].value == pytest.approx(EXP["average_loss"])
    assert m["largest_win"].value == pytest.approx(EXP["largest_win"])
    assert m["largest_loss"].value == pytest.approx(EXP["largest_loss"])
    # T1 held 2 days + 1h, T2 1d+1h, T3 2d+1h
    assert m["average_holding_period"].value == pytest.approx((2 * 86400 + 3600 + 86400 + 3600 + 2 * 86400 + 3600) / 3)


def test_trade_level_attribution(result):
    pos = result.positions.set_index("position_key")
    for key, net in EXP["net_pnl_by_trade"].items():
        assert pos.loc[key, "net_pnl"] == pytest.approx(net, abs=1e-9)
    assert pos.loc["C-O1", "status"] == "OPEN" and pos.loc["C-T1", "status"] == "CLOSED"
    t1 = pos.loc["C-T1"]
    assert (t1["gross_pnl_mid"], t1["slippage"], t1["fees"]) == pytest.approx((1010.0, 10.0, 50.5))
    assert t1["return_pct"] == pytest.approx(949.5 / (500.0 * 100))


@pytest.mark.parametrize("dim,key", [
    ("asset", "net_pnl_by_asset"), ("asset_class", "net_pnl_by_asset_class"), ("strategy", "net_pnl_by_strategy"),
    ("regime", "net_pnl_by_regime"), ("version", "net_pnl_by_version"),
])
def test_attribution_by_dimension(result, dim, key):
    got = {r.group: r.net_pnl for r in result.attribution[dim].rows}
    for group, expected in EXP[key].items():
        assert got[group] == pytest.approx(expected, abs=1e-9), (dim, group)
    assert result.attribution[dim].reconciles
    assert result.attribution[dim].total_net_pnl == pytest.approx(EXP["total_pnl"])


def test_costs(result):
    c = result.costs.overall
    assert c.gross_pnl_mid == pytest.approx(EXP["gross_pnl_mid"])
    assert c.slippage == pytest.approx(EXP["slippage"]) and c.fees == pytest.approx(EXP["fees"])
    assert c.transaction_costs == pytest.approx(EXP["transaction_costs"])
    assert c.net_pnl == pytest.approx(EXP["total_pnl"])
    assert c.cost_drag_share_of_gross.value == pytest.approx(EXP["cost_drag_share_of_gross"])
    assert c.edge_survives_costs is True


def test_waterfall_matches_hand_numbers(result):
    w = result.waterfall
    e = EXP["waterfall"]
    assert w.starting_equity == e["starting_equity"] and w.ending_equity == pytest.approx(e["ending_equity"])
    assert w.trading_pnl == pytest.approx(e["trading_pnl"]) and w.slippage == pytest.approx(e["slippage"]) and w.fees == pytest.approx(e["fees"])
    assert w.other_adjustments == pytest.approx(e["other_adjustments"], abs=1e-6)
    assert w.reconciles and w.breakdown_reconciles
    assert w.components_sum == pytest.approx(w.portfolio_total_pnl)


def test_benchmark_comparison(result):
    b = result.benchmarks["SPY"]
    eq = np.array([100_000.0] + list(EXP["daily_equity"].values()))
    p = eq[1:] / eq[:-1] - 1
    c = CLOSES.to_numpy()
    bench = c[1:] / c[:-1] - 1
    assert b.aligned_days == 6 and b.coverage == 1.0
    assert b.metrics["benchmark_return"].value == pytest.approx(np.prod(1 + bench) - 1)
    assert b.metrics["benchmark_return"].value == pytest.approx(508 / 500 - 1)  # 500 -> 508 compounded
    assert b.metrics["portfolio_return"].value == pytest.approx(EXP["total_return"])
    assert b.metrics["excess_return"].value == pytest.approx(EXP["total_return"] - (508 / 500 - 1))
    assert b.metrics["beta"].value == pytest.approx(np.cov(p, bench, ddof=1)[0, 1] / np.var(bench, ddof=1))
    assert b.metrics["correlation"].value == pytest.approx(np.corrcoef(p, bench)[0, 1])
    assert b.metrics["tracking_difference"].value == pytest.approx((p - bench).mean())
    assert "alpha" not in b.metrics


def test_concentration_matches_hand_numbers(result):
    trade = result.concentration["trade"]
    assert trade.top1.key == "C-T1" and trade.top1.share_of_total_pnl == pytest.approx(949.5 / 985.65)
    assert trade.top5_share_of_total_pnl == pytest.approx(1.0)  # only 4 positions: the top 5 hold everything
    asset = result.concentration["asset"]
    assert asset.top1.key == "SPY" and asset.top1.share_of_total_pnl == pytest.approx((949.5 + 54.95) / 985.65)
    assert asset.top1.share_of_gross_profit == pytest.approx((949.5 + 54.95) / (949.5 + 54.95 + 191.1))


def test_provenance_unclassified_without_config(result):
    assert set(result.metrics_by_research_label) == {"UNCLASSIFIED"}
    assert set(result.positions["research_label"]) == {"UNCLASSIFIED"}


def test_version_attribution_and_change_recorded(result):
    assert result.versions["strategy_versions"] == ["APEX-V1"] and result.versions["model_versions"] == ["m1", "m2"]
    assert any(i.code == "VERSION_CHANGE" for i in result.issues)
    rows = result.attribution["version"].by_group()
    assert rows["APEX-V1 / m1"].closed_count == 2 and rows["APEX-V1 / m2"].closed_count == 1


def test_evaluation_is_deterministic(result):
    again = PerformanceEngine(CFG).evaluate(PerformanceInputs(
        portfolio_states=pd.DataFrame(FIXTURE["portfolio_states"]), position_snapshots=pd.DataFrame(FIXTURE["position_snapshots"]),
        trade_ledger=pd.DataFrame(FIXTURE["trade_ledger"]), closed_trades=pd.DataFrame(FIXTURE["closed_trades"]),
        benchmark_closes={"SPY": CLOSES}, initial_equity=FIXTURE["initial_cash"]))
    from apex.performance.engine import result_to_dict
    assert result_to_dict(again) == result_to_dict(result)
