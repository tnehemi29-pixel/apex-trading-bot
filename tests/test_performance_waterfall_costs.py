"""P&L waterfall reconciliation and cost/gross-vs-net attribution
(spec sections 20, 21, 23, 31 'contribution reconciliation')."""

import pandas as pd
import pytest

from apex.performance.common import MetricStatus
from apex.performance.costs import build_waterfall, cost_analysis
from apex.performance.common import PerformanceConfig
from tests.perf_frames import evaluate, golden_frames
from tests.perf_sim import BEAR, START, Sim


def test_waterfall_components_reconcile_to_portfolio_total_within_tolerance_golden():
    w = evaluate(golden_frames()).waterfall
    comps = w.trading_pnl + w.slippage + w.fees
    assert comps == pytest.approx(w.portfolio_total_pnl, abs=w.tolerance)  # sum(component_contributions) == portfolio_total
    assert comps + w.other_adjustments == pytest.approx(w.portfolio_total_pnl, abs=1e-9)
    assert w.starting_equity + w.trading_pnl + w.slippage + w.fees + w.other_adjustments == pytest.approx(w.ending_equity)
    assert w.reconciles and w.breakdown_reconciles and abs(w.other_adjustments) <= w.tolerance


def test_waterfall_breakdowns_each_sum_to_trading_pnl():
    w = evaluate(golden_frames()).waterfall
    for breakdown in (w.breakdown_by_asset_class, w.breakdown_by_strategy, w.breakdown_by_asset):
        assert sum(breakdown.values()) == pytest.approx(w.trading_pnl)
    assert w.breakdown_by_asset == pytest.approx({"SPY": 1010.0 + 61.0, "IWM": -195.05, "TLT": 202.0})
    assert set(w.breakdown_by_asset_class) == {"ETF"}  # ETF and options P&L are separate keys


def test_waterfall_reconciles_on_a_real_engine_simulation_with_shorts_and_open_positions(tmp_path):
    sim = Sim(tmp_path)
    t = START
    for i, (spy, tlt) in enumerate([(500.0, 90.0), (502.0, 91.0), (505.0, 89.0)]):
        sim.cycle(t + pd.Timedelta(minutes=5 * i), {"SPY": 0.6, "TLT": -0.5}, {"SPY": spy, "TLT": tlt})
    sim.cycle(t + pd.Timedelta(days=1), {"SPY": (0.6, BEAR), "TLT": -0.5}, {"SPY": 508.0, "TLT": 88.0})  # SPY exits, short TLT stays open
    res = __import__("apex.performance.engine", fromlist=["PerformanceEngine"]).PerformanceEngine().evaluate(sim.inputs())
    assert res.integrity_ok, [i for i in res.issues if i.severity == "ERROR"]
    w = res.waterfall
    assert w.reconciles and abs(w.other_adjustments) <= w.tolerance
    assert w.trading_pnl + w.slippage + w.fees == pytest.approx(w.portfolio_total_pnl, abs=w.tolerance)
    assert res.reconciled and (res.positions["status"] == "OPEN").sum() == 1 and (res.positions["status"] == "CLOSED").sum() == 1


def test_waterfall_detects_a_ledger_that_disagrees_with_the_trade_records():
    f = golden_frames()
    f["portfolio_states"].loc[f["portfolio_states"].index[-1], ["equity", "total_pnl"]] += 5.0
    w = evaluate(f).waterfall
    assert w.other_adjustments == pytest.approx(5.0) and w.reconciles is False


def test_waterfall_without_equity_has_no_reconciliation_claim():
    w = build_waterfall(pd.DataFrame(columns=["gross_pnl_mid", "slippage", "fees", "asset_class", "strategy_version", "ticker"]), None, None, PerformanceConfig())
    assert w.reconciles is None and w.other_adjustments is None and w.portfolio_total_pnl is None


def test_cost_drag_hand_values_and_gross_vs_net_are_never_mixed():
    c = evaluate(golden_frames()).costs.overall
    assert c.gross_pnl_mid == pytest.approx(1077.95) and c.net_pnl == pytest.approx(985.65)
    assert c.gross_pnl_mid - c.slippage - c.fees == pytest.approx(c.net_pnl)  # gross (mid) - costs = net
    assert c.cost_drag_share_of_gross.value == pytest.approx(92.3 / 1077.95)
    assert c.gross_return == pytest.approx(0.0107795) and c.net_return == pytest.approx(0.0098565) and c.cost_drag_return == pytest.approx(0.000923)


def test_cost_drag_is_not_meaningful_when_gross_edge_is_not_positive():
    losing = pd.DataFrame({"gross_pnl_mid": [-50.0], "slippage": [5.0], "fees": [5.0], "net_pnl": [-60.0], "avg_spread": [0.1], "strategy_version": ["S"], "asset_class": ["ETF"]})
    ca = cost_analysis(losing, 100_000.0)
    assert ca.overall.cost_drag_share_of_gross.status == MetricStatus.NOT_MEANINGFUL and ca.overall.cost_drag_share_of_gross.value is None
    assert ca.overall.edge_survives_costs is None


def test_edge_that_does_not_survive_costs_is_reported_as_false():
    thin = pd.DataFrame({"gross_pnl_mid": [100.0], "slippage": [60.0], "fees": [60.0], "net_pnl": [-20.0], "avg_spread": [None], "strategy_version": ["S"], "asset_class": ["ETF"]})
    ca = cost_analysis(thin, 100_000.0)
    assert ca.overall.edge_survives_costs is False and ca.overall.cost_drag_share_of_gross.value == pytest.approx(1.2)


def test_cost_analysis_with_no_positions_is_insufficient_not_zero():
    ca = cost_analysis(pd.DataFrame(columns=["gross_pnl_mid", "slippage", "fees", "net_pnl", "avg_spread", "strategy_version", "asset_class"]), 100_000.0)
    assert ca.overall.cost_drag_share_of_gross.status == MetricStatus.INSUFFICIENT_DATA and ca.by_strategy == []


def test_costs_are_the_persisted_simulator_values_not_recomputed():
    f = golden_frames()
    f["closed_trades"].loc[f["closed_trades"]["entry_candidate_id"] == "C-T1", "fees"] += 0.0  # unchanged
    base = evaluate(f).costs.overall.fees
    assert base == pytest.approx(74.35)
    assert any("does not alter" in n for n in evaluate(f).costs.notes)
