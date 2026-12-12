"""Cost attribution, gross-vs-net comparison and the P&L waterfall
(spec sections 20, 21, 23).

Vocabulary (never mixed -- every figure carries its basis in its name):
  gross_pnl_mid   P&L had every fill happened at the expected (mid/last)
                  price: the strategy's edge before ANY execution cost.
  slippage        dollars lost between the expected price and the simulated
                  fill price, entry and exit (under the AGGRESSOR
                  assumption this already contains the crossed half-spread;
                  it is NOT added to the spread figure again).
  fees            simulated commissions/fees, entry and exit (5 bps in the
                  current execution model). Costs are read as persisted;
                  this module never changes a cost assumption.
  net_pnl         gross_pnl_mid - slippage - fees  (what the ledger books).
  cost_drag       (slippage + fees) as a fraction of |gross_pnl_mid| when
                  gross > 0; also expressed as return points on initial
                  equity. Undefined (NOT_MEANINGFUL) when gross <= 0.

Waterfall:
    starting equity
      + trading P&L (gross_pnl_mid: realized + open, at mid)
      - slippage
      - fees
      + other adjustments (residual: ending - starting - the three lines above;
                            expected ~0, reported openly so a nonzero value can
                            never hide inside the other components)
      = ending equity
The reconciliation check is `abs(other_adjustments) <= tolerance`, i.e.
sum(components) == portfolio total P&L within the stated tolerance.
Tolerance = `reconciliation_tolerance` + one half-cent per open position
(portfolio money fields are rounded to the cent).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import pandas as pd

from apex.performance.common import MetricResult, MetricStatus, PerformanceConfig, insufficient, ok


@dataclass
class CostRow:
    group: str
    position_count: int
    gross_pnl_mid: float
    slippage: float
    fees: float
    transaction_costs: float
    net_pnl: float
    cost_drag_share_of_gross: MetricResult
    cost_drag_return: float | None  # transaction_costs / initial equity
    gross_return: float | None
    net_return: float | None
    edge_survives_costs: bool | None  # True: gross>0 and net>0; False: gross>0 and net<=0; None: gross<=0 (no gross edge to survive)
    avg_spread: float | None
    spread_observations: int


@dataclass
class CostAnalysis:
    overall: CostRow
    by_strategy: list[CostRow] = field(default_factory=list)
    by_asset_class: list[CostRow] = field(default_factory=list)
    notes: list[str] = field(default_factory=lambda: [
        "Slippage under the AGGRESSOR execution assumption already includes the crossed half-spread; spread is reported descriptively, not added to costs.",
        "Costs are the persisted simulator values; this phase does not alter them.",
    ])


def _cost_row(group: str, sub: pd.DataFrame, initial_equity: float | None) -> CostRow:
    gross = float(sub["gross_pnl_mid"].sum()) if len(sub) else 0.0
    slip = float(sub["slippage"].sum()) if len(sub) else 0.0
    fees = float(sub["fees"].sum()) if len(sub) else 0.0
    costs = slip + fees
    net = float(sub["net_pnl"].sum()) if len(sub) else 0.0
    meth = "(slippage + fees) / gross_pnl_mid, defined only when gross_pnl_mid > 0"
    if len(sub) == 0:
        drag = insufficient(group, 0, meth, 1)
    elif gross > 0:
        drag = ok(costs / gross, group, len(sub), meth)
    else:
        drag = MetricResult(None, group, len(sub), meth, MetricStatus.NOT_MEANINGFUL, "gross P&L at mid is not positive; there is no gross edge to measure a drag against")
    spreads = sub["avg_spread"].dropna() if len(sub) else pd.Series(dtype=float)
    return CostRow(
        group=group, position_count=len(sub), gross_pnl_mid=gross, slippage=slip, fees=fees, transaction_costs=costs, net_pnl=net,
        cost_drag_share_of_gross=drag, cost_drag_return=(costs / initial_equity) if initial_equity else None,
        gross_return=(gross / initial_equity) if initial_equity else None, net_return=(net / initial_equity) if initial_equity else None,
        edge_survives_costs=(net > 0) if gross > 0 else None,
        avg_spread=float(spreads.mean()) if len(spreads) else None, spread_observations=len(spreads),
    )


def cost_analysis(positions: pd.DataFrame, initial_equity: float | None) -> CostAnalysis:
    overall = _cost_row("ALL", positions, initial_equity)
    by_strategy = [_cost_row(str(k), g, initial_equity) for k, g in positions.groupby("strategy_version", sort=True)] if len(positions) else []
    by_class = [_cost_row(str(k), g, initial_equity) for k, g in positions.groupby("asset_class", sort=True)] if len(positions) else []
    return CostAnalysis(overall, by_strategy, by_class)


@dataclass
class Waterfall:
    starting_equity: float | None
    trading_pnl: float  # gross_pnl_mid
    slippage: float  # negative
    fees: float  # negative
    other_adjustments: float | None  # residual
    ending_equity: float | None
    portfolio_total_pnl: float | None
    components_sum: float | None
    difference: float | None
    tolerance: float
    reconciles: bool | None
    breakdown_by_asset_class: dict[str, float] = field(default_factory=dict)  # trading P&L (at mid) by class
    breakdown_by_strategy: dict[str, float] = field(default_factory=dict)
    breakdown_by_asset: dict[str, float] = field(default_factory=dict)
    breakdown_reconciles: bool | None = None
    note: str = "other_adjustments is the explicit residual; a value outside tolerance means the trade records and the portfolio ledger disagree."


def build_waterfall(
    positions: pd.DataFrame, starting_equity: float | None, ending_equity: float | None, config: PerformanceConfig, n_open_positions: int = 0,
) -> Waterfall:
    tol = config.metrics.reconciliation_tolerance + 0.005 * n_open_positions
    trading = float(positions["gross_pnl_mid"].sum()) if len(positions) else 0.0
    slip = -float(positions["slippage"].sum()) if len(positions) else 0.0
    fees = -float(positions["fees"].sum()) if len(positions) else 0.0
    if starting_equity is None or ending_equity is None:
        return Waterfall(starting_equity, trading, slip, fees, None, ending_equity, None, None, None, tol, None)
    total = ending_equity - starting_equity
    other = total - (trading + slip + fees)
    comps_sum = trading + slip + fees + other
    diff = total - comps_sum
    by_class = positions.groupby(positions["asset_class"].astype(str))["gross_pnl_mid"].sum().to_dict() if len(positions) else {}
    by_strat = positions.groupby(positions["strategy_version"].astype(str))["gross_pnl_mid"].sum().to_dict() if len(positions) else {}
    by_asset = positions.groupby(positions["ticker"].astype(str))["gross_pnl_mid"].sum().to_dict() if len(positions) else {}
    breakdown_ok = all(abs(sum(d.values()) - trading) <= tol for d in (by_class, by_strat, by_asset)) if len(positions) else True
    return Waterfall(
        starting_equity=starting_equity, trading_pnl=trading, slippage=slip, fees=fees, other_adjustments=other, ending_equity=ending_equity,
        portfolio_total_pnl=total, components_sum=comps_sum, difference=diff, tolerance=tol,
        # The residual is the honest reconciliation figure: components (excluding the plug) vs. the ledger total.
        reconciles=abs(other) <= tol, breakdown_by_asset_class={k: float(v) for k, v in by_class.items()},
        breakdown_by_strategy={k: float(v) for k, v in by_strat.items()}, breakdown_by_asset={k: float(v) for k, v in by_asset.items()},
        breakdown_reconciles=breakdown_ok,
    )
