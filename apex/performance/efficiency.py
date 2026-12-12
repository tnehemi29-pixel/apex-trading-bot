"""Portfolio efficiency statistics (spec section 22). Descriptive only --
high utilization is not inherently better.

Definitions (over persisted portfolio snapshots, all within the evaluated
window; snapshots are cycle/event-driven, so these are averages over
OBSERVED snapshots, not calendar-time-weighted averages):
  average_invested_capital  mean gross_exposure ($)
  average_net_exposure      mean net_exposure ($)
  average_exposure_pct      mean of gross_exposure / equity
  capital_utilization       same quantity as average_exposure_pct (share of equity held in positions)
  cash_percentage           mean of cash / equity
  return_on_deployed_capital  total P&L / average_invested_capital (None when nothing was ever deployed)
  turnover                  (entry notional + exit notional) / mean equity, over the window
"""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from apex.performance.common import MetricResult, insufficient, ok, undefined


@dataclass
class Efficiency:
    metrics: dict[str, MetricResult]


def efficiency(snapshots: pd.DataFrame, positions: pd.DataFrame, total_pnl: float | None, traded_notional: float | None) -> Efficiency:
    n = len(snapshots)
    per = "all persisted snapshots"
    if n == 0:
        names = ["average_invested_capital", "average_net_exposure", "average_exposure_pct", "capital_utilization", "cash_percentage",
                 "return_on_deployed_capital", "turnover"]
        return Efficiency({k: insufficient(per, 0, "descriptive statistic over snapshots", 1) for k in names})
    eq = snapshots["equity"]
    valid = eq > 0
    avg_gross = float(snapshots["gross_exposure"].mean())
    exposure_pct = float((snapshots["gross_exposure"][valid] / eq[valid]).mean())
    cash_pct = float((snapshots["cash"][valid] / eq[valid]).mean())
    out = {
        "average_invested_capital": ok(avg_gross, per, n, "Mean gross_exposure over persisted snapshots (observed-snapshot average, not time-weighted)."),
        "average_net_exposure": ok(float(snapshots["net_exposure"].mean()), per, n, "Mean net_exposure over persisted snapshots."),
        "average_exposure_pct": ok(exposure_pct, per, n, "Mean of gross_exposure / equity over persisted snapshots."),
        "capital_utilization": ok(exposure_pct, per, n, "Share of equity held in positions: mean of gross_exposure / equity."),
        "cash_percentage": ok(cash_pct, per, n, "Mean of cash / equity over persisted snapshots."),
    }
    meth = "total net P&L / average invested capital"
    out["return_on_deployed_capital"] = (
        ok(total_pnl / avg_gross, per, n, meth) if total_pnl is not None and avg_gross > 0
        else undefined(per, n, meth, "no capital was ever deployed" if avg_gross <= 0 else "total P&L unavailable"))
    mean_eq = float(eq.mean())
    out["turnover"] = (ok(traded_notional / mean_eq, per, n, "(entry notional + exit notional) / mean equity") if traded_notional is not None and mean_eq > 0
                       else undefined(per, n, "(entry notional + exit notional) / mean equity", "traded notional unavailable"))
    return Efficiency(out)
