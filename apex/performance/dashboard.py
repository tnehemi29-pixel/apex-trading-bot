"""Dashboard metric data (spec section 28).

Returns plain, JSON-safe structures built only from a `PerformanceResult`.
A metric that cannot be computed is present with `value: null` and its
status; a series with no data is an empty list -- there are no placeholder
numbers or invented chart points anywhere in this module.
"""

from __future__ import annotations

import pandas as pd

from apex.performance.common import jsonable
from apex.performance.engine import PerformanceResult


def _m(result: PerformanceResult, key: str) -> dict:
    r = result.metrics.get(key)
    return jsonable(r) if r is not None else {"value": None, "status": "UNAVAILABLE"}


def _series(s: pd.Series, name: str) -> list[dict]:
    return [{"date": str(pd.Timestamp(i).date()), name: (None if pd.isna(v) else float(v))} for i, v in s.items()]


def _attr_rows(result: PerformanceResult, dim: str) -> list[dict]:
    t = result.attribution.get(dim)
    if t is None:
        return []
    return [jsonable({
        "group": r.group, "net_pnl": r.net_pnl, "gross_pnl_mid": r.gross_pnl_mid, "fees": r.fees, "slippage": r.slippage,
        "return_contribution": r.return_contribution, "share_of_total_pnl": r.share_of_total_pnl, "trade_count": r.closed_count,
        "position_count": r.position_count, "win_rate": r.win_rate, "profit_factor": r.profit_factor, "exposure": r.exposure, "low_sample": r.low_sample,
    }) for r in t.rows]


def build_dashboard_data(result: PerformanceResult) -> dict:
    daily = result.equity.daily
    snaps = result.equity.snapshots
    conc = {k: {"top1_key": v.top1.key if v.top1 else None, "top1_share_of_total_pnl": v.top1.share_of_total_pnl if v.top1 else None,
                "top5_share_of_total_pnl": v.top5_share_of_total_pnl, "top1_share_of_gross_profit": v.top1.share_of_gross_profit if v.top1 else None}
            for k, v in result.concentration.items()}
    cost = result.costs.overall
    research_periods = [{"label": p.label.value, "start": p.start, "end": p.end, "source": p.source} for p in result.config.research_periods]
    return jsonable({
        "overview": {
            "portfolio_equity": result.ending_equity,
            "total_return": _m(result, "total_return"),
            "daily_return": (None if daily.empty else float(daily["daily_return"].iloc[-1])),
            "drawdown": (None if daily.empty else float(daily["drawdown"].iloc[-1])),
            "sharpe": _m(result, "sharpe_ratio"), "win_rate": _m(result, "win_rate"), "trade_count": _m(result, "trade_count"),
            "equity_curve": _series(daily["equity"], "equity") if len(daily) else [],
            "drawdown_curve": _series(daily["drawdown"], "drawdown") if len(daily) else [],
        },
        "attribution": {
            "by_strategy": _attr_rows(result, "strategy"), "by_asset": _attr_rows(result, "asset"),
            "by_asset_class": _attr_rows(result, "asset_class"), "by_regime": _attr_rows(result, "regime"),
        },
        "risk": {
            "gross_exposure": None if snaps.empty else float(snaps["gross_exposure"].iloc[-1]),
            "net_exposure": None if snaps.empty else float(snaps["net_exposure"].iloc[-1]),
            "volatility": _m(result, "annualized_volatility"), "drawdown": _m(result, "maximum_drawdown"), "concentration": conc,
        },
        "execution": {
            "gross_pnl_mid": cost.gross_pnl_mid, "net_pnl": cost.net_pnl, "fees": cost.fees, "slippage": cost.slippage,
            "cost_drag": cost.cost_drag_share_of_gross, "cost_drag_return": cost.cost_drag_return,
        },
        "research": {
            "research_periods": research_periods,
            "labels_present": sorted(result.metrics_by_research_label.keys()),
            "strategy_versions": result.versions.get("strategy_versions", []), "model_versions": result.versions.get("model_versions", []),
            "configuration_version": result.versions.get("configuration_version"), "system_version": result.versions.get("system_version"),
        },
        "integrity": {"ok": result.integrity_ok, "reconciled": result.reconciled, "issues": [i for i in result.issues if i.severity != "INFO"]},
    })
