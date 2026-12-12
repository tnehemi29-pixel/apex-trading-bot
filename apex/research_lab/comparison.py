"""Descriptive challenger-vs-baseline comparison (spec section 13). Nothing here
ranks or recommends: it tabulates return, risk-adjusted return, drawdown,
trade count, cost-adjusted performance, stability, concentration and
regime/asset distribution for each arm so a human can read them side by side.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from apex.research_lab.stats_tests import concentration_checks, portfolio_series
from apex.research_lab.walkforward import AssetWalkForward, _num, summarize_net


@dataclass
class ArmEvaluation:
    name: str
    per_asset: dict[str, AssetWalkForward]
    net: pd.Series = field(default_factory=lambda: pd.Series(dtype=float))
    gross: pd.Series = field(default_factory=lambda: pd.Series(dtype=float))
    turnover: pd.Series = field(default_factory=lambda: pd.Series(dtype=float))
    asset_net: dict[str, pd.Series] = field(default_factory=dict)
    asset_positions: dict[str, pd.Series] = field(default_factory=dict)
    trade_count: int = 0
    summary: dict[str, Any] = field(default_factory=dict)


def _concat(frames: dict[int, pd.DataFrame], col: str) -> pd.Series:
    if not frames:
        return pd.Series(dtype=float)
    return pd.concat([frames[i][col] for i in sorted(frames)]).sort_index()


def assemble(name: str, per_asset: dict[str, AssetWalkForward]) -> ArmEvaluation:
    """Aggregates AFTER every fold has been recorded individually (folds are never merged before)."""
    ev = ArmEvaluation(name, per_asset)
    for t, a in per_asset.items():
        ev.asset_net[t] = _concat(a.test_frames, "net")
        ev.asset_positions[t] = pd.concat([a.test_positions[i] for i in sorted(a.test_positions)]).sort_index() if a.test_positions else pd.Series(dtype=float)
    ev.net = portfolio_series(ev.asset_net)
    ev.gross = portfolio_series({t: _concat(a.test_frames, "gross") for t, a in per_asset.items()})
    ev.turnover = portfolio_series({t: _concat(a.test_frames, "turnover") for t, a in per_asset.items()})
    ev.trade_count = int(sum(f.trade_count for a in per_asset.values() for f in a.folds))
    s = summarize_net(ev.net)
    fold_returns = [f.net_return for a in per_asset.values() for f in a.folds if f.net_return is not None]
    fold_sharpes = [f.sharpe for a in per_asset.values() for f in a.folds if f.sharpe is not None]
    s.update({
        "trade_count": ev.trade_count, "gross_return": _num(float((1 + ev.gross).prod() - 1)) if len(ev.gross) else None,
        "total_costs": _num(float(sum(f.costs for a in per_asset.values() for f in a.folds))),
        "fold_count": int(sum(1 for a in per_asset.values() for f in a.folds if f.status == "OK")),
        "positive_fold_share": _num(float(np.mean([r > 0 for r in fold_returns]))) if fold_returns else None,
        "fold_sharpe_std": _num(float(np.std(fold_sharpes, ddof=1))) if len(fold_sharpes) > 1 else None,
    })
    ev.summary = s
    return ev


def regime_distribution(positions: dict[str, pd.Series], net: dict[str, pd.Series], regimes: dict[str, pd.Series]) -> dict[str, Any]:
    """Share of ACTIVE (non-zero position) days and of net P&L by regime label, pooled across assets."""
    days: dict[str, int] = {}
    pnl: dict[str, float] = {}
    for t, pos in positions.items():
        reg = regimes.get(t)
        if reg is None or pos.empty:
            continue
        r = reg.reindex(pos.index).fillna("UNKNOWN")
        active = pos != 0
        for label, cnt in r[active].value_counts().items():
            days[str(label)] = days.get(str(label), 0) + int(cnt)
        n = net[t].reindex(pos.index).fillna(0.0)
        for label, v in n.groupby(r).sum().items():
            pnl[str(label)] = pnl.get(str(label), 0.0) + float(v)
    total_days = sum(days.values())
    return {"active_day_share": {k: v / total_days for k, v in sorted(days.items())} if total_days else {}, "net_pnl_by_regime": dict(sorted(pnl.items()))}


def compare_arms(baseline: ArmEvaluation, challenger: ArmEvaluation, regimes: dict[str, pd.Series]) -> dict[str, Any]:
    def side(ev: ArmEvaluation) -> dict[str, Any]:
        conc = concentration_checks(ev.net)
        pnl_by_asset = {t: float(n.sum()) for t, n in ev.asset_net.items()}
        tot = sum(abs(v) for v in pnl_by_asset.values())
        return {
            **ev.summary, "concentration": conc.values, "concentration_status": conc.status,
            "asset_distribution": {t: (v / tot if tot else None) for t, v in pnl_by_asset.items()},
            "regime_distribution": regime_distribution(ev.asset_positions, ev.asset_net, regimes),
        }

    b, c = side(baseline), side(challenger)

    def diff(key: str) -> float | None:
        x, y = c.get(key), b.get(key)
        return None if x is None or y is None else float(x - y)

    return {
        "baseline": b, "challenger": c,
        "differences": {k: diff(k) for k in ("net_return", "sharpe", "sortino", "max_drawdown", "win_rate", "gross_return", "total_costs", "positive_fold_share")},
        "trade_count_difference": challenger.trade_count - baseline.trade_count,
        "note": "Descriptive comparison only; no ranking or recommendation is implied.",
    }
