"""Robustness / statistical battery (spec section 14), driven entirely by the
PREREGISTERED `StatisticalPlan`. Reuses the validated statistics in
`apex.research.validation` (block bootstrap) and `apex.research.backtest`
(shared return accounting); the permutation test below is the same procedure
as `apex.research.validation.permutation_test` (identical RNG use, so a
single-asset result matches it exactly) generalized to a multi-asset sleeve.

Test windows are concatenated in time order and treated as ONE series for the
tests (boundary effects are documented in the report as a limitation).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats as sps

from apex.research import metrics as rm
from apex.research.backtest import net_strategy_returns
from apex.research.validation import block_bootstrap_metric
from apex.research_lab.spec import StatisticalPlan


def _sharpe(r: pd.Series) -> float:
    return rm.sharpe_ratio(r)


def portfolio_series(per_asset: dict[str, pd.Series]) -> pd.Series:
    """Equal-weight sleeve average across assets (research convention, not an optimizer)."""
    if not per_asset:
        return pd.Series(dtype=float)
    df = pd.concat(per_asset, axis=1).sort_index().fillna(0.0)
    return df.mean(axis=1)


@dataclass
class TestResult:
    name: str
    status: str  # OK | INSUFFICIENT_DATA
    values: dict[str, Any]
    methodology: str


def bootstrap_test(returns: pd.Series, plan: StatisticalPlan, seed: int, min_obs: int = 60) -> TestResult:
    meth = f"moving-block bootstrap of {plan.metric}, block={plan.bootstrap_block_size}, n={plan.bootstrap_n}, ci={plan.bootstrap_ci}, seed={seed} (apex.research.validation.block_bootstrap_metric)"
    if len(returns) < max(min_obs, 2 * plan.bootstrap_block_size):
        return TestResult("bootstrap", "INSUFFICIENT_DATA", {"n_obs": len(returns)}, meth)
    b = block_bootstrap_metric(returns, _sharpe, plan.bootstrap_n, plan.bootstrap_block_size, plan.bootstrap_ci, seed)
    return TestResult("bootstrap", "OK", {"point_estimate": b.point_estimate, "lower": b.lower, "upper": b.upper, "ci": b.ci, "excludes_zero": bool(b.excludes_zero),
                                          "n_obs": len(returns)}, meth)


def _net_portfolio(pos: dict[str, pd.Series], ret: dict[str, pd.Series], cost_bps: float) -> pd.Series:
    return portfolio_series({t: net_strategy_returns(pos[t], ret[t], cost_bps).fillna(0) for t in pos})


def permutation_test_portfolio(pos: dict[str, pd.Series], ret: dict[str, pd.Series], cost_bps: float, plan: StatisticalPlan, seed: int) -> TestResult:
    meth = (f"circular-shift permutation of the position series (same accounting as apex.research.validation.permutation_test), "
            f"n={plan.permutation_n}, min_shift={plan.permutation_min_shift}, seed={seed}; assets shifted together")
    if not pos:
        return TestResult("permutation", "INSUFFICIENT_DATA", {}, meth)
    n0 = min(len(p) for p in pos.values())
    if n0 <= 2 * plan.permutation_min_shift + 2:
        return TestResult("permutation", "INSUFFICIENT_DATA", {"n_obs": n0}, meth)
    observed = _sharpe(_net_portfolio(pos, ret, cost_bps))
    rng = np.random.default_rng(seed)
    n = len(next(iter(pos.values())))
    possible = [s for s in range(plan.permutation_min_shift, n - plan.permutation_min_shift) if s != 0]
    null = np.empty(plan.permutation_n)
    for i in range(plan.permutation_n):
        shift = int(rng.choice(possible))
        shifted = {t: pd.Series(np.roll(p.to_numpy(), shift % len(p)), index=p.index) for t, p in pos.items()}
        null[i] = _sharpe(_net_portfolio(shifted, ret, cost_bps))
    p_value = float((1 + np.nansum(null >= observed)) / (1 + plan.permutation_n))
    return TestResult("permutation", "OK", {"observed": observed, "null_mean": float(np.nanmean(null)), "null_std": float(np.nanstd(null)), "p_value": p_value,
                                            "n_permutations": plan.permutation_n}, meth)


def placebo_test(pos: dict[str, pd.Series], ret: dict[str, pd.Series], cost_bps: float, plan: StatisticalPlan, seed: int) -> TestResult:
    """Random-direction placebo: same exposure magnitudes, gating and timing, random long/short sign."""
    meth = f"random-sign placebo (same |position| and on/off pattern), n={plan.placebo_n}, seed={seed}"
    if not pos or min(len(p) for p in pos.values()) < 40:
        return TestResult("placebo", "INSUFFICIENT_DATA", {}, meth)
    observed = _sharpe(_net_portfolio(pos, ret, cost_bps))
    rng = np.random.default_rng(seed + 1)
    null = np.empty(plan.placebo_n)
    for i in range(plan.placebo_n):
        fake = {t: pd.Series(np.abs(p.to_numpy()) * rng.choice([-1.0, 1.0], size=len(p)), index=p.index) for t, p in pos.items()}
        null[i] = _sharpe(_net_portfolio(fake, ret, cost_bps))
    p_value = float((1 + np.nansum(null >= observed)) / (1 + plan.placebo_n))
    return TestResult("placebo", "OK", {"observed": observed, "null_mean": float(np.nanmean(null)), "null_std": float(np.nanstd(null)), "p_value": p_value}, meth)


def cost_sensitivity(gross: pd.Series, turnover: pd.Series, grid_bps: tuple[float, ...]) -> TestResult:
    """Costs are linear in turnover, so net(c) = gross - turnover * c/1e4 exactly."""
    meth = "net_return(c) = gross - turnover * c / 10000 on the concatenated test series; breakeven = sum(gross) / sum(turnover) * 10000"
    if len(gross) == 0:
        return TestResult("cost_sensitivity", "INSUFFICIENT_DATA", {}, meth)
    grid = []
    for c in grid_bps:
        net = gross - turnover * (c / 10_000)
        grid.append({"cost_bps": c, "net_return": float((1 + net).prod() - 1), "sharpe": _sharpe(net) if net.std() > 0 else None})
    tot_turn = float(turnover.sum())
    breakeven = float(gross.sum() / tot_turn * 10_000) if tot_turn > 0 else None
    return TestResult("cost_sensitivity", "OK", {"grid": grid, "breakeven_cost_bps": breakeven, "total_turnover": tot_turn}, meth)


def distribution_checks(net: pd.Series) -> TestResult:
    meth = "descriptive: skewness, excess kurtosis, Jarque-Bera on active (non-zero) days, share of zero days"
    if len(net) < 30:
        return TestResult("distribution", "INSUFFICIENT_DATA", {"n_obs": len(net)}, meth)
    active = net[net != 0]
    vals: dict[str, Any] = {"n_obs": len(net), "zero_day_share": float((net == 0).mean())}
    if len(active) >= 8:
        jb = sps.jarque_bera(active)
        vals.update({"skew": float(sps.skew(active)), "excess_kurtosis": float(sps.kurtosis(active)), "jarque_bera_p": float(jb.pvalue)})
    return TestResult("distribution", "OK", vals, meth)


def concentration_checks(net: pd.Series) -> TestResult:
    meth = "share of total positive P&L from the best calendar quarter and from the 5 best days (arithmetic daily returns)"
    if len(net) < 30:
        return TestResult("concentration", "INSUFFICIENT_DATA", {"n_obs": len(net)}, meth)
    q = net.groupby(pd.DatetimeIndex(net.index).to_period("Q")).sum()
    pos_q = q[q > 0]
    top_q = float(pos_q.max() / pos_q.sum()) if len(pos_q) else None
    days = net[net > 0].sort_values(ascending=False)
    top5 = float(days.iloc[:5].sum() / days.sum()) if len(days) else None
    return TestResult("concentration", "OK", {"top_quarter_share": top_q, "top_quarter": str(pos_q.idxmax()) if len(pos_q) else None, "top5_day_share": top5,
                                              "positive_quarters": int(len(pos_q)), "quarters": int(len(q))}, meth)
