"""Benchmark-relative analysis (spec section 4).

Three things are kept strictly apart:
  * ABSOLUTE performance   -- the portfolio alone (apex.performance.metrics)
  * BENCHMARK-RELATIVE     -- this module: return differences vs. a benchmark
  * RISK-ADJUSTED          -- Sharpe/Sortino/Calmar (apex.performance.metrics)

Benchmarks are supplied as daily CLOSE price series keyed by market-local
date (`benchmark_daily_close_from_bars` builds one from stored intraday
bars); any number of named benchmarks is supported (default: SPY). Nothing
here fetches data.

Alignment: each portfolio daily return covers the interval from the previous
portfolio date's close to this date's close; the benchmark return is taken
over EXACTLY that interval (`interval_returns`). The first portfolio day is
based on the last benchmark close strictly before it (if none exists, that
day is excluded). If either benchmark close is missing the interval is
excluded -- never forward-filled, and a gap never silently turns a one-day
benchmark return into a multi-day one. `coverage` = aligned days / portfolio
days.

Definitions (aligned days only):
  benchmark_return    compounded benchmark daily returns
  portfolio_return    compounded portfolio daily returns on the SAME days
  excess_return       portfolio_return - benchmark_return (arithmetic)
  relative_return     (1 + portfolio_return) / (1 + benchmark_return) - 1
  tracking_difference mean daily active return (portfolio - benchmark)
  tracking_error      std(daily active return, ddof=1) * sqrt(periods_per_year)
  beta                cov(p, b) / var(b)  (OLS slope of daily portfolio on benchmark returns)
  correlation         Pearson correlation of daily returns
Beta/correlation/tracking error need `min_obs_beta` aligned days. ALPHA IS
NOT COMPUTED: a return regression intercept on a short paper history with an
unmodeled cash/financing rate would not meet the standard the spec requires
for claiming alpha.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import pandas as pd

from apex.performance.common import MetricResult, PerformanceConfig, insufficient, ok, undefined, unavailable
from apex.performance.equity_series import local_date, parse_utc

DEFINITIONS = {
    "benchmark_return": "Compounded benchmark close-to-close daily returns over the aligned days.",
    "portfolio_return": "Compounded portfolio daily returns over the SAME aligned days.",
    "excess_return": "portfolio_return - benchmark_return (arithmetic difference).",
    "relative_return": "(1 + portfolio_return) / (1 + benchmark_return) - 1.",
    "tracking_difference": "Mean daily active return (portfolio daily return - benchmark daily return).",
    "tracking_error": "Standard deviation (ddof=1) of daily active return * sqrt(periods_per_year).",
    "beta": "cov(portfolio, benchmark) / var(benchmark) of daily returns (OLS slope). Descriptive; not an alpha estimate.",
    "correlation": "Pearson correlation of daily portfolio and benchmark returns.",
}


@dataclass
class BenchmarkComparison:
    name: str
    aligned_days: int
    portfolio_days: int
    coverage: float | None
    metrics: dict[str, MetricResult]
    note: str = "Alpha is intentionally not computed."


def benchmark_daily_close_from_bars(bars: pd.DataFrame, market_tz: str, time_col: str = "market_timestamp", close_col: str = "close") -> pd.Series:
    """Last bar close per market-local date from stored bars."""
    if bars is None or bars.empty:
        return pd.Series(dtype=float)
    issues: list = []
    ts = parse_utc(bars[time_col], time_col, issues)
    df = pd.DataFrame({"ts": ts, "close": pd.to_numeric(bars[close_col], errors="coerce")}).dropna().sort_values("ts", kind="stable")
    df["date"] = local_date(df["ts"], market_tz)
    return df.groupby("date")["close"].last()


def interval_returns(portfolio_dates: pd.Index, benchmark_close: pd.Series) -> pd.Series:
    """Benchmark return over EXACTLY the interval each portfolio daily return
    covers: close[t] / close[previous portfolio date] - 1. The first portfolio
    day is based on the last benchmark close strictly before it. If either
    close is missing the interval is omitted (never forward-filled, and a
    gap never silently turns a one-day benchmark return into a multi-day one).
    """
    closes = benchmark_close.dropna().sort_index()
    out: dict = {}
    dates = list(portfolio_dates)
    for i, d in enumerate(dates):
        if i == 0:
            before = closes[closes.index < d]
            base = float(before.iloc[-1]) if len(before) else None
        else:
            base = closes.get(dates[i - 1])
        end = closes.get(d)
        if base is not None and end is not None and base != 0:
            out[d] = float(end) / float(base) - 1
    return pd.Series(out, dtype=float)


def compare(name: str, portfolio_returns: pd.Series, benchmark_close: pd.Series | None, config: PerformanceConfig) -> BenchmarkComparison:
    cfg = config.metrics
    period = "aligned days"
    pdays = int(portfolio_returns.notna().sum())
    names = list(DEFINITIONS)
    if benchmark_close is None or len(benchmark_close.dropna()) < 2 or pdays == 0:
        why = "no benchmark price history supplied" if benchmark_close is None or len(benchmark_close.dropna()) < 2 else "no portfolio returns"
        return BenchmarkComparison(name, 0, pdays, None, {k: unavailable(period, DEFINITIONS[k], why) for k in names})

    bret = interval_returns(portfolio_returns.index, benchmark_close)
    aligned = pd.concat([portfolio_returns.rename("p"), bret.rename("b")], axis=1, join="inner").dropna()
    n = len(aligned)
    coverage = n / pdays if pdays else None
    if n == 0:
        return BenchmarkComparison(name, 0, pdays, coverage, {k: unavailable(period, DEFINITIONS[k], "no overlapping days with benchmark history") for k in names})

    p, b = aligned["p"], aligned["b"]
    rng = f"{aligned.index[0].date()} to {aligned.index[-1].date()}"
    p_ret, b_ret = float((1 + p).prod() - 1), float((1 + b).prod() - 1)
    out: dict[str, MetricResult] = {
        "benchmark_return": ok(b_ret, rng, n, DEFINITIONS["benchmark_return"]),
        "portfolio_return": ok(p_ret, rng, n, DEFINITIONS["portfolio_return"]),
        "excess_return": ok(p_ret - b_ret, rng, n, DEFINITIONS["excess_return"]),
        "relative_return": ok((1 + p_ret) / (1 + b_ret) - 1, rng, n, DEFINITIONS["relative_return"]) if (1 + b_ret) != 0 else undefined(rng, n, DEFINITIONS["relative_return"], "benchmark lost 100%"),
        "tracking_difference": ok(float((p - b).mean()), rng, n, DEFINITIONS["tracking_difference"]),
    }
    need = cfg.min_obs_beta
    for key in ("tracking_error", "beta", "correlation"):
        if n < need:
            out[key] = insufficient(rng, n, DEFINITIONS[key], need)
    if n >= need:
        active = p - b
        out["tracking_error"] = ok(float(active.std() * math.sqrt(cfg.periods_per_year)), rng, n, DEFINITIONS["tracking_error"])
        var_b = float(b.var())
        out["beta"] = ok(float(p.cov(b) / var_b), rng, n, DEFINITIONS["beta"]) if var_b > 1e-24 else undefined(rng, n, DEFINITIONS["beta"], "zero benchmark variance")
        with np.errstate(invalid="ignore", divide="ignore"):
            corr = float(p.corr(b))
        out["correlation"] = ok(corr, rng, n, DEFINITIONS["correlation"]) if not np.isnan(corr) else undefined(rng, n, DEFINITIONS["correlation"], "zero variance")
    return BenchmarkComparison(name, n, pdays, coverage, out)
