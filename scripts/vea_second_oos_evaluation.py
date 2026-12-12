"""Frozen VEA second out-of-sample evaluation. Methodology entirely defined by
research/vea_second_oos_spec.md, committed BEFORE this script was run against
real 2025-2026 numbers.
"""

import numpy as np
import pandas as pd
from functools import partial

from apex.data.loader import load_ohlcv
from apex.data.providers.yfinance_provider import YFinanceProvider
from apex.ensemble.aggregation import EnsembleModel
from apex.models.mean_reversion import MeanReversionModel
from apex.models.momentum import MomentumModel
from apex.portfolio.sizing import demean_positions_causal, volatility_target_sizing
from apex.regime.labeling import threshold_regime
from apex.research.backtest import net_strategy_returns, walk_forward_backtest
from apex.research.metrics import sharpe_ratio, summarize
from apex.research.validation import block_bootstrap_metric, permutation_test

TICKER = "VEA"
REGIME = "Bull / Low Vol"
BENCHMARK_TICKERS = ["VEA", "SPY"]

PERIOD_START, PERIOD_END = "2025-01-01", "2026-08-07"
MIN_TRAIN_PERIODS = 756
RETRAIN_EVERY = 21
PRIMARY_COST_BPS = 5.0
COST_LEVELS = {"0bps": 0.0, "5bps": 5.0, "10bps": 10.0, "15bps": 15.0, "25bps": 25.0}
SIZING_FN = partial(volatility_target_sizing, target_annual_vol=0.10, max_leverage=1.0, min_confidence=0.05)

N_BOOTSTRAP = 2000
N_PERMUTATIONS = 5000
N_PLACEBO_SHIFTS = 500
MIN_OBS = 60
SHARPE_ECONOMIC_FLOOR = 0.3


def model_factory():
    return EnsembleModel([MomentumModel(lookback=20, horizon=5), MeanReversionModel(window=20, horizon=5)])


def main():
    print(f"Permutation test: n={N_PERMUTATIONS}, measurement floor p = {1/(N_PERMUTATIONS+1):.5f}\n")

    df, _ = load_ohlcv(YFinanceProvider(), TICKER, "2010-01-01", "2026-08-10")
    close = df["close"]
    features = df[[]]

    result = walk_forward_backtest(
        close, features, model_factory,
        min_train_periods=MIN_TRAIN_PERIODS, retrain_every=RETRAIN_EVERY, cost_bps=PRIMARY_COST_BPS,
        position_sizing_fn=SIZING_FN,
    )
    asset_return_full = close.pct_change().loc[result.positions.index]
    regimes = threshold_regime(close).reindex(result.positions.index)

    idx = result.positions.index
    mask = (idx >= PERIOD_START) & (idx <= PERIOD_END) & (regimes == REGIME)
    regime_dates = idx[mask]
    n_obs = len(regime_dates)
    print(f"=== {TICKER} / {REGIME}, second OOS period {PERIOD_START} -> {PERIOD_END} ===")
    print(f"n_obs (regime-days in period): {n_obs}")

    if n_obs < MIN_OBS:
        print(f"INCONCLUSIVE: {n_obs} < MIN_OBS={MIN_OBS}. Stopping per pre-registered criteria.")
        return

    positions = result.positions.loc[regime_dates]
    asset_return = asset_return_full.loc[regime_dates]
    neutral = demean_positions_causal(positions, min_periods=min(40, n_obs // 2))
    returns = net_strategy_returns(neutral, asset_return, PRIMARY_COST_BPS).fillna(0)
    stats = summarize(returns)

    boot = block_bootstrap_metric(returns, sharpe_ratio, n_bootstrap=N_BOOTSTRAP, block_size=10, random_state=0)
    perm = permutation_test(neutral, asset_return, PRIMARY_COST_BPS, sharpe_ratio,
                             n_permutations=N_PERMUTATIONS, random_state=0, min_shift=max(5, n_obs // 6))
    n_trades = int((positions.diff().abs() > 1e-9).sum())
    n_years = pd.Series(regime_dates).dt.year.nunique()

    print(f"n_trades: {n_trades}  |  years represented: {n_years}")
    print(f"Sharpe: {stats['sharpe']:.4f}  |  CAGR: {stats['cagr']:.4%}  |  Vol: {stats['annualized_volatility']:.4%}")
    print(f"Max drawdown: {stats['max_drawdown']:.4%}  |  Profit factor: {stats['profit_factor']:.4f}  |  Win rate: {stats['win_rate']:.4%}")
    print(f"Bootstrap 90% CI: [{boot.lower:.4f}, {boot.upper:.4f}]  excludes_zero={boot.excludes_zero}")
    print(f"Permutation p-value: {perm.p_value:.5f}")

    # temporal concentration: by year and quarter
    print("\n--- By year ---")
    yearly = returns.groupby(returns.index.year).sum()
    for year, ret in yearly.items():
        print(f"  {year}: cumulative return {ret:.4%}  ({(pd.Series(regime_dates).dt.year == year).sum()} regime-days)")

    print("--- By quarter ---")
    quarterly = returns.groupby(pd.PeriodIndex(returns.index, freq="Q")).sum()
    total_return = returns.sum()
    max_q_share = float(quarterly.abs().max() / abs(total_return)) if total_return != 0 else float("nan")
    for q, ret in quarterly.items():
        print(f"  {q}: {ret:.4%}")
    print(f"  Max single quarter's share of total return: {max_q_share:.1%}")

    # cost sensitivity
    print("\n--- Transaction cost sensitivity ---")
    cost_results = {}
    for label, bps in COST_LEVELS.items():
        r = net_strategy_returns(neutral, asset_return, bps).fillna(0)
        s = summarize(r)
        cost_results[label] = s
        print(f"  {label}: sharpe={s['sharpe']:.4f}  total_return={r.sum():.4%}  cagr={s['cagr']:.4%}")

    # placebo test
    print("\n--- Placebo test ---")
    rng = np.random.default_rng(0)
    regime_values = regimes.to_numpy()
    n_total = len(idx)
    placebo_sharpes = []
    min_shift, max_shift = 60, n_total - 60
    for _ in range(N_PLACEBO_SHIFTS):
        shift = rng.integers(min_shift, max_shift)
        shifted = pd.Series(np.roll(regime_values, shift), index=idx)
        pmask = (idx >= PERIOD_START) & (idx <= PERIOD_END) & (shifted == REGIME)
        pdates = idx[pmask]
        if len(pdates) < MIN_OBS:
            continue
        p_pos = result.positions.loc[pdates]
        p_ret = asset_return_full.loc[pdates]
        p_neutral = demean_positions_causal(p_pos, min_periods=min(40, len(pdates) // 2))
        p_returns = net_strategy_returns(p_neutral, p_ret, PRIMARY_COST_BPS).fillna(0)
        placebo_sharpes.append(sharpe_ratio(p_returns))
    placebo_sharpes = np.array([s for s in placebo_sharpes if s == s])
    percentile = float((placebo_sharpes < stats["sharpe"]).mean()) if len(placebo_sharpes) else float("nan")
    print(f"  Real Sharpe {stats['sharpe']:.4f} vs {len(placebo_sharpes)} valid placebo shifts "
          f"(mean={placebo_sharpes.mean():.4f}, std={placebo_sharpes.std():.4f})")
    print(f"  Real result beats {percentile:.1%} of placebo shifts")

    # benchmarks
    print("\n--- Benchmarks (full period, not regime-filtered) ---")
    benchmark_stats = {}
    for bt in BENCHMARK_TICKERS:
        bdf, _ = load_ohlcv(YFinanceProvider(), bt, PERIOD_START, PERIOD_END)
        bret = bdf["close"].pct_change().fillna(0)
        bstats = summarize(bret)
        benchmark_stats[bt] = bstats
        total = float((1 + bret).prod() - 1)
        print(f"  {bt} buy-and-hold: total_return={total:.4%}  cagr={bstats['cagr']:.4%}  "
              f"sharpe={bstats['sharpe']:.4f}  max_dd={bstats['max_drawdown']:.4%}  vol={bstats['annualized_volatility']:.4%}")

    # verdict
    print("\n=== REPLICATION VERDICT ===")
    meets_stat = boot.excludes_zero and stats["sharpe"] > 0 and perm.p_value < 0.05
    meets_economic = stats["sharpe"] >= SHARPE_ECONOMIC_FLOOR
    survives_conservative_cost = cost_results["25bps"]["sharpe"] > 0
    not_concentrated = n_years > 1 and max_q_share < 0.5

    if meets_stat and meets_economic and survives_conservative_cost and not_concentrated:
        verdict = "STRONG REPLICATION"
    elif stats["sharpe"] > 0 and (boot.excludes_zero or perm.p_value < 0.05):
        verdict = "PARTIAL REPLICATION"
    elif stats["sharpe"] < 0 or (boot.upper < 0):
        verdict = "FAILURE TO REPLICATE" if perm.p_value >= 0.05 or stats["sharpe"] < 0 else "PARTIAL REPLICATION"
    else:
        verdict = "INCONCLUSIVE"

    print(f"statistical={meets_stat}  economic={meets_economic}  survives_25bps={survives_conservative_cost}  not_concentrated={not_concentrated}")
    print(f"VERDICT: {verdict}")


if __name__ == "__main__":
    main()
