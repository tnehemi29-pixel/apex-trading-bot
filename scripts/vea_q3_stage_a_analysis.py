"""Stage A of the pre-registered Q3 concentration investigation
(research/vea_q3_concentration_spec.md): decomposition + market context only.
No historical search here -- that requires Stage B's frozen similarity
criteria, committed separately, before touching historical data with them.
"""

from functools import partial

import numpy as np
import pandas as pd

from apex.data.loader import load_ohlcv
from apex.data.providers.yfinance_provider import YFinanceProvider
from apex.ensemble.aggregation import EnsembleModel
from apex.models.mean_reversion import MeanReversionModel
from apex.models.momentum import MomentumModel
from apex.portfolio.sizing import demean_positions_causal, volatility_target_sizing
from apex.regime.labeling import threshold_regime
from apex.research.backtest import net_strategy_returns, walk_forward_backtest
from apex.research.metrics import sharpe_ratio, summarize

TICKER = "VEA"
REGIME = "Bull / Low Vol"
Q3_START, Q3_END = "2025-07-01", "2025-09-30"
CONTEXT_TICKERS = ["VEA", "SPY", "QQQ", "IWM", "VXUS", "EFA", "UUP", "^VIX", "^TNX"]

MIN_TRAIN_PERIODS = 756
RETRAIN_EVERY = 21
PRIMARY_COST_BPS = 5.0
SIZING_FN = partial(volatility_target_sizing, target_annual_vol=0.10, max_leverage=1.0, min_confidence=0.05)


def model_factory():
    return EnsembleModel([MomentumModel(lookback=20, horizon=5), MeanReversionModel(window=20, horizon=5)])


def main():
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
    q3_all_mask = (idx >= Q3_START) & (idx <= Q3_END)
    q3_all_dates = idx[q3_all_mask]
    q3_regime_mask = q3_all_mask & (regimes == REGIME)
    q3_regime_dates = idx[q3_regime_mask]

    print(f"=== SECTION 4: Q3 2025 decomposition ({TICKER} / {REGIME}) ===")
    print(f"Total Q3 calendar trading days: {len(q3_all_dates)}")
    print(f"Q3 days in {REGIME}: {len(q3_regime_dates)}")

    positions = result.positions.loc[q3_regime_dates]
    asset_return = asset_return_full.loc[q3_regime_dates]
    neutral = demean_positions_causal(positions, min_periods=min(40, len(q3_regime_dates) // 2)) if len(q3_regime_dates) > 5 else positions
    returns = net_strategy_returns(neutral, asset_return, PRIMARY_COST_BPS).fillna(0)

    total_return = returns.sum()
    print(f"Total return (regime days, market-neutral, this quarter): {total_return:.4%}")

    # per-day contribution, ranked
    ranked = returns.abs().sort_values(ascending=False)
    cum_contribution = returns.loc[ranked.index].cumsum() if False else None
    sorted_by_magnitude = returns.reindex(ranked.index)
    cum_curve = sorted_by_magnitude.cumsum() / total_return if total_return != 0 else sorted_by_magnitude.cumsum()
    print("\nCumulative contribution curve (top-N days -> fraction of quarter total):")
    for n in [1, 3, 5, 10, len(sorted_by_magnitude)]:
        if n <= len(sorted_by_magnitude):
            share = float(sorted_by_magnitude.iloc[:n].sum() / total_return) if total_return != 0 else float("nan")
            print(f"  top {n} day(s): {share:.1%} of quarter total")

    top10pct_n = max(1, len(sorted_by_magnitude) // 10)
    top10pct_share = float(sorted_by_magnitude.iloc[:top10pct_n].sum() / total_return) if total_return != 0 else float("nan")
    print(f"  top 10% of days ({top10pct_n} days): {top10pct_share:.1%} of quarter total")

    print("\nLargest single-day contributions:")
    for date, val in sorted_by_magnitude.iloc[:5].items():
        print(f"  {date.date()}: {val:.4%}")

    # trade-level decomposition: episodes between position-change events
    print("\n--- Trade-level (holding-episode) decomposition ---")
    pos_changes = positions.diff().abs() > 1e-9
    episode_id = pos_changes.cumsum()
    episode_returns = returns.groupby(episode_id).sum()
    n_trades = int(pos_changes.sum())
    print(f"Position-change events (trades) in Q3 regime-days: {n_trades}")
    print(f"Number of holding episodes: {len(episode_returns)}")
    if len(episode_returns) > 0:
        print(f"Average episode return: {episode_returns.mean():.4%}")
        print(f"Median episode return: {episode_returns.median():.4%}")
        print(f"Largest episode return: {episode_returns.max():.4%}")
        print(f"Largest losing episode return: {episode_returns.min():.4%}")

    # regime decomposition within Q3 (all VEA regimes, not just Bull/Low Vol)
    print("\n=== SECTION 7: Regime decomposition, all VEA regimes within Q3 2025 ===")
    q3_regimes_all = regimes.loc[q3_all_dates]
    q3_asset_return_all = asset_return_full.loc[q3_all_dates]
    q3_positions_all = result.positions.loc[q3_all_dates]
    for regime_name in sorted(q3_regimes_all.unique()):
        rmask = q3_regimes_all == regime_name
        rdates = q3_all_dates[rmask]
        rpos = q3_positions_all.loc[rdates]
        rret = q3_asset_return_all.loc[rdates]
        rneutral = demean_positions_causal(rpos, min_periods=min(40, len(rdates)//2)) if len(rdates) > 5 else rpos
        rstrategy_ret = net_strategy_returns(rneutral, rret, PRIMARY_COST_BPS).fillna(0)
        print(f"  {regime_name}: {len(rdates)} days, cumulative market-neutral return {rstrategy_ret.sum():.4%}")

    # concentration test (Section 8)
    print("\n=== SECTION 8: Concentration test ===")
    print(f"Top 1 trade (episode) contribution: {float(episode_returns.abs().sort_values(ascending=False).iloc[0] / total_return):.1%}" if len(episode_returns) and total_return != 0 else "  n/a")
    for n in [1, 5, 10]:
        if len(episode_returns) >= 1:
            top_eps = episode_returns.reindex(episode_returns.abs().sort_values(ascending=False).index)
            k = min(n, len(top_eps))
            share = float(top_eps.iloc[:k].sum() / total_return) if total_return != 0 else float("nan")
            print(f"  Top {n} episode(s) ({k} used): {share:.1%} of quarter total")

    # market context (Section 5)
    print("\n=== SECTION 5: Market context, Q3 2025 (frozen variable list) ===")
    context_stats = {}
    for t in CONTEXT_TICKERS:
        cdf, _ = load_ohlcv(YFinanceProvider(), t, Q3_START, Q3_END)
        cret = cdf["close"].pct_change().fillna(0)
        total = float((1 + cret).prod() - 1)
        vol = float(cret.std() * np.sqrt(252))
        level_start, level_end = float(cdf["close"].iloc[0]), float(cdf["close"].iloc[-1])
        context_stats[t] = {"total_return": total, "vol": vol, "level_start": level_start, "level_end": level_end}
        print(f"  {t}: total_return={total:.4%}  annualized_vol={vol:.4%}  level {level_start:.2f} -> {level_end:.2f}")

    # relative performance (Section 6)
    print("\n=== SECTION 6: VEA relative performance vs international benchmarks ===")
    for bench in ["VXUS", "EFA"]:
        vea_ret = context_stats["VEA"]["total_return"]
        bench_ret = context_stats[bench]["total_return"]
        print(f"  VEA vs {bench}: VEA={vea_ret:.4%}  {bench}={bench_ret:.4%}  relative={vea_ret - bench_ret:+.4%}")

    # placebo/null check for concentration (Section 11), comparing Q3's top-N share
    # against the equivalent share computed for every OTHER quarter of the full OOS series
    print("\n=== SECTION 11: Placebo/null check on concentration itself ===")
    full_oos_start, full_oos_end = "2021-01-01", "2026-08-07"
    full_mask = (idx >= full_oos_start) & (idx <= full_oos_end) & (regimes == REGIME)
    full_dates = idx[full_mask]
    full_pos = result.positions.loc[full_dates]
    full_ret = asset_return_full.loc[full_dates]
    full_neutral = demean_positions_causal(full_pos, min_periods=60)
    full_returns = net_strategy_returns(full_neutral, full_ret, PRIMARY_COST_BPS).fillna(0)
    quarterly_groups = full_returns.groupby(pd.PeriodIndex(full_returns.index, freq="Q"))
    other_quarter_top1_shares = []
    for qname, qret in quarterly_groups:
        qtotal = qret.sum()
        if qtotal == 0 or len(qret) < 3:
            continue
        qsorted = qret.reindex(qret.abs().sort_values(ascending=False).index)
        share1 = float(qsorted.iloc[0] / qtotal)
        other_quarter_top1_shares.append((str(qname), share1, qtotal))
    print("Top-1-day share of quarterly total, across ALL quarters in the full OOS+second-OOS window:")
    for qname, share1, qtotal in other_quarter_top1_shares:
        marker = "  <== Q3 2025" if qname == "2025Q3" else ""
        print(f"  {qname}: top-1-day share={share1:.1%}  quarter total={qtotal:.4%}{marker}")


if __name__ == "__main__":
    main()
