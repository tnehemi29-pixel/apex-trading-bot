"""Stage C: historical analogue search using the criteria frozen in
research/vea_q3_similarity_criteria.md (committed before this script ran).
Searches FULL available history, not just the two prior OOS windows.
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

TICKER = "VEA"
REGIME = "Bull / Low Vol"
PURITY_THRESHOLD = 0.90
MIN_TRAIN_PERIODS = 756
RETRAIN_EVERY = 21
PRIMARY_COST_BPS = 5.0
SIZING_FN = partial(volatility_target_sizing, target_annual_vol=0.10, max_leverage=1.0, min_confidence=0.05)
N_PERMUTATIONS = 5000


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

    # full-history Bull/Low-Vol regime market-neutral return series
    regime_mask = regimes == REGIME
    regime_dates = idx[regime_mask]
    regime_pos = result.positions.loc[regime_dates]
    regime_asset_ret = asset_return_full.loc[regime_dates]
    regime_neutral = demean_positions_causal(regime_pos, min_periods=60)
    regime_returns = net_strategy_returns(regime_neutral, regime_asset_ret, PRIMARY_COST_BPS).fillna(0)

    # per-quarter purity and per-quarter regime return
    quarter_labels_all = pd.PeriodIndex(idx, freq="Q")
    quarter_labels_regime = pd.PeriodIndex(regime_dates, freq="Q")

    all_days_per_quarter = pd.Series(1, index=idx).groupby(quarter_labels_all).sum()
    regime_days_per_quarter = pd.Series(1, index=regime_dates).groupby(quarter_labels_regime).sum()
    purity = (regime_days_per_quarter / all_days_per_quarter).dropna().sort_index()

    quarter_returns = regime_returns.groupby(pd.PeriodIndex(regime_returns.index, freq="Q")).sum()

    records = []
    for q in purity.index:
        records.append({
            "quarter": str(q),
            "purity": float(purity[q]),
            "regime_days": int(regime_days_per_quarter.get(q, 0)),
            "total_days": int(all_days_per_quarter.get(q, 0)),
            "quarter_return": float(quarter_returns.get(q, 0.0)),
        })
    table = pd.DataFrame(records)
    table["is_match"] = table["purity"] >= PURITY_THRESHOLD

    print(f"=== Historical analogue search: quarters with >= {PURITY_THRESHOLD:.0%} regime purity ===")
    print(f"Total quarters examined: {len(table)}")
    matches = table[table["is_match"]]
    non_matches = table[~table["is_match"]]
    print(f"Matching quarters: {len(matches)}")
    print(f"Non-matching quarters: {len(non_matches)}\n")

    print("Matching quarters detail:")
    for _, row in matches.sort_values("quarter").iterrows():
        marker = "  <== Q3 2025 (motivating case)" if row["quarter"] == "2025Q3" else ""
        print(f"  {row['quarter']}: purity={row['purity']:.1%}  regime_days={row['regime_days']}/{row['total_days']}  "
              f"quarter_return={row['quarter_return']:.4%}{marker}")

    print("\n=== Conditional performance ===")
    match_returns = matches["quarter_return"].to_numpy()
    non_match_returns = non_matches["quarter_return"].to_numpy()

    def describe(arr, label):
        if len(arr) == 0:
            print(f"  {label}: no observations")
            return
        print(f"  {label}: n={len(arr)}  mean={arr.mean():.4%}  median={np.median(arr):.4%}  "
              f"std={arr.std():.4%}  win_rate={float((arr > 0).mean()):.1%}")

    describe(match_returns, "Matching (>=90% purity) quarters")
    describe(non_match_returns, "Non-matching quarters")

    # permutation test on the difference in means (match vs non-match labels shuffled)
    rng = np.random.default_rng(0)
    all_returns = table["quarter_return"].to_numpy()
    n_match = len(matches)
    observed_diff = match_returns.mean() - non_match_returns.mean() if len(match_returns) and len(non_match_returns) else float("nan")
    null_diffs = np.empty(N_PERMUTATIONS)
    for i in range(N_PERMUTATIONS):
        shuffled_idx = rng.permutation(len(all_returns))
        shuffled_match = all_returns[shuffled_idx[:n_match]]
        shuffled_non_match = all_returns[shuffled_idx[n_match:]]
        null_diffs[i] = shuffled_match.mean() - shuffled_non_match.mean()
    p_value = float((np.abs(null_diffs) >= abs(observed_diff)).mean())

    print(f"\nObserved mean difference (match - non-match): {observed_diff:.4%}")
    print(f"Permutation test (n={N_PERMUTATIONS}, two-sided, shuffled quarter labels): p = {p_value:.5f}")

    print(f"\nQ3 2025 own quarter return: {table.loc[table['quarter']=='2025Q3','quarter_return'].values}")
    print(f"Q3 2025 rank among matching quarters by return: "
          f"{(matches['quarter_return'] > matches.loc[matches['quarter']=='2025Q3','quarter_return'].values[0]).sum() + 1} of {len(matches)}")


if __name__ == "__main__":
    main()
