"""Failure analysis for the SPY walk-forward result: inspect what the
strategy actually did, rather than guessing why it underperformed.
"""

import numpy as np

from apex.data.loader import load_ohlcv
from apex.data.providers.yfinance_provider import YFinanceProvider
from apex.ensemble.aggregation import EnsembleModel
from apex.models.mean_reversion import MeanReversionModel
from apex.models.momentum import MomentumModel
from apex.research.backtest import walk_forward_backtest


def model_factory():
    return EnsembleModel([MomentumModel(lookback=20, horizon=5), MeanReversionModel(window=20, horizon=5)])


def main():
    df, _ = load_ohlcv(YFinanceProvider(), "SPY", "2010-01-01", "2025-01-01")
    features = df[[]]
    result = walk_forward_backtest(df["close"], features, model_factory, min_train_periods=756, retrain_every=21, cost_bps=5.0)

    pos = result.positions
    print("=== POSITION DISTRIBUTION ===")
    print(f"Mean position          : {pos.mean():.4f}")
    print(f"Mean |position|         : {pos.abs().mean():.4f}")
    print(f"% days flat (|pos|<0.05): {(pos.abs() < 0.05).mean():.1%}")
    print(f"% days long (pos>0.05) : {(pos > 0.05).mean():.1%}")
    print(f"% days short (pos<-0.05): {(pos < -0.05).mean():.1%}")
    print(f"Position quantiles     : {pos.quantile([0.1,0.25,0.5,0.75,0.9]).round(3).to_dict()}")

    print("\n=== TURNOVER / COST DRAG ===")
    turnover = pos.diff().abs()
    total_turnover = turnover.sum()
    cost_drag = total_turnover * 5.0 / 10_000
    print(f"Total turnover (sum |delta position|): {total_turnover:.2f}")
    print(f"Approx total cost drag on CAGR-scale : {cost_drag:.4f} (cumulative, not annualized)")

    print("\n=== SIGNAL STRENGTH BY MODEL ===")
    for col in result.contributions.columns:
        c = result.contributions[col].dropna()
        print(f"{col:15s}: mean={c.mean():.5f}  std={c.std():.5f}  mean|x|={c.abs().mean():.5f}")

    print("\n=== WHAT IF WE'D JUST BEEN LONG SPY WHENEVER POSITION > 0? ===")
    # crude check: does the sign of the position have ANY correlation with next-day return?
    asset_return = df["close"].pct_change()
    aligned_next_return = asset_return.reindex(pos.index).shift(-1)
    valid = pos.notna() & aligned_next_return.notna() & (pos != 0)
    corr = np.corrcoef(pos[valid], aligned_next_return[valid])[0, 1]
    print(f"Correlation(position[t], next-day return[t+1]): {corr:.4f}")

    hit_rate_when_long = (aligned_next_return[pos > 0.05] > 0).mean()
    hit_rate_when_short = (aligned_next_return[pos < -0.05] < 0).mean()
    print(f"Hit rate when long (next day positive) : {hit_rate_when_long:.1%}  (n={int((pos>0.05).sum())})")
    print(f"Hit rate when short (next day negative): {hit_rate_when_short:.1%}  (n={int((pos<-0.05).sum())})")

    print("\n=== BENCHMARK DRIFT MISSED WHILE FLAT/SHORT ===")
    flat_or_short_mask = (pos <= 0.05).reindex(result.benchmark_returns.index).fillna(True)
    missed_return = result.benchmark_returns[flat_or_short_mask].sum()
    print(f"Cumulative SPY return on days we were flat or short: {missed_return:.4f}")
    print(f"Cumulative SPY return on days we were long          : {result.benchmark_returns[~flat_or_short_mask].sum():.4f}")
    print(f"Total SPY cumulative return over OOS window          : {result.benchmark_returns.sum():.4f}")


if __name__ == "__main__":
    main()
