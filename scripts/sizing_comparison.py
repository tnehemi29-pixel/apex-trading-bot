"""A/B the two position-sizing strategies on real SPY data, same signals,
same everything else -- honest comparison, whatever it shows.
"""

from functools import partial

from apex.data.loader import load_ohlcv
from apex.data.providers.yfinance_provider import YFinanceProvider
from apex.ensemble.aggregation import EnsembleModel
from apex.models.mean_reversion import MeanReversionModel
from apex.models.momentum import MomentumModel
from apex.portfolio.sizing import confidence_scaled_sizing, volatility_target_sizing
from apex.research.backtest import walk_forward_backtest


def model_factory():
    return EnsembleModel([MomentumModel(lookback=20, horizon=5), MeanReversionModel(window=20, horizon=5)])


def fmt(x):
    return "n/a" if x != x else f"{x:.4f}"


def print_metrics(label, metrics):
    print(f"\n--- {label} ---")
    for k, v in metrics.items():
        print(f"  {k:22s}: {fmt(v) if isinstance(v, float) else v}")


def main():
    df, _ = load_ohlcv(YFinanceProvider(), "SPY", "2010-01-01", "2025-01-01")
    features = df[[]]

    common = dict(min_train_periods=756, retrain_every=21, cost_bps=5.0)

    old = walk_forward_backtest(df["close"], features, model_factory, position_sizing_fn=confidence_scaled_sizing, **common)
    new = walk_forward_backtest(
        df["close"], features, model_factory,
        position_sizing_fn=partial(volatility_target_sizing, target_annual_vol=0.10, max_leverage=1.0, min_confidence=0.05),
        **common,
    )

    print(f"OOS window: {old.strategy_returns.index[0].date()} -> {old.strategy_returns.index[-1].date()}")
    print(f"Mean |position| -- confidence-scaled (old): {old.positions.abs().mean():.4f}")
    print(f"Mean |position| -- vol-targeted (fix)      : {new.positions.abs().mean():.4f}")

    print_metrics("OLD: confidence-scaled sizing", old.strategy_metrics)
    print_metrics("NEW: volatility-targeted sizing", new.strategy_metrics)
    print_metrics("BENCHMARK: SPY buy-and-hold", old.benchmark_metrics)

    print("\n=== VERDICT ===")
    old_sharpe, new_sharpe, bench_sharpe = old.strategy_metrics["sharpe"], new.strategy_metrics["sharpe"], old.benchmark_metrics["sharpe"]
    print(f"Sharpe: old={old_sharpe:.3f}  new={new_sharpe:.3f}  benchmark={bench_sharpe:.3f}")
    if new_sharpe > old_sharpe:
        print("Vol-targeted sizing improved Sharpe over the naive confidence-scaled approach.")
    else:
        print("Vol-targeted sizing did NOT improve Sharpe over the naive approach -- reporting as-is.")
    if new_sharpe > bench_sharpe:
        print("The fixed sizing also beats SPY buy-and-hold on this single run.")
    else:
        print("Still does not beat SPY buy-and-hold on this single run.")
    print("\nReminder: this is ONE walk-forward run on ONE ticker with ONE parameter choice for target_vol/leverage.")
    print("Per Volume III, that is not yet statistically validated evidence -- it's one data point.")


if __name__ == "__main__":
    main()
