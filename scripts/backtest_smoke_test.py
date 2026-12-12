"""Phase 2 end-to-end: real SPY data through the walk-forward backtest,
reported honestly whatever the result is.
"""

import sys

from apex.data.loader import load_ohlcv
from apex.data.providers.yfinance_provider import YFinanceProvider
from apex.ensemble.aggregation import EnsembleModel
from apex.models.mean_reversion import MeanReversionModel
from apex.models.momentum import MomentumModel
from apex.research.backtest import walk_forward_backtest


def model_factory():
    return EnsembleModel([MomentumModel(lookback=20, horizon=5), MeanReversionModel(window=20, horizon=5)])


def fmt(x):
    return "n/a" if x != x else f"{x:.4f}"  # x != x catches NaN without importing math/numpy here


def main(ticker: str = "SPY", start: str = "2010-01-01", end: str = "2025-01-01") -> None:
    print(f"Fetching {ticker} {start}..{end}...")
    df, report = load_ohlcv(YFinanceProvider(), ticker, start, end)
    print(f"Rows: {len(df)}  |  Range: {df.index[0].date()} -> {df.index[-1].date()}")
    if report.warnings:
        print(f"Validation warnings: {report.warnings}")

    features = df[[]]  # models only use close directly in this phase; placeholder frame with matching index

    min_train = 756  # 3 years
    print(f"\nRunning expanding walk-forward backtest (min_train={min_train} days, retrain every 21 days, 5bps cost)...")
    result = walk_forward_backtest(
        df["close"], features, model_factory,
        min_train_periods=min_train, retrain_every=21, cost_bps=5.0,
    )

    print(f"\nOut-of-sample window: {result.strategy_returns.index[0].date()} -> {result.strategy_returns.index[-1].date()}  ({len(result.strategy_returns)} days)")
    print(f"Model refits: {result.refit_count}  (skipped for insufficient data: {result.skipped_refits})")

    print("\n=== STRATEGY (out-of-sample, net of costs) ===")
    for k, v in result.strategy_metrics.items():
        print(f"  {k:22s}: {fmt(v) if isinstance(v, float) else v}")

    print("\n=== BENCHMARK: SPY buy-and-hold (same window) ===")
    for k, v in result.benchmark_metrics.items():
        print(f"  {k:22s}: {fmt(v) if isinstance(v, float) else v}")

    strat_sharpe = result.strategy_metrics["sharpe"]
    bench_sharpe = result.benchmark_metrics["sharpe"]
    print("\n=== HONEST COMPARISON ===")
    if strat_sharpe != strat_sharpe or bench_sharpe != bench_sharpe:
        print("  Sharpe undefined for one side (zero volatility) — cannot compare.")
    elif strat_sharpe > bench_sharpe:
        print(f"  Strategy Sharpe ({strat_sharpe:.3f}) > benchmark Sharpe ({bench_sharpe:.3f}).")
        print("  This is ONE walk-forward run on ONE ticker — not statistically validated (no bootstrap,")
        print("  no permutation test, no multi-asset check). Per the skill's own rules, that validation")
        print("  is required before this counts as a real edge, not just this single backtest.")
    else:
        print(f"  Strategy Sharpe ({strat_sharpe:.3f}) <= benchmark Sharpe ({bench_sharpe:.3f}).")
        print("  The strategy did not beat buy-and-hold on a risk-adjusted basis in this window.")
        print("  That's a valid, expected research outcome for a first-pass two-model linear ensemble —")
        print("  reporting it plainly rather than tuning until it looks better.")
        # (note: avoid em-dash/non-ASCII chars in console prints -- Windows terminal codepage mangles them)

    print("\nPer-refit ensemble weights (last 5 refits):")
    for w in result.weights_history[-5:]:
        print(f"  {w}")


if __name__ == "__main__":
    ticker = sys.argv[1] if len(sys.argv) > 1 else "SPY"
    main(ticker=ticker)
