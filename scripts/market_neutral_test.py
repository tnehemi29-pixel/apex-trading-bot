"""Market-neutral test: strip the average long-bias out of the vol-targeted
position series (causally) and check whether what's left -- pure timing
variation -- has any real skill on its own. Reported honestly either way.
"""

from functools import partial

from apex.data.loader import load_ohlcv
from apex.data.providers.yfinance_provider import YFinanceProvider
from apex.ensemble.aggregation import EnsembleModel
from apex.models.mean_reversion import MeanReversionModel
from apex.models.momentum import MomentumModel
from apex.portfolio.sizing import demean_positions_causal, volatility_target_sizing
from apex.research.backtest import net_strategy_returns, walk_forward_backtest
from apex.research.metrics import sharpe_ratio, summarize
from apex.research.validation import block_bootstrap_metric, permutation_test


def model_factory():
    return EnsembleModel([MomentumModel(lookback=20, horizon=5), MeanReversionModel(window=20, horizon=5)])


def fmt(x):
    return "n/a" if x != x else f"{x:.4f}"


def main():
    df, _ = load_ohlcv(YFinanceProvider(), "SPY", "2010-01-01", "2025-01-01")
    features = df[[]]
    close = df["close"]

    sizing_fn = partial(volatility_target_sizing, target_annual_vol=0.10, max_leverage=1.0, min_confidence=0.05)
    result = walk_forward_backtest(
        close, features, model_factory,
        min_train_periods=756, retrain_every=21, cost_bps=5.0,
        position_sizing_fn=sizing_fn,
    )

    neutral_positions = demean_positions_causal(result.positions, min_periods=60)
    asset_return = close.pct_change().loc[result.positions.index]
    neutral_returns = net_strategy_returns(neutral_positions, asset_return, cost_bps=5.0).fillna(0)

    print(f"OOS window: {result.positions.index[0].date()} -> {result.positions.index[-1].date()}")
    print(f"Mean position, original (long-biased): {result.positions.mean():.4f}")
    print(f"Mean position, market-neutral         : {neutral_positions.mean():.6f}  (should be ~0)")

    print("\n=== MARKET-NEUTRAL STRATEGY METRICS ===")
    neutral_metrics = summarize(neutral_returns)
    for k, v in neutral_metrics.items():
        print(f"  {k:22s}: {fmt(v) if isinstance(v, float) else v}")

    print("\n=== ORIGINAL (LONG-BIASED) FOR COMPARISON ===")
    for k, v in result.strategy_metrics.items():
        print(f"  {k:22s}: {fmt(v) if isinstance(v, float) else v}")

    print("\n=== BOOTSTRAP CI ON MARKET-NEUTRAL SHARPE (90%, block=20, n=1000) ===")
    boot = block_bootstrap_metric(neutral_returns, sharpe_ratio, n_bootstrap=1000, block_size=20, ci=0.90, random_state=0)
    print(f"Point estimate: {boot.point_estimate:.4f}")
    print(f"90% CI        : [{boot.lower:.4f}, {boot.upper:.4f}]")
    print(f"Excludes zero : {boot.excludes_zero}")

    print("\n=== PERMUTATION TEST ON MARKET-NEUTRAL POSITIONS (n=1000) ===")
    perm = permutation_test(neutral_positions, asset_return, cost_bps=5.0, metric_fn=sharpe_ratio, n_permutations=1000, random_state=0)
    print(f"Observed Sharpe   : {perm.observed_metric:.4f}")
    print(f"Null distribution : mean={perm.null_mean:.4f}  std={perm.null_std:.4f}")
    print(f"p-value           : {perm.p_value:.4f}")

    print("\n=== VERDICT ===")
    if boot.excludes_zero and perm.p_value < 0.05:
        print("Market-neutral version PASSES both checks: there IS a genuine timing signal")
        print("independent of the long-market bias.")
    else:
        reasons = []
        if not boot.excludes_zero:
            reasons.append("bootstrap CI on Sharpe includes zero")
        if perm.p_value >= 0.05:
            reasons.append(f"permutation p-value ({perm.p_value:.4f}) >= 0.05")
        print(f"Market-neutral version FAILS validation ({', '.join(reasons)}).")
        print("Once the long-market bias is removed, there is no demonstrated genuine timing skill")
        print("in this momentum/mean-reversion ensemble. The original result's Sharpe was almost")
        print("entirely attributable to being long, on average, during a bull market.")


if __name__ == "__main__":
    main()
