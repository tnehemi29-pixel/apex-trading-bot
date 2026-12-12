"""Run the statistical validation gate (Module 10) on the real, fixed-sizing
SPY result. Report honestly -- this might well show the edge doesn't survive
scrutiny, which is a valid and useful outcome, not a failure to hide.
"""

from functools import partial

from apex.data.loader import load_ohlcv
from apex.data.providers.yfinance_provider import YFinanceProvider
from apex.ensemble.aggregation import EnsembleModel
from apex.models.mean_reversion import MeanReversionModel
from apex.models.momentum import MomentumModel
from apex.portfolio.sizing import volatility_target_sizing
from apex.research.backtest import walk_forward_backtest
from apex.research.metrics import sharpe_ratio
from apex.research.validation import block_bootstrap_metric, permutation_test


def model_factory():
    return EnsembleModel([MomentumModel(lookback=20, horizon=5), MeanReversionModel(window=20, horizon=5)])


def main():
    df, _ = load_ohlcv(YFinanceProvider(), "SPY", "2010-01-01", "2025-01-01")
    features = df[[]]

    sizing_fn = partial(volatility_target_sizing, target_annual_vol=0.10, max_leverage=1.0, min_confidence=0.05)
    result = walk_forward_backtest(
        df["close"], features, model_factory,
        min_train_periods=756, retrain_every=21, cost_bps=5.0,
        position_sizing_fn=sizing_fn,
    )

    print(f"OOS window: {result.strategy_returns.index[0].date()} -> {result.strategy_returns.index[-1].date()}")
    print(f"Observed strategy Sharpe: {result.strategy_metrics['sharpe']:.4f}")
    print(f"Observed benchmark Sharpe: {result.benchmark_metrics['sharpe']:.4f}")

    print("\n=== BLOCK BOOTSTRAP CI ON STRATEGY SHARPE (90%, block=20 days, n=1000) ===")
    boot = block_bootstrap_metric(result.strategy_returns, sharpe_ratio, n_bootstrap=1000, block_size=20, ci=0.90, random_state=0)
    print(f"Point estimate: {boot.point_estimate:.4f}")
    print(f"90% CI        : [{boot.lower:.4f}, {boot.upper:.4f}]")
    print(f"Excludes zero : {boot.excludes_zero}")

    print("\n=== PERMUTATION TEST: is position TIMING better than a random alignment? (n=1000) ===")
    perm = permutation_test(
        result.positions, df["close"].pct_change().loc[result.positions.index],
        cost_bps=5.0, metric_fn=sharpe_ratio, n_permutations=1000, random_state=0,
    )
    print(f"Observed Sharpe   : {perm.observed_metric:.4f}")
    print(f"Null distribution : mean={perm.null_mean:.4f}  std={perm.null_std:.4f}")
    print(f"p-value           : {perm.p_value:.4f}")

    print("\n=== VERDICT (per Volume III/VII: reject the edge if it doesn't survive this) ===")
    if boot.excludes_zero and perm.p_value < 0.05:
        print("PASSES both checks: Sharpe CI excludes zero AND timing beats random alignment at p<0.05.")
    elif not boot.excludes_zero:
        print("FAILS bootstrap check: the Sharpe confidence interval includes zero -- can't rule out")
        print("that the risk-adjusted return is just noise given how little data we have.")
        if perm.p_value >= 0.05:
            print("ALSO fails the permutation test (p={:.4f} >= 0.05): the specific timing of these".format(perm.p_value))
            print("positions is not distinguishable from a random alignment with the same signal statistics.")
        print("\nPer the project's own rules: this strategy has NOT earned the right to be called a real")
        print("edge yet. It stays in research, not promoted, regardless of the raw Sharpe number.")
    else:
        print(f"Bootstrap CI excludes zero but permutation p-value ({perm.p_value:.4f}) >= 0.05:")
        print("mixed signal -- timing specifically isn't shown to beat chance. Treat as unresolved, not validated.")


if __name__ == "__main__":
    main()
