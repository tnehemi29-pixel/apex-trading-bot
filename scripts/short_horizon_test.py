"""Test a short-horizon (1-day), smaller-size variant against the same full
validation pipeline as the validated 5-day version -- horizon=1 is a
different, unvalidated strategy, not a parameter tweak on a proven one.
Reused infrastructure throughout (models/EnsembleModel/backtest/validation
already support arbitrary horizon and sizing params -- no new core code).
"""

from functools import partial

from apex.data.loader import load_ohlcv
from apex.data.providers.yfinance_provider import YFinanceProvider
from apex.ensemble.aggregation import EnsembleModel
from apex.models.mean_reversion import MeanReversionModel
from apex.models.momentum import MomentumModel
from apex.portfolio.sizing import demean_positions_causal, volatility_target_sizing
from apex.regime.labeling import threshold_regime
from apex.research.backtest import net_strategy_returns, walk_forward_backtest
from apex.research.metrics import sharpe_ratio
from apex.research.regime_analysis import evaluate_by_regime
from apex.research.validation import block_bootstrap_metric, permutation_test

HORIZON = 1
TARGET_ANNUAL_VOL = 0.05   # smaller than the validated version's 0.10
MAX_LEVERAGE = 0.5         # smaller than the validated version's 1.0


def model_factory():
    return EnsembleModel([MomentumModel(lookback=20, horizon=HORIZON), MeanReversionModel(window=20, horizon=HORIZON)])


def fmt(x):
    return "n/a" if x is None or x != x else f"{x:.4f}"


def main():
    df, _ = load_ohlcv(YFinanceProvider(), "SPY", "2010-01-01", "2025-01-01")
    features = df[[]]
    close = df["close"]

    sizing_fn = partial(volatility_target_sizing, target_annual_vol=TARGET_ANNUAL_VOL, max_leverage=MAX_LEVERAGE, min_confidence=0.05)
    result = walk_forward_backtest(
        close, features, model_factory,
        min_train_periods=756, retrain_every=21, cost_bps=5.0,
        position_sizing_fn=sizing_fn,
    )

    print(f"=== SHORT-HORIZON VARIANT: horizon={HORIZON}d, target_vol={TARGET_ANNUAL_VOL:.0%}, max_leverage={MAX_LEVERAGE} ===")
    print(f"OOS window: {result.strategy_returns.index[0].date()} -> {result.strategy_returns.index[-1].date()}")
    print(f"Mean |position|: {result.positions.abs().mean():.4f}")
    turnover = result.positions.diff().abs().sum()
    print(f"Total turnover (sum |delta position|): {turnover:.1f}  (vs ~well under 100 for the 5-day version)")

    print("\n--- Strategy metrics (pooled, net of costs) ---")
    for k, v in result.strategy_metrics.items():
        print(f"  {k:22s}: {fmt(v) if isinstance(v, float) else v}")
    print("\n--- Benchmark (SPY buy-and-hold, same window) ---")
    for k, v in result.benchmark_metrics.items():
        print(f"  {k:22s}: {fmt(v) if isinstance(v, float) else v}")

    print("\n--- Pooled bootstrap + permutation (does the raw Sharpe survive scrutiny?) ---")
    boot = block_bootstrap_metric(result.strategy_returns, sharpe_ratio, n_bootstrap=1000, block_size=20, random_state=0)
    print(f"Bootstrap 90% CI: [{boot.lower:.4f}, {boot.upper:.4f}]  excludes_zero={boot.excludes_zero}")
    asset_return = close.pct_change().loc[result.positions.index]
    perm = permutation_test(result.positions, asset_return, cost_bps=5.0, metric_fn=sharpe_ratio, n_permutations=1000, random_state=0)
    print(f"Permutation p-value: {perm.p_value:.4f}")

    print("\n--- Market-neutral (strip long-bias, isolate timing skill) ---")
    neutral_positions = demean_positions_causal(result.positions, min_periods=60)
    neutral_returns = net_strategy_returns(neutral_positions, asset_return, cost_bps=5.0).fillna(0)
    neutral_sharpe = sharpe_ratio(neutral_returns)
    neutral_boot = block_bootstrap_metric(neutral_returns, sharpe_ratio, n_bootstrap=1000, block_size=20, random_state=0)
    neutral_perm = permutation_test(neutral_positions, asset_return, cost_bps=5.0, metric_fn=sharpe_ratio, n_permutations=1000, random_state=0)
    print(f"Market-neutral Sharpe: {neutral_sharpe:.4f}  CI=[{neutral_boot.lower:.4f}, {neutral_boot.upper:.4f}]  p={neutral_perm.p_value:.4f}")

    print("\n--- Regime-filtered (does it work specifically in Bull regimes, like the 5-day version?) ---")
    regimes = threshold_regime(close)
    evaluations = evaluate_by_regime(result.positions, asset_return, regimes, cost_bps=5.0, min_periods=40, min_days_to_test=100, n_bootstrap=500, n_permutations=500, random_state=0)
    for regime, ev in evaluations.items():
        if ev.skipped:
            print(f"  {regime:<20} skipped ({ev.n_days} days)")
        else:
            print(f"  {regime:<20} n={ev.n_days:<5} sharpe={fmt(ev.sharpe):<8} p={fmt(ev.permutation.p_value)}")

    print("\n=== VERDICT ===")
    pooled_pass = boot.excludes_zero and perm.p_value < 0.05
    neutral_pass = neutral_boot.excludes_zero and neutral_boot.point_estimate > 0 and neutral_perm.p_value < 0.05
    regime_pass = any(
        (not ev.skipped) and ev.bootstrap.excludes_zero and ev.bootstrap.point_estimate > 0 and ev.permutation.p_value < 0.05
        for ev in evaluations.values()
    )
    print(f"Pooled validated       : {pooled_pass}")
    print(f"Market-neutral validated: {neutral_pass}")
    print(f"Any regime validated   : {regime_pass}")
    if not (pooled_pass or neutral_pass or regime_pass):
        print("\nNo validated edge anywhere for the 1-day-horizon variant. Given the turnover/cost figures above,")
        print("this is very likely transaction costs eating a noisy signal, consistent with the concern raised")
        print("before building this. Recommendation: do NOT wire this into notifications/orders.")


if __name__ == "__main__":
    main()
