"""Regime-filtered timing test on real SPY data: does the momentum/mean-
reversion ensemble show genuine timing skill within any specific regime, even
though the pooled market-neutral result showed none? Reported honestly.
"""

from functools import partial

from apex.data.loader import load_ohlcv
from apex.data.providers.yfinance_provider import YFinanceProvider
from apex.ensemble.aggregation import EnsembleModel
from apex.models.mean_reversion import MeanReversionModel
from apex.models.momentum import MomentumModel
from apex.portfolio.sizing import volatility_target_sizing
from apex.regime.labeling import threshold_regime
from apex.research.backtest import walk_forward_backtest
from apex.research.regime_analysis import evaluate_by_regime


def model_factory():
    return EnsembleModel([MomentumModel(lookback=20, horizon=5), MeanReversionModel(window=20, horizon=5)])


def fmt(x):
    return "n/a" if x is None or x != x else f"{x:.4f}"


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

    regimes = threshold_regime(close)  # fully causal, rule-based (Phase 1, Module 3A baseline)
    asset_return = close.pct_change().loc[result.positions.index]

    print(f"OOS window: {result.positions.index[0].date()} -> {result.positions.index[-1].date()}")
    regime_counts = regimes.loc[regimes.index.intersection(result.positions.index)].value_counts()
    print(f"\nRegime day counts in OOS window:\n{regime_counts.to_string()}")

    print("\nEvaluating market-neutral timing skill WITHIN each regime (bootstrap n=1000, permutation n=1000)...")
    evaluations = evaluate_by_regime(
        result.positions, asset_return, regimes,
        cost_bps=5.0, min_periods=40, min_days_to_test=100,
        n_bootstrap=1000, n_permutations=1000, random_state=0,
    )

    print(f"\n{'Regime':<20}{'Days':>6}{'Sharpe':>10}{'90% CI':>22}{'p-value':>10}  Verdict")
    print("-" * 90)
    any_pass = False
    for regime, ev in evaluations.items():
        if ev.skipped:
            print(f"{regime:<20}{ev.n_days:>6}  -- skipped, fewer than min_days_to_test --")
            continue
        ci_str = f"[{ev.bootstrap.lower:.3f}, {ev.bootstrap.upper:.3f}]"
        passed = ev.bootstrap.excludes_zero and ev.bootstrap.point_estimate > 0 and ev.permutation.p_value < 0.05
        any_pass = any_pass or passed
        verdict = "PASSES (real skill)" if passed else "fails validation"
        print(f"{regime:<20}{ev.n_days:>6}{fmt(ev.sharpe):>10}{ci_str:>22}{fmt(ev.permutation.p_value):>10}  {verdict}")

    print("\n=== OVERALL VERDICT ===")
    if any_pass:
        print("At least one regime shows a statistically validated timing edge -- worth investigating further,")
        print("but still just ONE ticker / ONE parameterization; needs out-of-sample confirmation on other assets")
        print("before being treated as real (Volume III: multiple-testing bias from checking several regimes).")
    else:
        print("No regime shows a validated timing edge. Combined with the pooled market-neutral result,")
        print("this momentum/mean-reversion linear ensemble shows no genuine forecasting skill in any tested")
        print("slice of this data. Per the project's own rules, this signal family does not get promoted --")
        print("time to either try a fundamentally different model family or treat this as a documented dead end.")


if __name__ == "__main__":
    main()
