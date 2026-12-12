"""Re-test with enough statistical power to actually apply a Bonferroni
correction, and the corrected threshold itself -- the first multi-ticker run
used only 500 permutations (floor p-value 1/501 = 0.002), which can't ever
survive a 36-test correction (0.05/36 = 0.00139). This reruns with 9999
permutations (floor 1/10000 = 0.0001) on exactly the ticker/regime pairs that
initially passed, nothing else -- not fishing for new hits, just properly
scrutinizing the ones already found.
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

START, END = "2010-01-01", "2025-01-01"
MIN_TRAIN_PERIODS = 756
RETRAIN_EVERY = 21
COST_BPS = 5.0
SIZING_FN = partial(volatility_target_sizing, target_annual_vol=0.10, max_leverage=1.0, min_confidence=0.05)

N_TOTAL_TESTS = 36  # 9 tickers x 4 regimes, from the original run
BONFERRONI_THRESHOLD = 0.05 / N_TOTAL_TESTS

N_BOOTSTRAP = 2000
N_PERMUTATIONS = 4999  # floor 1/5000 = 0.0002, still comfortably under the 0.00139 Bonferroni bar, cheaper to run

# ticker -> regimes that showed p < 0.05 in the original (underpowered) run
CANDIDATES = {
    "SPY": ["Bull / High Vol", "Bull / Low Vol"],
    "IWM": ["Bull / High Vol", "Bull / Low Vol"],
    "XLF": ["Bull / High Vol", "Bull / Low Vol"],
    "XLE": ["Bear / Low Vol"],
    "GLD": ["Bear / High Vol", "Bull / High Vol"],
    "TLT": ["Bear / Low Vol", "Bull / Low Vol"],
    "VEA": ["Bull / High Vol", "Bull / Low Vol"],
}


def model_factory():
    return EnsembleModel([MomentumModel(lookback=20, horizon=5), MeanReversionModel(window=20, horizon=5)])


def main():
    print(f"Bonferroni-corrected threshold for {N_TOTAL_TESTS} original tests: {BONFERRONI_THRESHOLD:.5f}")
    print(f"Permutation floor at n={N_PERMUTATIONS}: {1/(N_PERMUTATIONS+1):.5f}\n")

    survivors = []
    for ticker, candidate_regimes in CANDIDATES.items():
        print(f"=== {ticker} ===")
        df, _ = load_ohlcv(YFinanceProvider(), ticker, START, END)
        close = df["close"]
        features = df[[]]

        result = walk_forward_backtest(
            close, features, model_factory,
            min_train_periods=MIN_TRAIN_PERIODS, retrain_every=RETRAIN_EVERY, cost_bps=COST_BPS,
            position_sizing_fn=SIZING_FN,
        )
        asset_return = close.pct_change().loc[result.positions.index]
        regimes = threshold_regime(close)

        evaluations = evaluate_by_regime(
            result.positions, asset_return, regimes, cost_bps=COST_BPS, min_periods=40, min_days_to_test=100,
            n_bootstrap=N_BOOTSTRAP, n_permutations=N_PERMUTATIONS, random_state=0,
        )

        for regime_name in candidate_regimes:
            ev = evaluations.get(regime_name)
            if ev is None or ev.skipped:
                print(f"  {regime_name}: skipped (insufficient days)")
                continue
            survives = ev.bootstrap.excludes_zero and ev.bootstrap.point_estimate > 0 and ev.permutation.p_value < BONFERRONI_THRESHOLD
            print(f"  {regime_name}: sharpe={ev.sharpe:.3f} p={ev.permutation.p_value:.5f} "
                  f"bootstrap_CI=[{ev.bootstrap.lower:.3f},{ev.bootstrap.upper:.3f}] "
                  f"-> {'SURVIVES Bonferroni correction' if survives else 'does NOT survive correction'}")
            if survives:
                survivors.append((ticker, regime_name, ev.sharpe, ev.permutation.p_value))

    print("\n=== FINAL ANSWER, PROPERLY CORRECTED ===")
    if not survivors:
        print("NONE of the originally-flagged ticker/regime combinations survive a proper Bonferroni correction.")
        print("The apparent '7 out of 9 tickers validated' result from the first run was a multiple-testing")
        print("artifact combined with an underpowered permutation test, not real evidence of a broad edge.")
        print("Honest conclusion for Research Question #22: this signal does not show a validated edge across")
        print("the tested universe once properly corrected. Multi-fund selection with this signal does not")
        print("currently improve on SPY-only trading -- and even the original SPY-only Bull-regime finding")
        print("should be treated with more caution than it was given at the time.")
    else:
        print(f"Survives proper correction: {survivors}")
        print("This is a much smaller, much more credible set. Still single-run, single-parameterization --")
        print("would need out-of-sample confirmation (different time split) before treating as deployable.")


if __name__ == "__main__":
    main()
