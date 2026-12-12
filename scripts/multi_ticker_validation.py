"""Research Question #22: does the momentum/mean-reversion ensemble's
Bull-regime edge (found on SPY) replicate on other liquid, diverse ETFs, or
was it specific to SPY? Runs the EXACT same validated methodology already
used for SPY -- same models, same sizing, same statistical tests -- across a
modest, deliberately diverse universe (broad equity, growth, small-cap,
sectors, international, gold, long bonds), not the full 30+ ticker list from
the spec. No new infrastructure; every function here already has its own
test coverage.

Reports honestly per ticker: pooled validated? market-neutral validated?
best regime (if any) validated? This is not guaranteed to find anything --
that's the point of actually running it instead of assuming.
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

# Deliberately diverse, not just correlated equity proxies -- if the edge
# only shows up in SPY-like large-cap equity, that's itself an important,
# honest finding, not a reason to keep adding more S&P look-alikes.
UNIVERSE = ["SPY", "QQQ", "IWM", "XLK", "XLF", "XLE", "GLD", "TLT", "VEA"]

START, END = "2010-01-01", "2025-01-01"
MIN_TRAIN_PERIODS = 756
RETRAIN_EVERY = 21
COST_BPS = 5.0
SIZING_FN = partial(volatility_target_sizing, target_annual_vol=0.10, max_leverage=1.0, min_confidence=0.05)
N_BOOTSTRAP = 500
N_PERMUTATIONS = 500


def model_factory():
    return EnsembleModel([MomentumModel(lookback=20, horizon=5), MeanReversionModel(window=20, horizon=5)])


def evaluate_ticker(ticker: str) -> dict:
    df, report = load_ohlcv(YFinanceProvider(), ticker, START, END)
    close = df["close"]
    features = df[[]]

    if len(close) < MIN_TRAIN_PERIODS + 100:
        return {"ticker": ticker, "error": f"insufficient history ({len(close)} rows)"}

    result = walk_forward_backtest(
        close, features, model_factory,
        min_train_periods=MIN_TRAIN_PERIODS, retrain_every=RETRAIN_EVERY, cost_bps=COST_BPS,
        position_sizing_fn=SIZING_FN,
    )
    asset_return = close.pct_change().loc[result.positions.index]

    pooled_boot = block_bootstrap_metric(result.strategy_returns, sharpe_ratio, n_bootstrap=N_BOOTSTRAP, block_size=20, random_state=0)
    pooled_perm = permutation_test(result.positions, asset_return, COST_BPS, sharpe_ratio, n_permutations=N_PERMUTATIONS, random_state=0)
    pooled_pass = pooled_boot.excludes_zero and pooled_boot.point_estimate > 0 and pooled_perm.p_value < 0.05

    neutral_positions = demean_positions_causal(result.positions, min_periods=60)
    neutral_returns = net_strategy_returns(neutral_positions, asset_return, COST_BPS).fillna(0)
    neutral_boot = block_bootstrap_metric(neutral_returns, sharpe_ratio, n_bootstrap=N_BOOTSTRAP, block_size=20, random_state=0)
    neutral_perm = permutation_test(neutral_positions, asset_return, COST_BPS, sharpe_ratio, n_permutations=N_PERMUTATIONS, random_state=0)
    neutral_pass = neutral_boot.excludes_zero and neutral_boot.point_estimate > 0 and neutral_perm.p_value < 0.05

    regimes = threshold_regime(close)
    regime_evals = evaluate_by_regime(
        result.positions, asset_return, regimes, cost_bps=COST_BPS, min_periods=40, min_days_to_test=100,
        n_bootstrap=N_BOOTSTRAP, n_permutations=N_PERMUTATIONS, random_state=0,
    )
    passing_regimes = [
        (name, ev.sharpe, ev.permutation.p_value) for name, ev in regime_evals.items()
        if not ev.skipped and ev.bootstrap.excludes_zero and ev.bootstrap.point_estimate > 0 and ev.permutation.p_value < 0.05
    ]

    return {
        "ticker": ticker,
        "data_warnings": report.warnings,
        "pooled_sharpe": result.strategy_metrics["sharpe"],
        "benchmark_sharpe": result.benchmark_metrics["sharpe"],
        "pooled_pass": pooled_pass,
        "pooled_p": pooled_perm.p_value,
        "neutral_pass": neutral_pass,
        "neutral_p": neutral_perm.p_value,
        "passing_regimes": passing_regimes,
    }


def main():
    results = []
    for ticker in UNIVERSE:
        print(f"=== {ticker} ===")
        try:
            r = evaluate_ticker(ticker)
        except Exception as exc:
            r = {"ticker": ticker, "error": f"{type(exc).__name__}: {exc}"}
        results.append(r)
        if "error" in r:
            print(f"  FAILED: {r['error']}")
        else:
            print(f"  pooled: sharpe={r['pooled_sharpe']:.3f} pass={r['pooled_pass']} (p={r['pooled_p']:.3f}) | "
                  f"benchmark sharpe={r['benchmark_sharpe']:.3f}")
            print(f"  market-neutral: pass={r['neutral_pass']} (p={r['neutral_p']:.3f})")
            print(f"  passing regimes: {r['passing_regimes'] if r['passing_regimes'] else 'none'}")

    print("\n\n=== SUMMARY: RESEARCH QUESTION #22 ===")
    print(f"{'Ticker':<8}{'Pooled':<10}{'MktNeutral':<12}{'Any Regime':<12}{'Notes'}")
    print("-" * 70)
    any_validated_anywhere = False
    for r in results:
        if "error" in r:
            print(f"{r['ticker']:<8}{'ERROR':<10}{'':<12}{'':<12}{r['error']}")
            continue
        any_regime_pass = len(r["passing_regimes"]) > 0
        any_validated_anywhere = any_validated_anywhere or r["pooled_pass"] or r["neutral_pass"] or any_regime_pass
        notes = ", ".join(f"{name}(p={p:.3f})" for name, sh, p in r["passing_regimes"]) or "-"
        print(f"{r['ticker']:<8}{str(r['pooled_pass']):<10}{str(r['neutral_pass']):<12}{str(any_regime_pass):<12}{notes}")

    print("\n=== ANSWER ===")
    if not any_validated_anywhere:
        print("No ticker in this universe shows a validated edge anywhere (pooled, market-neutral, or any regime).")
        print("Honest conclusion: this specific momentum/mean-reversion ensemble does not generalize beyond")
        print("whatever was found for SPY, OR the SPY Bull-regime finding itself doesn't replicate even there")
        print("under this run. Either way: multi-fund selection with THIS signal does not currently improve on")
        print("SPY-only. That is a real answer, not a reason to keep tuning until something passes.")
    else:
        validated_tickers = [r["ticker"] for r in results if "error" not in r and (r["pooled_pass"] or r["neutral_pass"] or r["passing_regimes"])]
        print(f"Validated edge found somewhere for: {validated_tickers}")
        print("This is still a single walk-forward run per ticker with one parameterization -- promotion still")
        print("requires the same scrutiny as everything else in this project (Volume III), not automatic trust.")


if __name__ == "__main__":
    main()
