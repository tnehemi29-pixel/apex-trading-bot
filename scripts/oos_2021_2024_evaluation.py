"""Frozen 2021-2024 out-of-sample evaluation. Methodology is entirely defined
by research/2021_2024_oos_validation_spec.md, committed BEFORE this script
was run against real 2021-2024 numbers. Do not edit the success criteria,
correction method, or candidate list here without first amending the spec
and logging why (see research/research_log.md).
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
from apex.research.validation import block_bootstrap_metric, permutation_test

CANDIDATES = [
    ("SPY", "Bull / High Vol"),
    ("IWM", "Bull / High Vol"),
    ("IWM", "Bull / Low Vol"),
    ("XLF", "Bull / Low Vol"),
    ("TLT", "Bull / Low Vol"),
    ("VEA", "Bull / Low Vol"),
]
TICKERS = sorted({t for t, _ in CANDIDATES})

DEV_START, DEV_END = "2013-01-01", "2020-12-31"
OOS_START, OOS_END = "2021-01-01", "2024-12-31"

MIN_TRAIN_PERIODS = 756
RETRAIN_EVERY = 21
PRIMARY_COST_BPS = 5.0
COST_LEVELS = {"zero": 0.0, "low": 2.0, "moderate": 5.0, "conservative": 15.0}
SIZING_FN = partial(volatility_target_sizing, target_annual_vol=0.10, max_leverage=1.0, min_confidence=0.05)

N_BOOTSTRAP = 2000
N_PERMUTATIONS = 5000
N_PLACEBO_SHIFTS = 500
MIN_OBS = 60
BONFERRONI_THRESHOLD = 0.05 / len(CANDIDATES)
SHARPE_ECONOMIC_FLOOR = 0.3


def model_factory():
    return EnsembleModel([MomentumModel(lookback=20, horizon=5), MeanReversionModel(window=20, horizon=5)])


def load_ticker_data(ticker: str) -> dict:
    df, _ = load_ohlcv(YFinanceProvider(), ticker, "2010-01-01", "2025-01-01")
    close = df["close"]
    features = df[[]]
    result = walk_forward_backtest(
        close, features, model_factory,
        min_train_periods=MIN_TRAIN_PERIODS, retrain_every=RETRAIN_EVERY, cost_bps=PRIMARY_COST_BPS,
        position_sizing_fn=SIZING_FN,
    )
    asset_return = close.pct_change().loc[result.positions.index]
    regimes = threshold_regime(close).reindex(result.positions.index)
    return {"close": close, "positions": result.positions, "asset_return": asset_return, "regimes": regimes}


def regime_period_slice(data: dict, regime_name: str, start: str, end: str):
    idx = data["positions"].index
    mask = (idx >= start) & (idx <= end) & (data["regimes"] == regime_name)
    dates = idx[mask]
    return data["positions"].loc[dates], data["asset_return"].loc[dates], dates


def evaluate_period(data: dict, regime_name: str, start: str, end: str, cost_bps: float = PRIMARY_COST_BPS,
                     n_bootstrap: int = N_BOOTSTRAP, n_permutations: int = N_PERMUTATIONS) -> dict:
    positions, asset_return, dates = regime_period_slice(data, regime_name, start, end)
    n_obs = len(dates)
    if n_obs < MIN_OBS:
        return {"n_obs": n_obs, "inconclusive": True}

    neutral = demean_positions_causal(positions, min_periods=min(40, n_obs // 2))
    returns = net_strategy_returns(neutral, asset_return, cost_bps).fillna(0)
    stats = summarize(returns)

    boot = block_bootstrap_metric(returns, sharpe_ratio, n_bootstrap=n_bootstrap, block_size=10, random_state=0)
    perm = permutation_test(neutral, asset_return, cost_bps, sharpe_ratio, n_permutations=n_permutations,
                             random_state=0, min_shift=max(5, n_obs // 6))

    n_trades = int((positions.diff().abs() > 1e-9).sum())
    n_years = pd.Series(dates).dt.year.nunique()

    quarterly = returns.groupby(pd.PeriodIndex(returns.index, freq="Q")).sum()
    total_return = returns.sum()
    max_quarter_share = float((quarterly.abs().max() / abs(total_return))) if total_return != 0 else float("nan")

    return {
        "n_obs": n_obs, "inconclusive": False, "n_trades": n_trades, "n_years": n_years,
        "max_quarter_share_of_total": max_quarter_share,
        "sharpe": stats["sharpe"], "cagr": stats["cagr"], "vol": stats["annualized_volatility"],
        "max_drawdown": stats["max_drawdown"], "profit_factor": stats["profit_factor"], "win_rate": stats["win_rate"],
        "avg_daily_return": float(returns.mean()),
        "bootstrap_lower": boot.lower, "bootstrap_upper": boot.upper, "bootstrap_excludes_zero": boot.excludes_zero,
        "permutation_p": perm.p_value,
    }


def cost_sensitivity(data: dict, regime_name: str, start: str, end: str) -> dict:
    positions, asset_return, dates = regime_period_slice(data, regime_name, start, end)
    if len(dates) < MIN_OBS:
        return {}
    neutral = demean_positions_causal(positions, min_periods=min(40, len(dates) // 2))
    out = {}
    for label, bps in COST_LEVELS.items():
        returns = net_strategy_returns(neutral, asset_return, bps).fillna(0)
        out[label] = {"sharpe": sharpe_ratio(returns), "cagr": summarize(returns)["cagr"]}
    return out


def placebo_test(data: dict, regime_name: str, start: str, end: str, n_shifts: int = N_PLACEBO_SHIFTS) -> dict:
    rng = np.random.default_rng(0)
    full_idx = data["positions"].index
    n_total = len(full_idx)
    regime_values = data["regimes"].to_numpy()

    real_eval = evaluate_period(data, regime_name, start, end)
    if real_eval.get("inconclusive"):
        return {"skipped": True}
    real_sharpe = real_eval["sharpe"]

    placebo_sharpes = []
    min_shift, max_shift = 60, n_total - 60
    for _ in range(n_shifts):
        shift = rng.integers(min_shift, max_shift)
        shifted_regimes = pd.Series(np.roll(regime_values, shift), index=full_idx)
        mask = (full_idx >= start) & (full_idx <= end) & (shifted_regimes == regime_name)
        dates = full_idx[mask]
        if len(dates) < MIN_OBS:
            continue
        positions = data["positions"].loc[dates]
        asset_return = data["asset_return"].loc[dates]
        neutral = demean_positions_causal(positions, min_periods=min(40, len(dates) // 2))
        returns = net_strategy_returns(neutral, asset_return, PRIMARY_COST_BPS).fillna(0)
        placebo_sharpes.append(sharpe_ratio(returns))

    placebo_sharpes = np.array([s for s in placebo_sharpes if s == s])  # drop NaN
    if len(placebo_sharpes) == 0:
        return {"skipped": True}
    percentile = float((placebo_sharpes < real_sharpe).mean())
    return {
        "skipped": False, "real_sharpe": real_sharpe, "n_valid_shifts": len(placebo_sharpes),
        "placebo_mean": float(placebo_sharpes.mean()), "placebo_std": float(placebo_sharpes.std()),
        "real_percentile_vs_placebo": percentile,
    }


def main():
    print(f"Bonferroni threshold for {len(CANDIDATES)} pre-specified tests: {BONFERRONI_THRESHOLD:.5f}")
    print(f"Economic significance floor: Sharpe >= {SHARPE_ECONOMIC_FLOOR}\n")

    data_cache = {t: load_ticker_data(t) for t in TICKERS}
    all_results = []

    for ticker, regime in CANDIDATES:
        print(f"\n=== {ticker} / {regime} ===")
        data = data_cache[ticker]

        dev = evaluate_period(data, regime, DEV_START, DEV_END)
        print(f"  DEV (2013-2020):    n_obs={dev.get('n_obs')}  sharpe={dev.get('sharpe', float('nan')):.3f}" if not dev.get("inconclusive") else f"  DEV: inconclusive (n_obs={dev['n_obs']})")

        oos = evaluate_period(data, regime, OOS_START, OOS_END)
        if oos.get("inconclusive"):
            print(f"  OOS (2021-2024):    INCONCLUSIVE (n_obs={oos['n_obs']} < {MIN_OBS})")
            verdict = "INCONCLUSIVE"
        else:
            print(f"  OOS (2021-2024):    n_obs={oos['n_obs']} n_trades={oos['n_trades']} n_years={oos['n_years']}")
            print(f"  OOS sharpe={oos['sharpe']:.3f} CI=[{oos['bootstrap_lower']:.3f},{oos['bootstrap_upper']:.3f}] p={oos['permutation_p']:.5f}")
            print(f"  OOS cagr={oos['cagr']:.3%} max_dd={oos['max_drawdown']:.3%} profit_factor={oos['profit_factor']:.3f} win_rate={oos['win_rate']:.3%}")
            print(f"  max single quarter's share of total return: {oos['max_quarter_share_of_total']:.1%}")

            meets_stat = oos["bootstrap_excludes_zero"] and oos["sharpe"] > 0 and oos["permutation_p"] < BONFERRONI_THRESHOLD
            meets_economic = oos["sharpe"] >= SHARPE_ECONOMIC_FLOOR
            meets_concentration = oos["n_years"] > 1 and oos["max_quarter_share_of_total"] < 0.5
            verdict = "SUPPORTED" if (meets_stat and meets_economic and meets_concentration) else "NOT SUPPORTED"
            print(f"  -> statistical={meets_stat} economic={meets_economic} not-concentrated={meets_concentration} => {verdict}")

        costs = cost_sensitivity(data, regime, OOS_START, OOS_END) if not oos.get("inconclusive") else {}
        if costs:
            print(f"  Cost sensitivity (OOS): " + ", ".join(f"{k}={v['sharpe']:.3f}" for k, v in costs.items()))

        placebo = placebo_test(data, regime, OOS_START, OOS_END) if not oos.get("inconclusive") else {"skipped": True}
        if not placebo.get("skipped"):
            print(f"  Placebo: real_sharpe={placebo['real_sharpe']:.3f} vs {placebo['n_valid_shifts']} shifted-regime "
                  f"placebos (mean={placebo['placebo_mean']:.3f}, std={placebo['placebo_std']:.3f}) "
                  f"-> real beats {placebo['real_percentile_vs_placebo']:.1%} of placebos")

        all_results.append({"ticker": ticker, "regime": regime, "dev": dev, "oos": oos, "costs": costs, "placebo": placebo, "verdict": verdict})

    print("\n\n=== FINAL SUMMARY ===")
    supported = [r for r in all_results if r["verdict"] == "SUPPORTED"]
    not_supported = [r for r in all_results if r["verdict"] == "NOT SUPPORTED"]
    inconclusive = [r for r in all_results if r["verdict"] == "INCONCLUSIVE"]
    print(f"SUPPORTED: {[(r['ticker'], r['regime']) for r in supported]}")
    print(f"NOT SUPPORTED: {[(r['ticker'], r['regime']) for r in not_supported]}")
    print(f"INCONCLUSIVE: {[(r['ticker'], r['regime']) for r in inconclusive]}")

    if len(supported) == len(CANDIDATES):
        overall = "SUPPORTED"
    elif len(supported) == 0:
        overall = "NOT SUPPORTED" if not inconclusive else "INCONCLUSIVE"
    else:
        overall = "PARTIALLY SUPPORTED"
    print(f"\nOVERALL HYPOTHESIS VERDICT: {overall}")

    return all_results


if __name__ == "__main__":
    main()
