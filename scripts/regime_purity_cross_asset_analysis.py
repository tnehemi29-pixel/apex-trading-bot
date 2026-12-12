"""Regime purity cross-asset replication test (SPY, IWM). Methodology entirely
defined by research/regime_purity_cross_asset_spec.md, committed BEFORE this
script examined any SPY/IWM number.
"""

from functools import partial

import numpy as np
import pandas as pd

from apex.data.loader import load_ohlcv
from apex.data.providers.yfinance_provider import YFinanceProvider
from apex.ensemble.aggregation import EnsembleModel
from apex.models.mean_reversion import MeanReversionModel
from apex.models.momentum import MomentumModel
from apex.portfolio.sizing import demean_positions_causal, volatility_target_sizing
from apex.regime.labeling import threshold_regime
from apex.research.backtest import net_strategy_returns, walk_forward_backtest
from apex.research.metrics import max_drawdown as compute_max_drawdown

ASSETS = ["SPY", "IWM"]
REGIME = "Bull / Low Vol"
PURITY_THRESHOLD = 0.90
MIN_TOTAL_DAYS = 55
MIN_QUALIFYING_QUARTERS = 5
BONFERRONI_ALPHA = 0.05 / 2

MIN_TRAIN_PERIODS = 756
RETRAIN_EVERY = 21
PRIMARY_COST_BPS = 5.0
SIZING_FN = partial(volatility_target_sizing, target_annual_vol=0.10, max_leverage=1.0, min_confidence=0.05)

N_PERMUTATIONS = 10_000
N_BOOTSTRAP = 5_000

ERAS = {"Early (2010-2015)": ("2010-01-01", "2015-12-31"),
        "Middle (2016-2020)": ("2016-01-01", "2020-12-31"),
        "Recent (2021-2026)": ("2021-01-01", "2026-12-31")}

LAST_COMPLETE_QUARTER_END = "2026-06-30"  # excludes in-progress 2026 Q3


def model_factory():
    return EnsembleModel([MomentumModel(lookback=20, horizon=5), MeanReversionModel(window=20, horizon=5)])


def build_quarterly_table(ticker: str) -> pd.DataFrame:
    df, _ = load_ohlcv(YFinanceProvider(), ticker, "2010-01-01", "2026-08-10")
    close = df["close"]
    features = df[[]]
    result = walk_forward_backtest(
        close, features, model_factory,
        min_train_periods=MIN_TRAIN_PERIODS, retrain_every=RETRAIN_EVERY, cost_bps=PRIMARY_COST_BPS,
        position_sizing_fn=SIZING_FN,
    )
    asset_return_full = close.pct_change().loc[result.positions.index]
    regimes = threshold_regime(close).reindex(result.positions.index)
    idx = result.positions.index
    idx = idx[idx <= LAST_COMPLETE_QUARTER_END]

    regime_mask = regimes.loc[idx] == REGIME
    regime_dates = idx[regime_mask]
    regime_pos = result.positions.loc[regime_dates]
    regime_asset_ret = asset_return_full.loc[regime_dates]
    regime_neutral = demean_positions_causal(regime_pos, min_periods=60)
    regime_returns = net_strategy_returns(regime_neutral, regime_asset_ret, PRIMARY_COST_BPS).fillna(0)

    quarter_labels_all = pd.PeriodIndex(idx, freq="Q")
    quarter_labels_regime = pd.PeriodIndex(regime_dates, freq="Q")
    all_days_per_quarter = pd.Series(1, index=idx).groupby(quarter_labels_all).sum()
    regime_days_per_quarter = pd.Series(1, index=regime_dates).groupby(quarter_labels_regime).sum()
    purity = (regime_days_per_quarter / all_days_per_quarter).reindex(all_days_per_quarter.index).fillna(0.0)

    records = []
    for q in all_days_per_quarter.index:
        total_days = int(all_days_per_quarter[q])
        if total_days < MIN_TOTAL_DAYS:
            continue
        q_returns = regime_returns[pd.PeriodIndex(regime_returns.index, freq="Q") == q]
        q_return = float(q_returns.sum())
        q_vol = float(q_returns.std() * np.sqrt(252)) if len(q_returns) > 1 else float("nan")
        q_dd = float(compute_max_drawdown(q_returns)) if len(q_returns) > 1 else 0.0
        records.append({
            "ticker": ticker, "quarter": str(q), "quarter_start": q.start_time,
            "purity": float(purity.get(q, 0.0)), "regime_days": int(regime_days_per_quarter.get(q, 0)),
            "total_days": total_days, "quarter_return": q_return, "quarter_vol": q_vol,
            "quarter_max_dd": q_dd, "win": q_return > 0,
        })
    table = pd.DataFrame(records).sort_values("quarter_start").reset_index(drop=True)
    table["is_high_purity"] = table["purity"] >= PURITY_THRESHOLD
    table["prior_purity"] = table["purity"].shift(1)
    table["prior_is_high_purity"] = table["prior_purity"] >= PURITY_THRESHOLD
    return table


def permutation_test_on_labels(values: np.ndarray, is_match: np.ndarray, n_permutations: int, seed: int = 0):
    rng = np.random.default_rng(seed)
    n_match = int(is_match.sum())
    observed = values[is_match].mean() - values[~is_match].mean() if n_match and (len(values) - n_match) else float("nan")
    null_diffs = np.empty(n_permutations)
    for i in range(n_permutations):
        shuffled = rng.permutation(len(values))
        m = values[shuffled[:n_match]]
        nm = values[shuffled[n_match:]]
        null_diffs[i] = m.mean() - nm.mean()
    p_value = float((np.abs(null_diffs) >= abs(observed)).mean())
    return observed, p_value, null_diffs


def bootstrap_ci_on_diff(high: np.ndarray, other: np.ndarray, n_bootstrap: int, seed: int = 0):
    rng = np.random.default_rng(seed)
    diffs = np.empty(n_bootstrap)
    for i in range(n_bootstrap):
        h = rng.choice(high, size=len(high), replace=True) if len(high) else np.array([np.nan])
        o = rng.choice(other, size=len(other), replace=True) if len(other) else np.array([np.nan])
        diffs[i] = h.mean() - o.mean()
    lower, upper = np.nanpercentile(diffs, [2.5, 97.5])
    return float(lower), float(upper)


def describe_group(returns: np.ndarray) -> dict:
    if len(returns) == 0:
        return {"n": 0}
    return {
        "n": len(returns), "mean": float(returns.mean()), "median": float(np.median(returns)),
        "std": float(returns.std()), "win_rate": float((returns > 0).mean()),
    }


def analyze_descriptive(table: pd.DataFrame, ticker: str) -> dict:
    high = table[table["is_high_purity"]]["quarter_return"].to_numpy()
    other = table[~table["is_high_purity"]]["quarter_return"].to_numpy()
    values = table["quarter_return"].to_numpy()
    is_match = table["is_high_purity"].to_numpy()

    observed_diff, p_value, _ = permutation_test_on_labels(values, is_match, N_PERMUTATIONS)
    ci_lower, ci_upper = bootstrap_ci_on_diff(high, other, N_BOOTSTRAP)
    adjusted_p = min(1.0, p_value * 2)  # Bonferroni for 2 primary assets

    n_qualifying = len(high)
    if n_qualifying < MIN_QUALIFYING_QUARTERS:
        verdict = "INCONCLUSIVE"
    elif ci_lower > 0 and p_value < BONFERRONI_ALPHA:
        verdict = "SUPPORTED"
    else:
        verdict = "NOT SUPPORTED"

    return {
        "ticker": ticker, "n_total_quarters": len(table), "n_high_purity": n_qualifying,
        "n_other": len(other), "high": describe_group(high), "other": describe_group(other),
        "observed_diff": observed_diff, "bootstrap_ci": (ci_lower, ci_upper),
        "permutation_p_unadjusted": p_value, "permutation_p_adjusted": adjusted_p,
        "verdict": verdict,
    }


def analyze_predictive(table: pd.DataFrame, ticker: str) -> dict:
    sub = table.dropna(subset=["prior_purity"])
    high = sub[sub["prior_is_high_purity"]]["quarter_return"].to_numpy()
    other = sub[~sub["prior_is_high_purity"]]["quarter_return"].to_numpy()
    values = sub["quarter_return"].to_numpy()
    is_match = sub["prior_is_high_purity"].to_numpy()

    if is_match.sum() == 0 or (~is_match).sum() == 0:
        return {"ticker": ticker, "n_high": int(is_match.sum()), "skipped": True}

    observed_diff, p_value, _ = permutation_test_on_labels(values, is_match, N_PERMUTATIONS)
    ci_lower, ci_upper = bootstrap_ci_on_diff(high, other, N_BOOTSTRAP)
    n_qualifying = len(high)
    verdict = "INCONCLUSIVE" if n_qualifying < MIN_QUALIFYING_QUARTERS else (
        "SUPPORTED (predictive)" if ci_lower > 0 and p_value < BONFERRONI_ALPHA else "NOT SUPPORTED (predictive)"
    )
    return {
        "ticker": ticker, "skipped": False, "n_high": n_qualifying, "n_other": len(other),
        "high": describe_group(high), "other": describe_group(other),
        "observed_diff": observed_diff, "bootstrap_ci": (ci_lower, ci_upper),
        "permutation_p": p_value, "verdict": verdict,
    }


def analyze_time_stability(table: pd.DataFrame, ticker: str) -> dict:
    out = {}
    for era_name, (start, end) in ERAS.items():
        era_table = table[(table["quarter_start"] >= start) & (table["quarter_start"] <= end)]
        high = era_table[era_table["is_high_purity"]]["quarter_return"].to_numpy()
        other = era_table[~era_table["is_high_purity"]]["quarter_return"].to_numpy()
        out[era_name] = {
            "n_quarters": len(era_table), "n_high_purity": len(high),
            "high_mean": float(high.mean()) if len(high) else float("nan"),
            "other_mean": float(other.mean()) if len(other) else float("nan"),
        }
    return out


def main():
    all_tables = {}
    all_descriptive = {}
    all_predictive = {}
    all_stability = {}

    for ticker in ASSETS:
        print(f"\n{'='*20} {ticker} {'='*20}")
        table = build_quarterly_table(ticker)
        all_tables[ticker] = table
        print(f"Total qualifying quarters (>= {MIN_TOTAL_DAYS} trading days): {len(table)}")

        desc = analyze_descriptive(table, ticker)
        all_descriptive[ticker] = desc
        print(f"\n--- DESCRIPTIVE (same-quarter purity vs same-quarter return) ---")
        print(f"High-purity quarters (n={desc['n_high_purity']}): {desc['high']}")
        print(f"Other quarters (n={desc['n_other']}): {desc['other']}")
        print(f"Observed mean difference: {desc['observed_diff']:.4%}")
        print(f"Bootstrap 95% CI on difference: [{desc['bootstrap_ci'][0]:.4%}, {desc['bootstrap_ci'][1]:.4%}]")
        print(f"Permutation p (unadjusted): {desc['permutation_p_unadjusted']:.5f}  |  Bonferroni-adjusted: {desc['permutation_p_adjusted']:.5f}")
        print(f"VERDICT (descriptive): {desc['verdict']}")

        pred = analyze_predictive(table, ticker)
        all_predictive[ticker] = pred
        print(f"\n--- PREDICTIVE, LEAKAGE-FREE (prior-quarter purity -> this quarter's return) ---")
        if pred.get("skipped"):
            print(f"Skipped: insufficient prior-high-purity quarters (n_high={pred['n_high']})")
        else:
            print(f"Prior-high-purity quarters (n={pred['n_high']}): {pred['high']}")
            print(f"Prior-other quarters (n={pred['n_other']}): {pred['other']}")
            print(f"Observed mean difference: {pred['observed_diff']:.4%}")
            print(f"Bootstrap 95% CI: [{pred['bootstrap_ci'][0]:.4%}, {pred['bootstrap_ci'][1]:.4%}]")
            print(f"Permutation p: {pred['permutation_p']:.5f}")
            print(f"VERDICT (predictive): {pred['verdict']}")

        stability = analyze_time_stability(table, ticker)
        all_stability[ticker] = stability
        print(f"\n--- TIME STABILITY ---")
        for era, stats in stability.items():
            print(f"  {era}: n_quarters={stats['n_quarters']}  n_high_purity={stats['n_high_purity']}  "
                  f"high_mean={stats['high_mean']:.4%}  other_mean={stats['other_mean']:.4%}")

    print(f"\n\n{'='*20} OVERALL {'='*20}")
    for ticker in ASSETS:
        print(f"{ticker}: descriptive={all_descriptive[ticker]['verdict']}  "
              f"predictive={all_predictive[ticker].get('verdict', 'skipped')}")

    supported = [t for t in ASSETS if all_descriptive[t]["verdict"] == "SUPPORTED"]
    inconclusive = [t for t in ASSETS if all_descriptive[t]["verdict"] == "INCONCLUSIVE"]
    if len(supported) == 2:
        overall = "REPLICATED"
    elif len(supported) == 1:
        overall = "PARTIALLY REPLICATED"
    elif len(inconclusive) > 0 and len(supported) == 0:
        overall = "INCONCLUSIVE"
    else:
        overall = "NOT REPLICATED"
    print(f"\nOVERALL CROSS-ASSET VERDICT (descriptive basis): {overall}")


if __name__ == "__main__":
    main()
