"""TLT structural break analysis. Methodology frozen in
research/tlt_structural_break_spec.md, committed before this script examined
any TLT performance-by-era number.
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
from apex.research.metrics import sharpe_ratio, summarize

REGIME = "Bull / Low Vol"
MIN_TRAIN_PERIODS = 756
RETRAIN_EVERY = 21
PRIMARY_COST_BPS = 5.0
SIZING_FN = partial(volatility_target_sizing, target_annual_vol=0.10, max_leverage=1.0, min_confidence=0.05)
N_PERMUTATIONS = 5000

ERAS = {
    "Pre-hike (2013-2021)": ("2013-01-01", "2021-12-31"),
    "Hiking (2022-2023)": ("2022-01-01", "2023-12-31"),
    "Post-hike (2024+)": ("2024-01-01", "2026-12-31"),
}
PLACEBO_SPLITS = ["2016-01-01", "2018-01-01", "2020-01-01"]
COMPARATIVE_ASSETS = ["IEF", "SHY", "AGG"]


def model_factory():
    return EnsembleModel([MomentumModel(lookback=20, horizon=5), MeanReversionModel(window=20, horizon=5)])


def get_regime_returns(ticker: str):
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
    regime_mask = regimes == REGIME
    regime_dates = idx[regime_mask]
    regime_pos = result.positions.loc[regime_dates]
    regime_asset_ret = asset_return_full.loc[regime_dates]
    regime_neutral = demean_positions_causal(regime_pos, min_periods=60)
    regime_returns = net_strategy_returns(regime_neutral, regime_asset_ret, PRIMARY_COST_BPS).fillna(0)
    return regime_returns, regime_neutral, asset_return_full, close


def era_stats(returns: pd.Series, start: str, end: str) -> dict:
    sub = returns[(returns.index >= start) & (returns.index <= end)]
    if len(sub) == 0:
        return {"n": 0}
    s = summarize(sub)
    return {
        "n": len(sub), "sharpe": s["sharpe"], "mean_return": float(sub.mean()), "total_return": float(sub.sum()),
        "vol": s["annualized_volatility"], "max_dd": s["max_drawdown"], "profit_factor": s["profit_factor"],
        "win_rate": s["win_rate"],
    }


def permutation_mean_diff(values: np.ndarray, group_a_mask: np.ndarray, n_permutations: int, seed: int = 0):
    rng = np.random.default_rng(seed)
    n_a = int(group_a_mask.sum())
    if n_a == 0 or (len(values) - n_a) == 0:
        return float("nan"), float("nan")
    observed = values[group_a_mask].mean() - values[~group_a_mask].mean()
    null_diffs = np.empty(n_permutations)
    for i in range(n_permutations):
        shuffled = rng.permutation(len(values))
        a = values[shuffled[:n_a]]
        b = values[shuffled[n_a:]]
        null_diffs[i] = a.mean() - b.mean()
    p = float((np.abs(null_diffs) >= abs(observed)).mean())
    return observed, p


def main():
    print("=== TLT: full history regime-return series ===")
    tlt_returns, tlt_neutral_pos, tlt_asset_ret, tlt_close = get_regime_returns("TLT")
    print(f"Total Bull/Low-Vol regime-days (full history): {len(tlt_returns)}")

    print("\n=== ERA COMPARISON (primary method) ===")
    era_results = {}
    for era_name, (start, end) in ERAS.items():
        stats = era_stats(tlt_returns, start, end)
        era_results[era_name] = stats
        print(f"  {era_name}: {stats}")

    pre_idx = (tlt_returns.index >= "2013-01-01") & (tlt_returns.index <= "2021-12-31")
    post_idx = (tlt_returns.index >= "2024-01-01") & (tlt_returns.index <= "2026-12-31")
    combined_mask_pre_post = pre_idx | post_idx
    values = tlt_returns[combined_mask_pre_post].to_numpy()
    group_a = pre_idx[combined_mask_pre_post]
    observed_diff, p_value = permutation_mean_diff(values, group_a, N_PERMUTATIONS)
    print(f"\nPre-hike vs Post-hike mean-return difference: {observed_diff:.5%}  permutation p={p_value:.5f}")

    print("\n=== ROLLING SHARPE (252-day window, sampled quarterly) ===")
    rolling_sharpe = tlt_returns.rolling(252, min_periods=120).apply(lambda x: sharpe_ratio(pd.Series(x)), raw=False)
    quarterly_samples = rolling_sharpe.resample("QE").last().dropna()
    for date, val in quarterly_samples.items():
        print(f"  {date.date()}: rolling 252d Sharpe = {val:.3f}")

    print("\n=== SIGNAL-OUTCOME RELATIONSHIP (position magnitude vs 5-day forward return, proxy for signal strength) ===")
    forward_return = tlt_asset_ret.shift(-5).rolling(5).sum().shift(4)  # approx 5-day forward return aligned to position date
    forward_on_regime = forward_return.reindex(tlt_neutral_pos.index)
    for era_name, (start, end) in [("Pre-2022", ("2013-01-01", "2021-12-31")), ("2023-onward", ("2023-01-01", "2026-12-31"))]:
        mask = (tlt_neutral_pos.index >= start) & (tlt_neutral_pos.index <= end)
        pos_sub = tlt_neutral_pos[mask]
        fwd_sub = forward_on_regime[mask]
        valid = pos_sub.notna() & fwd_sub.notna()
        if valid.sum() > 5:
            corr = float(np.corrcoef(pos_sub[valid], fwd_sub[valid])[0, 1])
        else:
            corr = float("nan")
        print(f"  {era_name}: n={int(valid.sum())}  corr(position, 5d-forward-return) = {corr:.4f}")

    print("\n=== RATE ENVIRONMENT ===")
    tnx_df, _ = load_ohlcv(YFinanceProvider(), "^TNX", "2010-01-01", "2026-08-10")
    tnx = tnx_df["close"]
    tnx_change_60d = tnx.diff(60)
    rate_env = pd.Series("Stable", index=tnx.index)
    rate_env[tnx_change_60d > 0.25] = "Rising"
    rate_env[tnx_change_60d < -0.25] = "Falling"
    rate_env_on_regime = rate_env.reindex(tlt_returns.index, method="ffill")
    for env in ["Rising", "Falling", "Stable"]:
        sub = tlt_returns[rate_env_on_regime == env]
        if len(sub) > 0:
            print(f"  {env}: n={len(sub)}  mean_return={sub.mean():.4%}  sharpe={sharpe_ratio(sub):.3f}")
        else:
            print(f"  {env}: n=0")

    print("\n=== PLACEBO / NULL CALIBRATION (arbitrary split points) ===")
    for split in PLACEBO_SPLITS:
        before = tlt_returns[tlt_returns.index < split].to_numpy()
        after = tlt_returns[tlt_returns.index >= split].to_numpy()
        if len(before) > 5 and len(after) > 5:
            diff = before.mean() - after.mean()
            print(f"  Split at {split}: before_mean={before.mean():.5%}  after_mean={after.mean():.5%}  diff={diff:.5%}  (n_before={len(before)}, n_after={len(after)})")

    print("\n=== COMPARATIVE ASSETS (duration-effect check) ===")
    for ticker in COMPARATIVE_ASSETS:
        print(f"\n  --- {ticker} ---")
        try:
            comp_returns, _, _, _ = get_regime_returns(ticker)
            for era_name, (start, end) in ERAS.items():
                stats = era_stats(comp_returns, start, end)
                print(f"    {era_name}: n={stats.get('n')}  sharpe={stats.get('sharpe', float('nan'))}")
        except Exception as exc:
            print(f"    FAILED: {type(exc).__name__}: {exc}")


if __name__ == "__main__":
    main()
