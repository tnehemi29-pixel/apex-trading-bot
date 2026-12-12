import pandas as pd

from . import indicators as ind

#: features are z-scored on a trailing window so normalization at row t only
#: ever uses data up to and including t (no look-ahead).
NORMALIZATION_WINDOW = 252


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """Compute the Module 2 feature set from an OHLCV DataFrame.

    Not included in this Phase 1 slice: market-context features (SPY trend,
    sector ETF trend, VIX, breadth) — those need a multi-asset data join that
    isn't wired up yet. Everything below is single-asset and fully computed,
    not stubbed.
    """
    o, h, l, c, v = df["open"], df["high"], df["low"], df["close"], df["volume"]
    out = pd.DataFrame(index=df.index)

    # trend
    for window in (20, 50, 100, 200):
        out[f"sma_{window}"] = ind.sma(c, window) / c - 1  # distance from price, not raw level
    for span in (10, 20, 50):
        out[f"ema_{span}_dist"] = ind.ema(c, span) / c - 1
    out["ema_slope_20"] = ind.ema_slope(c, 20)
    macd_df = ind.macd(c)
    out["macd_hist"] = macd_df["macd_hist"]
    out["adx_14"] = ind.adx(h, l, c, 14)

    # momentum
    out["rsi_14"] = ind.rsi(c, 14)
    out["roc_10"] = ind.roc(c, 10)
    stoch_df = ind.stochastic(h, l, c)
    out["stoch_k"] = stoch_df["stoch_k"]
    out["stoch_d"] = stoch_df["stoch_d"]

    # volatility
    out["atr_14"] = ind.atr(h, l, c, 14) / c  # normalized by price
    out["hist_vol_20"] = ind.historical_volatility(c, 20)
    out["parkinson_vol_20"] = ind.parkinson_volatility(h, l, 20)
    out["garman_klass_vol_20"] = ind.garman_klass_volatility(o, h, l, c, 20)

    # volume
    out["obv"] = ind.obv(c, v)
    out["relative_volume_20"] = ind.relative_volume(v, 20)
    out["vwap_distance_20"] = ind.vwap_distance(h, l, c, v, 20)
    out["mfi_14"] = ind.money_flow_index(h, l, c, v, 14)

    # returns
    for period in (5, 10, 20, 60):
        out[f"return_{period}d"] = ind.returns_over(c, period)
    out["rolling_skew_20"] = ind.rolling_skew(c, 20)
    out["rolling_kurtosis_20"] = ind.rolling_kurtosis(c, 20)

    return out


def normalize(features: pd.DataFrame, window: int = NORMALIZATION_WINDOW, min_periods: int = 60) -> pd.DataFrame:
    """Causal rolling z-score: each row is normalized using only the trailing
    `window` rows up to and including itself, so nothing leaks from the future.
    OBV is skipped (unbounded cumulative series — z-scoring its *level* is not
    meaningful; its trend is already captured indirectly via relative volume
    and price-based features).
    """
    normed = features.copy()
    for col in normed.columns:
        if col == "obv":
            normed[col] = normed[col].diff()  # convert level to a stationary change
        rolling_mean = normed[col].rolling(window, min_periods=min_periods).mean()
        rolling_std = normed[col].rolling(window, min_periods=min_periods).std()
        normed[col] = (normed[col] - rolling_mean) / rolling_std.replace(0, pd.NA)
    return normed


def build_normalized_features(df: pd.DataFrame) -> pd.DataFrame:
    return normalize(build_features(df))
