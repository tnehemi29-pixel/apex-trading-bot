"""Individual technical indicator functions.

Every function is a pure transform of one or more OHLCV columns to a new
Series, using only trailing data (no look-ahead) — each is safe to compute
once on the full history and slice, since rolling/ewm windows only ever look
backward from each row.
"""

import numpy as np
import pandas as pd

TRADING_DAYS_PER_YEAR = 252


# ---------------------------------------------------------------- trend ----

def sma(close: pd.Series, window: int) -> pd.Series:
    return close.rolling(window).mean()


def ema(close: pd.Series, span: int) -> pd.Series:
    return close.ewm(span=span, adjust=False).mean()


def ema_slope(close: pd.Series, span: int, lookback: int = 5) -> pd.Series:
    e = ema(close, span)
    return e.pct_change(lookback)


def macd(close: pd.Series, fast: int = 12, slow: int = 26, signal: int = 9) -> pd.DataFrame:
    macd_line = ema(close, fast) - ema(close, slow)
    signal_line = macd_line.ewm(span=signal, adjust=False).mean()
    hist = macd_line - signal_line
    return pd.DataFrame({"macd": macd_line, "macd_signal": signal_line, "macd_hist": hist})


def _true_range(high: pd.Series, low: pd.Series, close: pd.Series) -> pd.Series:
    prev_close = close.shift(1)
    ranges = pd.concat(
        [high - low, (high - prev_close).abs(), (low - prev_close).abs()], axis=1
    )
    return ranges.max(axis=1)


def adx(high: pd.Series, low: pd.Series, close: pd.Series, window: int = 14) -> pd.Series:
    """Average Directional Index using an EWMA approximation of Wilder smoothing."""
    up_move = high.diff()
    down_move = -low.diff()

    plus_dm = pd.Series(np.where((up_move > down_move) & (up_move > 0), up_move, 0.0), index=high.index)
    minus_dm = pd.Series(np.where((down_move > up_move) & (down_move > 0), down_move, 0.0), index=high.index)

    tr = _true_range(high, low, close)
    alpha = 1 / window

    smoothed_tr = tr.ewm(alpha=alpha, adjust=False).mean()
    smoothed_plus_dm = plus_dm.ewm(alpha=alpha, adjust=False).mean()
    smoothed_minus_dm = minus_dm.ewm(alpha=alpha, adjust=False).mean()

    plus_di = 100 * smoothed_plus_dm / smoothed_tr.replace(0, np.nan)
    minus_di = 100 * smoothed_minus_dm / smoothed_tr.replace(0, np.nan)

    dx = 100 * (plus_di - minus_di).abs() / (plus_di + minus_di).replace(0, np.nan)
    return dx.ewm(alpha=alpha, adjust=False).mean()


# ------------------------------------------------------------- momentum ----

def rsi(close: pd.Series, window: int = 14) -> pd.Series:
    delta = close.diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    alpha = 1 / window
    avg_gain = gain.ewm(alpha=alpha, adjust=False).mean()
    avg_loss = loss.ewm(alpha=alpha, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0, np.nan)
    return 100 - (100 / (1 + rs))


def roc(close: pd.Series, window: int = 10) -> pd.Series:
    return close.pct_change(window) * 100


def stochastic(high: pd.Series, low: pd.Series, close: pd.Series, k_window: int = 14, d_window: int = 3) -> pd.DataFrame:
    lowest_low = low.rolling(k_window).min()
    highest_high = high.rolling(k_window).max()
    denom = (highest_high - lowest_low).replace(0, np.nan)
    percent_k = 100 * (close - lowest_low) / denom
    percent_d = percent_k.rolling(d_window).mean()
    return pd.DataFrame({"stoch_k": percent_k, "stoch_d": percent_d})


# ------------------------------------------------------------ volatility ----

def atr(high: pd.Series, low: pd.Series, close: pd.Series, window: int = 14) -> pd.Series:
    tr = _true_range(high, low, close)
    return tr.ewm(alpha=1 / window, adjust=False).mean()


def historical_volatility(close: pd.Series, window: int = 20) -> pd.Series:
    log_returns = np.log(close / close.shift(1))
    return log_returns.rolling(window).std() * np.sqrt(TRADING_DAYS_PER_YEAR)


def parkinson_volatility(high: pd.Series, low: pd.Series, window: int = 20) -> pd.Series:
    log_hl = np.log(high / low)
    factor = 1 / (4 * np.log(2))
    variance = (log_hl ** 2).rolling(window).mean() * factor
    return np.sqrt(variance) * np.sqrt(TRADING_DAYS_PER_YEAR)


def garman_klass_volatility(open_: pd.Series, high: pd.Series, low: pd.Series, close: pd.Series, window: int = 20) -> pd.Series:
    log_hl = np.log(high / low)
    log_co = np.log(close / open_)
    term = 0.5 * log_hl ** 2 - (2 * np.log(2) - 1) * log_co ** 2
    variance = term.rolling(window).mean()
    return np.sqrt(variance.clip(lower=0)) * np.sqrt(TRADING_DAYS_PER_YEAR)


# ----------------------------------------------------------------volume ----

def obv(close: pd.Series, volume: pd.Series) -> pd.Series:
    direction = np.sign(close.diff()).fillna(0)
    return (direction * volume).cumsum()


def relative_volume(volume: pd.Series, window: int = 20) -> pd.Series:
    return volume / volume.rolling(window).mean()


def vwap_distance(high: pd.Series, low: pd.Series, close: pd.Series, volume: pd.Series, window: int = 20) -> pd.Series:
    typical_price = (high + low + close) / 3
    pv = typical_price * volume
    rolling_vwap = pv.rolling(window).sum() / volume.rolling(window).sum()
    return close / rolling_vwap - 1


def money_flow_index(high: pd.Series, low: pd.Series, close: pd.Series, volume: pd.Series, window: int = 14) -> pd.Series:
    typical_price = (high + low + close) / 3
    raw_money_flow = typical_price * volume
    direction = np.sign(typical_price.diff()).fillna(0)

    positive_flow = raw_money_flow.where(direction > 0, 0.0).rolling(window).sum()
    negative_flow = raw_money_flow.where(direction < 0, 0.0).rolling(window).sum()

    money_ratio = positive_flow / negative_flow.replace(0, np.nan)
    return 100 - (100 / (1 + money_ratio))


# ---------------------------------------------------------------- returns ----

def returns_over(close: pd.Series, periods: int) -> pd.Series:
    return close.pct_change(periods)


def rolling_skew(close: pd.Series, window: int = 20) -> pd.Series:
    log_returns = np.log(close / close.shift(1))
    return log_returns.rolling(window).skew()


def rolling_kurtosis(close: pd.Series, window: int = 20) -> pd.Series:
    log_returns = np.log(close / close.shift(1))
    return log_returns.rolling(window).kurt()
