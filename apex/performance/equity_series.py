"""Canonical portfolio equity time series built from PERSISTED portfolio
snapshots (spec sections 3, 29) -- the portfolio ledger stays the single
source of truth; nothing here re-derives balances from trades.

Deterministic rules:
  * Timestamps are parsed to UTC. A timestamp with no UTC offset is NOT
    silently converted: it is assumed UTC *and* reported as an
    integrity issue (NAIVE_TIMESTAMP_ASSUMED_UTC). Unparseable ones are
    dropped and reported.
  * Duplicate (portfolio_id, timestamp) snapshots keep the LAST row in file
    order and are reported (DUPLICATE_SNAPSHOT).
  * A snapshot whose `market_timestamp` is later than its own `timestamp`
    contains information from the future relative to its as-of time
    (look-ahead) and is excluded and reported (LOOKAHEAD_MARKET_TIMESTAMP).
  * The daily series takes the LAST snapshot of each calendar day in the
    explicit market timezone (`market_tz`, default America/New_York); it is
    labeled by that local date. Day boundaries are therefore
    market-local, never UTC midnight.
  * Daily return = end-of-day equity / previous end-of-day equity - 1; the
    first day's base is the initial equity (before the first snapshot).
    Days with no snapshot are absent (no fabricated zero returns).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from apex.performance.common import IntegrityIssue, PerformanceConfig

_OFFSET_SUFFIX = r"(?:Z|[+-]\d{2}:?\d{2})$"


def parse_utc(values: pd.Series, column: str, issues: list[IntegrityIssue]) -> pd.Series:
    """Parses timestamps to tz-aware UTC without silent conversions. The
    result keeps the INPUT index (a frame filtered upstream has a non-default
    index; resetting it here would silently misalign the assignment)."""
    s = pd.Series(values)
    if pd.api.types.is_datetime64_any_dtype(s):
        if s.dt.tz is None:
            issues.append(IntegrityIssue("NAIVE_TIMESTAMP_ASSUMED_UTC", f"column {column!r} has tz-naive timestamps; assumed UTC", "WARNING"))
            return s.dt.tz_localize("UTC")
        return s.dt.tz_convert("UTC")
    as_str = s.astype("string")
    present = as_str.dropna()
    naive = present[~present.str.contains(_OFFSET_SUFFIX, regex=True)]
    if len(naive):
        issues.append(IntegrityIssue("NAIVE_TIMESTAMP_ASSUMED_UTC", f"column {column!r}: {len(naive)} tz-naive timestamp(s); assumed UTC", "WARNING"))
    parsed = pd.to_datetime(as_str, utc=True, errors="coerce", format="ISO8601")
    bad = int(parsed.isna().sum() - as_str.isna().sum())
    if bad:
        issues.append(IntegrityIssue("UNPARSEABLE_TIMESTAMP", f"column {column!r}: {bad} unparseable timestamp(s)", "ERROR"))
    return parsed


def local_date(ts: pd.Series, market_tz: str) -> pd.Series:
    """Market-local calendar date (naive, normalized) for tz-aware UTC timestamps."""
    return ts.dt.tz_convert(market_tz).dt.tz_localize(None).dt.normalize()


@dataclass
class EquitySeries:
    snapshots: pd.DataFrame  # one row per persisted snapshot, UTC `timestamp` column
    daily: pd.DataFrame  # index: market-local date; one row per day with >=1 snapshot
    initial_equity: float | None
    portfolio_id: str | None
    market_tz: str
    issues: list[IntegrityIssue] = field(default_factory=list)

    @property
    def daily_returns(self) -> pd.Series:
        return self.daily["daily_return"] if "daily_return" in self.daily else pd.Series(dtype=float)


_NUMERIC = [
    "cash", "reserved_cash", "available_cash", "gross_exposure", "net_exposure", "equity", "unrealized_pnl",
    "realized_pnl", "total_pnl", "daily_pnl", "peak_equity", "drawdown", "open_position_count", "long_exposure",
    "short_exposure", "options_exposure", "etf_exposure",
]
_REQUIRED = ["timestamp", "equity"]


def build_equity_series(
    portfolio_states: pd.DataFrame,
    config: PerformanceConfig,
    initial_equity: float | None = None,
    portfolio_id: str | None = None,
    as_of: pd.Timestamp | None = None,
) -> EquitySeries:
    issues: list[IntegrityIssue] = []
    tol = config.metrics.reconciliation_tolerance
    empty = EquitySeries(pd.DataFrame(), pd.DataFrame(), initial_equity, portfolio_id, config.market_tz, issues)
    if portfolio_states is None or len(portfolio_states) == 0:
        issues.append(IntegrityIssue("NO_PORTFOLIO_SNAPSHOTS", "no persisted portfolio snapshots", "WARNING"))
        return empty
    missing = [c for c in _REQUIRED if c not in portfolio_states.columns]
    if missing:
        issues.append(IntegrityIssue("MISSING_COLUMNS", f"portfolio snapshots lack required columns {missing}", "ERROR"))
        return empty

    df = portfolio_states.copy().reset_index(drop=True)
    if "portfolio_id" not in df.columns:
        df["portfolio_id"] = "UNKNOWN"
    df["timestamp"] = parse_utc(df["timestamp"], "timestamp", issues)
    if "market_timestamp" in df.columns:
        df["market_timestamp"] = parse_utc(df["market_timestamp"], "market_timestamp", issues)
    else:
        df["market_timestamp"] = pd.NaT
    for col in _NUMERIC:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
        else:
            df[col] = np.nan

    n_bad_ts = int(df["timestamp"].isna().sum())
    if n_bad_ts:
        df = df[df["timestamp"].notna()]
    n_bad_eq = int(df["equity"].isna().sum())
    if n_bad_eq:
        issues.append(IntegrityIssue("MISSING_EQUITY", f"{n_bad_eq} snapshot(s) with missing equity excluded", "ERROR"))
        df = df[df["equity"].notna()]

    ids = df["portfolio_id"].astype(str)
    if portfolio_id is None:
        counts = ids.value_counts()
        if len(counts) > 1:
            portfolio_id = str(sorted(counts.index, key=lambda k: (-counts[k], k))[0])
            issues.append(IntegrityIssue(
                "MULTIPLE_PORTFOLIOS", f"snapshots belong to {len(counts)} portfolios; using {portfolio_id!r} (most snapshots). Pass portfolio_id explicitly.", "ERROR",
            ))
        elif len(counts) == 1:
            portfolio_id = str(counts.index[0])
    df = df[ids == portfolio_id]

    if as_of is not None:
        df = df[df["timestamp"] <= as_of]

    dup = df.duplicated(subset=["portfolio_id", "timestamp"], keep="last")
    if dup.any():
        issues.append(IntegrityIssue("DUPLICATE_SNAPSHOT", f"{int(dup.sum())} duplicate (portfolio_id, timestamp) snapshot(s); last kept", "WARNING"))
        df = df[~dup]

    if not df["timestamp"].is_monotonic_increasing:
        issues.append(IntegrityIssue("SNAPSHOTS_OUT_OF_ORDER", "snapshots were not in timestamp order; sorted", "WARNING"))
    df = df.sort_values("timestamp", kind="stable").reset_index(drop=True)

    look = df["market_timestamp"].notna() & (df["market_timestamp"] > df["timestamp"])
    if look.any():
        issues.append(IntegrityIssue(
            "LOOKAHEAD_MARKET_TIMESTAMP", f"{int(look.sum())} snapshot(s) have market_timestamp after their own timestamp; excluded", "ERROR",
        ))
        df = df[~look].reset_index(drop=True)

    if df.empty:
        return EquitySeries(pd.DataFrame(), pd.DataFrame(), initial_equity, portfolio_id, config.market_tz, issues)

    # Initial equity: explicit, else derived from the ledger's own identity equity - total_pnl.
    implied = (df["equity"] - df["total_pnl"]).dropna()
    if initial_equity is None:
        if len(implied):
            initial_equity = float(implied.iloc[0])
        else:
            issues.append(IntegrityIssue("INITIAL_EQUITY_UNKNOWN", "no initial equity given and total_pnl unavailable to derive it", "ERROR"))
    if len(implied) and initial_equity is not None:
        bad = (implied - initial_equity).abs() > tol
        if bad.any():
            issues.append(IntegrityIssue(
                "EQUITY_IDENTITY_MISMATCH",
                f"{int(bad.sum())} snapshot(s) violate equity - total_pnl == initial_equity (max gap {float((implied - initial_equity).abs().max()):.2f})",
                "WARNING",
            ))

    df["market_date"] = local_date(df["timestamp"], config.market_tz)
    base = initial_equity if initial_equity else np.nan
    prev_close = df["market_date"].map(_previous_day_close(df, base))
    df["daily_pnl_since_prev_close"] = df["equity"] - prev_close
    df["daily_return"] = df["daily_pnl_since_prev_close"] / prev_close
    df["cumulative_return"] = df["equity"] / base - 1
    peak = np.maximum.accumulate(np.concatenate([[base], df["equity"].to_numpy()]))[1:] if initial_equity else np.maximum.accumulate(df["equity"].to_numpy())
    df["drawdown"] = df["equity"] / peak - 1

    last = df.groupby("market_date", sort=True).tail(1).set_index("market_date")
    daily = last[[
        "timestamp", "market_timestamp", "equity", "cash", "gross_exposure", "net_exposure", "realized_pnl", "unrealized_pnl",
        "total_pnl", "open_position_count", "etf_exposure", "options_exposure", "long_exposure", "short_exposure",
    ]].rename(columns={"timestamp": "last_timestamp", "market_timestamp": "last_market_timestamp"})
    daily["snapshot_count"] = df.groupby("market_date").size()
    prev = daily["equity"].shift(1)
    if initial_equity:
        prev.iloc[0] = initial_equity
    daily["daily_pnl"] = daily["equity"] - prev
    daily["daily_return"] = daily["daily_pnl"] / prev
    daily["cumulative_return"] = daily["equity"] / base - 1
    daily_peak = np.maximum.accumulate(np.concatenate([[base], daily["equity"].to_numpy()]))[1:] if initial_equity else np.maximum.accumulate(daily["equity"].to_numpy())
    daily["drawdown"] = daily["equity"] / daily_peak - 1
    daily.index.name = "date"

    out = df[[
        "timestamp", "market_timestamp", "equity", "cash", "gross_exposure", "net_exposure", "realized_pnl", "unrealized_pnl",
        "total_pnl", "open_position_count", "etf_exposure", "options_exposure", "long_exposure", "short_exposure",
        "market_date", "daily_pnl_since_prev_close", "daily_return", "cumulative_return", "drawdown",
    ]].rename(columns={"daily_pnl_since_prev_close": "daily_pnl"})
    return EquitySeries(out, daily, initial_equity, portfolio_id, config.market_tz, issues)


def _previous_day_close(df: pd.DataFrame, initial: float) -> dict:
    """Map: market_date -> previous day's last equity (initial equity for the first day)."""
    last = df.groupby("market_date", sort=True)["equity"].last()
    prev = last.shift(1)
    if len(prev):
        prev.iloc[0] = initial
    return prev.to_dict()
