"""CSV-backed persistent storage for validated intraday data (Phase 2,
spec section 14). Follows this codebase's existing convention of a plain,
append-only CSV ledger (apex.execution.prospective_ledger) rather than
introducing a new database dependency for this phase.

Deduplicates on write (by ticker/interval/market_timestamp for bars, by
option_symbol/market_timestamp for option quotes) so re-fetching an
overlapping range on the next poll cycle never creates duplicate rows --
required for restart recovery (spec section 15), which re-requests
everything since the last stored timestamp rather than tracking exactly
what was already seen.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from apex.intraday.bar import Bar, BarInterval
from apex.intraday.options import OptionQuote

BAR_COLUMNS = [
    "ticker", "interval", "market_timestamp", "received_timestamp",
    "open", "high", "low", "close", "volume", "vwap", "bid", "ask",
]
BAR_KEY_COLUMNS = ["ticker", "interval", "market_timestamp"]

OPTION_COLUMNS = [
    "underlying", "option_symbol", "call_put", "strike", "expiration",
    "market_timestamp", "received_timestamp", "bid", "ask", "last", "mid",
    "volume", "open_interest", "implied_volatility", "delta", "gamma", "theta", "vega",
]
OPTION_KEY_COLUMNS = ["option_symbol", "market_timestamp"]


def _bar_to_row(bar: Bar) -> dict:
    return {
        "ticker": bar.ticker, "interval": bar.interval.value,
        "market_timestamp": bar.market_timestamp.isoformat(), "received_timestamp": bar.received_timestamp.isoformat(),
        "open": bar.open, "high": bar.high, "low": bar.low, "close": bar.close,
        "volume": bar.volume, "vwap": bar.vwap, "bid": bar.bid, "ask": bar.ask,
    }


def _option_to_row(q: OptionQuote) -> dict:
    return {
        "underlying": q.underlying, "option_symbol": q.option_symbol, "call_put": q.call_put,
        "strike": q.strike, "expiration": q.expiration.isoformat(),
        "market_timestamp": q.market_timestamp.isoformat(), "received_timestamp": q.received_timestamp.isoformat(),
        "bid": q.bid, "ask": q.ask, "last": q.last, "mid": q.mid, "volume": q.volume,
        "open_interest": q.open_interest, "implied_volatility": q.implied_volatility,
        "delta": q.delta, "gamma": q.gamma, "theta": q.theta, "vega": q.vega,
    }


def provenance_columns(provenance: dict | None) -> dict:
    """Phase 9: session/version provenance recorded AT CREATION (never inferred later) as `prov_*` columns."""
    return {f"prov_{k}": v for k, v in (provenance or {}).items()}


def append_dedup(path: Path, rows: list[dict], key_columns: list[str]) -> int:
    """Appends `rows` to the CSV at `path`, skipping any row whose key
    already exists on disk. Returns the number of rows actually written.
    """
    if not rows:
        return 0
    new_df = pd.DataFrame(rows)
    file_exists = path.exists()
    if file_exists:
        existing = pd.read_csv(path)
        if not existing.empty:
            existing_keys = set(map(tuple, existing[key_columns].astype(str).values))
            is_dup = new_df[key_columns].astype(str).apply(tuple, axis=1).isin(existing_keys)
            new_df = new_df[~is_dup]
    if new_df.empty:
        return 0
    path.parent.mkdir(parents=True, exist_ok=True)
    if file_exists:
        header = list(existing.columns)
        added = [c for c in new_df.columns if c not in header]
        if added:
            # Schema evolution (Phase 7 added columns to several intraday tables): appending wider rows under an
            # older, narrower header would silently corrupt the CSV, so rewrite it with the union of columns
            # (existing rows get empty cells for the new columns -- never invented values).
            merged = pd.concat([existing, new_df], ignore_index=True)
            merged.to_csv(path, index=False)
            return len(new_df)
        new_df = new_df.reindex(columns=header)  # a narrower/reordered row set must still line up with the existing header
    new_df.to_csv(path, mode="a", header=not file_exists, index=False)
    return len(new_df)


def append_bars(path: Path, bars: list[Bar]) -> int:
    return append_dedup(path, [_bar_to_row(b) for b in bars], BAR_KEY_COLUMNS)


def load_bars(path: Path) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame(columns=BAR_COLUMNS)
    df = pd.read_csv(path, parse_dates=["market_timestamp", "received_timestamp"])
    return df.sort_values("market_timestamp").reset_index(drop=True)


def last_bar_timestamp(path: Path, ticker: str, interval: BarInterval) -> pd.Timestamp | None:
    df = load_bars(path)
    if df.empty:
        return None
    subset = df[(df["ticker"] == ticker) & (df["interval"] == interval.value)]
    if subset.empty:
        return None
    ts = subset["market_timestamp"].max()
    return pd.Timestamp(ts) if pd.notna(ts) else None


def append_option_quotes(path: Path, quotes: list[OptionQuote]) -> int:
    return append_dedup(path, [_option_to_row(q) for q in quotes], OPTION_KEY_COLUMNS)


def load_option_quotes(path: Path) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame(columns=OPTION_COLUMNS)
    return pd.read_csv(path, parse_dates=["expiration", "market_timestamp", "received_timestamp"])
