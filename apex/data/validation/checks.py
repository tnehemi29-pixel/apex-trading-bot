from dataclasses import dataclass, field

import numpy as np
import pandas as pd

REQUIRED_COLUMNS = ["open", "high", "low", "close", "volume"]


class DataIntegrityError(ValueError):
    """Raised when a dataset fails a hard integrity check and must be rejected."""


@dataclass
class ValidationReport:
    ticker: str
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.errors


def validate_ohlcv(df: pd.DataFrame, ticker: str = "") -> ValidationReport:
    """Check an OHLCV frame for integrity problems.

    Hard failures (go in `errors`, caller should reject the dataset):
      - missing required columns
      - duplicate timestamps
      - non-chronological index
      - missing values in any OHLCV column
      - impossible OHLC relationships (high < low, high < open/close, low > open/close)
      - non-positive prices or negative volume

    Soft issues (go in `warnings`, dataset is still usable):
      - large single-day gaps (possible corporate action / holiday artifact)
      - extreme single-day volatility (>25% absolute return)
    """
    report = ValidationReport(ticker=ticker)

    missing_cols = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing_cols:
        report.errors.append(f"missing required columns: {missing_cols}")
        return report  # nothing else is checkable without the columns

    if df.empty:
        report.errors.append("dataset is empty")
        return report

    if df.index.duplicated().any():
        n = int(df.index.duplicated().sum())
        report.errors.append(f"{n} duplicate timestamp(s) found")

    if not df.index.is_monotonic_increasing:
        report.errors.append("index is not in chronological order")

    if df[REQUIRED_COLUMNS].isna().any().any():
        na_counts = df[REQUIRED_COLUMNS].isna().sum()
        bad = {k: int(v) for k, v in na_counts.items() if v > 0}
        report.errors.append(f"missing values found: {bad}")

    price_cols = ["open", "high", "low", "close"]
    if (df[price_cols] <= 0).any().any():
        report.errors.append("non-positive price found in one or more OHLC columns")

    if (df["volume"] < 0).any():
        report.errors.append("negative volume found")

    # relative tolerance: split/dividend adjustment arithmetic (e.g. yfinance's
    # auto_adjust) can introduce sub-cent floating-point jitter on bars where a
    # value is mathematically supposed to equal another (e.g. high == close on
    # a day that closed at its high) — without this, a bar gets rejected as
    # "impossible" for being off by ~1e-10, which is a validator bug, not bad data.
    tol = 1e-6
    bad_hl = df["high"] < df["low"] * (1 - tol)
    oc_max = df[["open", "close"]].max(axis=1)
    oc_min = df[["open", "close"]].min(axis=1)
    bad_ho = df["high"] < oc_max * (1 - tol)
    bad_lo = df["low"] > oc_min * (1 + tol)
    impossible = bad_hl | bad_ho | bad_lo
    if impossible.any():
        report.errors.append(f"{int(impossible.sum())} row(s) with impossible OHLC relationships")

    if not report.errors:
        daily_return = df["close"].pct_change()
        extreme = daily_return.abs() > 0.25
        if extreme.any():
            report.warnings.append(f"{int(extreme.sum())} day(s) with >25% single-day move")

        gap_days = df.index.to_series().diff().dt.days
        large_gaps = gap_days[gap_days > 7]
        if not large_gaps.empty:
            report.warnings.append(f"{len(large_gaps)} gap(s) of more than 7 calendar days between rows")

    return report


def validate_or_raise(df: pd.DataFrame, ticker: str = "") -> ValidationReport:
    report = validate_ohlcv(df, ticker=ticker)
    if not report.ok:
        raise DataIntegrityError(f"{ticker}: {'; '.join(report.errors)}")
    return report
