import pandas as pd

from .providers.base import DataProvider
from .validation.checks import ValidationReport, validate_or_raise


def load_ohlcv(
    provider: DataProvider,
    ticker: str,
    start: str,
    end: str,
    interval: str = "1d",
) -> tuple[pd.DataFrame, ValidationReport]:
    """Fetch OHLCV through `provider` and validate it before returning.

    Raises DataIntegrityError if the data fails a hard check (Module 1:
    "reject datasets with obvious integrity problems" rather than silently
    proceeding). Returns the data alongside its validation report so warnings
    (soft issues) are visible to the caller even on success.
    """
    df = provider.get_ohlcv(ticker, start, end, interval=interval)
    report = validate_or_raise(df, ticker=ticker)
    return df, report
