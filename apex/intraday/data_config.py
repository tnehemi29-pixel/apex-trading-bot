"""Configuration for intraday data ingestion (Phase 2, see
research/intraday_v1_spec.md). Kept separate from apex.intraday.config
(Phase 1's scheduler config) since bar interval / provider / universe are a
distinct concern from evaluation cadence -- e.g. a 15-minute evaluation
cadence can still be built on top of 5-minute bars.
"""

from __future__ import annotations

from dataclasses import dataclass

from apex.intraday.bar import BarInterval
from apex.intraday.freshness import DEFAULT_STALE_MULTIPLIER

# Matches the frozen APEX-V1 universe (research/prospective_v1_spec.md).
# Duplicated here rather than imported from apex.execution.portfolio_export
# (which defines the same 8 tickers for an unrelated purpose -- asset-class
# labeling for the Base44 export) to keep the data layer independent of the
# execution layer.
DEFAULT_UNIVERSE = ("VEA", "XLF", "SPY", "IWM", "TLT", "IEF", "SHY", "AGG")

# Conservative default per spec Phase 2 section 2: yfinance intraday data
# is delayed and rate-limited, and 1-minute bars are only available for the
# last ~7 days -- 5-minute bars are a more reliable default for a
# production-paper configuration than 1-minute.
DEFAULT_BAR_INTERVAL = BarInterval.FIVE_MINUTES

DEFAULT_BASE_BACKOFF_SECONDS = 5.0
DEFAULT_MAX_BACKOFF_SECONDS = 300.0
DEFAULT_UNHEALTHY_AFTER_FAILURES = 3

# "Materially changes" threshold for QUOTE_CHANGE events (spec section 10):
# fractional change in `last` since the last cached quote.
DEFAULT_QUOTE_CHANGE_THRESHOLD = 0.001  # 0.1%

DEFAULT_BAR_STORE_PATH = "data/intraday/bars.csv"
DEFAULT_OPTION_STORE_PATH = "data/intraday/options.csv"


@dataclass(frozen=True)
class DataConfig:
    universe: tuple[str, ...] = DEFAULT_UNIVERSE
    bar_interval: BarInterval = DEFAULT_BAR_INTERVAL
    stale_multiplier: float = DEFAULT_STALE_MULTIPLIER
    base_backoff_seconds: float = DEFAULT_BASE_BACKOFF_SECONDS
    max_backoff_seconds: float = DEFAULT_MAX_BACKOFF_SECONDS
    unhealthy_after_failures: int = DEFAULT_UNHEALTHY_AFTER_FAILURES
    quote_change_threshold: float = DEFAULT_QUOTE_CHANGE_THRESHOLD
    bar_store_path: str = DEFAULT_BAR_STORE_PATH
    option_store_path: str = DEFAULT_OPTION_STORE_PATH
