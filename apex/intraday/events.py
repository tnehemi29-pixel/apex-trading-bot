"""Event taxonomy for the continuous intraday engine (see
research/intraday_v1_spec.md for the full phase plan).

Phase 1 (apex.intraday.scheduler) constructs MARKET_OPEN, MARKET_CLOSE,
and TIME_BASED_EVALUATION. Phase 2 (apex.intraday.engine) additionally
constructs NEW_BAR, DATA_STALE, DATA_INVALID, PROVIDER_DISCONNECTED,
PROVIDER_RECONNECTED, and QUOTE_CHANGE. The remaining members are defined
now because the spec fixes these exact names for the intraday event log
(spec section 22) and later phases (signal state tracking, entry/exit
engines) will construct them -- an unused member here is reserved
vocabulary, not dead code.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any

import pandas as pd


class EventType(str, Enum):
    # Implemented in Phase 1 (apex.intraday.scheduler.IntradayScheduler.tick)
    MARKET_OPEN = "MARKET_OPEN"
    MARKET_CLOSE = "MARKET_CLOSE"
    TIME_BASED_EVALUATION = "TIME_BASED_EVALUATION"

    # Implemented in Phase 2 (apex.intraday.engine.MarketDataEngine.poll/recover)
    NEW_BAR = "NEW_BAR"
    DATA_STALE = "DATA_STALE"
    DATA_INVALID = "DATA_INVALID"
    PROVIDER_DISCONNECTED = "PROVIDER_DISCONNECTED"
    PROVIDER_RECONNECTED = "PROVIDER_RECONNECTED"
    QUOTE_CHANGE = "QUOTE_CHANGE"

    # Reserved for later phases -- not constructed anywhere yet
    SIGNIFICANT_PRICE_MOVEMENT = "SIGNIFICANT_PRICE_MOVEMENT"
    VOLUME_ANOMALY = "VOLUME_ANOMALY"
    VOLATILITY_CHANGE = "VOLATILITY_CHANGE"
    REGIME_TRANSITION = "REGIME_TRANSITION"
    SIGNAL_CHANGE = "SIGNAL_CHANGE"
    POSITION_THRESHOLD_CROSSED = "POSITION_THRESHOLD_CROSSED"


@dataclass(frozen=True)
class Event:
    """One entry in the intraday event stream. `ticker` is None for
    session-level events (MARKET_OPEN, MARKET_CLOSE, TIME_BASED_EVALUATION);
    per-ticker events (NEW_BAR, DATA_STALE, QUOTE_CHANGE, and later phases'
    SIGNAL_CHANGE, ...) set it. `data` carries event-specific detail.
    """
    event_type: EventType
    timestamp: pd.Timestamp
    ticker: str | None = None
    data: dict[str, Any] = field(default_factory=dict)
