"""Configuration for the continuous intraday engine (see
research/intraday_v1_spec.md). Only the scheduler/session config below is
consumed by anything yet -- Phase 1 is the event-driven scheduler alone.

Follows this codebase's existing convention of module-level constants
rather than a shared apex/config.py (which does not exist; see
scripts/prospective_daily_job.py's own STRATEGY_VERSION).
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import timedelta
from enum import Enum

from apex.intraday.market_calendar import DEFAULT_CALENDAR_NAME, MarketSession

STRATEGY_VERSION = "APEX-INTRADAY-V1"


class EvaluationFrequency(Enum):
    """Configurable cadence for TIME_BASED_EVALUATION (spec section 2)."""
    ONE_MINUTE = timedelta(minutes=1)
    FIVE_MINUTES = timedelta(minutes=5)
    FIFTEEN_MINUTES = timedelta(minutes=15)
    THIRTY_MINUTES = timedelta(minutes=30)
    HOURLY = timedelta(hours=1)
    DAILY = timedelta(days=1)


# Conservative default per spec section 2 ("The initial paper-trading
# configuration should use a conservative interval appropriate to the
# available data quality"): the only data provider today is yfinance
# (apex.data.providers.yfinance_provider), which is explicitly documented as
# research-only, with delayed and rate-limited intraday data. 15 minutes,
# not 1 minute, until intraday data quality has been separately assessed
# (Phase 2).
DEFAULT_EVALUATION_FREQUENCY = EvaluationFrequency.FIFTEEN_MINUTES


@dataclass(frozen=True)
class IntradayConfig:
    strategy_version: str = STRATEGY_VERSION
    evaluation_frequency: EvaluationFrequency = DEFAULT_EVALUATION_FREQUENCY
    # Spec section 4: the default trading window is REGULAR SESSION; PRE/POST
    # market data does not drive regular-session paper trades unless a
    # separate strategy is explicitly validated for those periods (not done).
    trading_session: MarketSession = MarketSession.REGULAR
    calendar_name: str = DEFAULT_CALENDAR_NAME
