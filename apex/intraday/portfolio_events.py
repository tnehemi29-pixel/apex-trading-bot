"""Portfolio-level event taxonomy (Phase 6, spec section 14). A separate
taxonomy from Phase 3/4/5's signal/entry/exit events -- these describe the
portfolio coordinator's own decisions.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any

import pandas as pd


class PortfolioEventType(str, Enum):
    PORTFOLIO_UPDATED = "PORTFOLIO_UPDATED"
    PORTFOLIO_RISK_CHECKED = "PORTFOLIO_RISK_CHECKED"
    RISK_WARNING = "RISK_WARNING"
    RISK_BLOCKED = "RISK_BLOCKED"
    CAPITAL_RESERVED = "CAPITAL_RESERVED"
    CAPITAL_RELEASED = "CAPITAL_RELEASED"
    ALLOCATION_APPROVED = "ALLOCATION_APPROVED"
    ALLOCATION_REJECTED = "ALLOCATION_REJECTED"
    PORTFOLIO_RISK_HALT = "PORTFOLIO_RISK_HALT"
    PORTFOLIO_RISK_RESUMED = "PORTFOLIO_RISK_RESUMED"
    POSITION_RECONCILED = "POSITION_RECONCILED"
    RECONCILIATION_FAILURE = "RECONCILIATION_FAILURE"
    PORTFOLIO_SNAPSHOT_CREATED = "PORTFOLIO_SNAPSHOT_CREATED"
    RISK_ENGINE_UNAVAILABLE = "RISK_ENGINE_UNAVAILABLE"  # Phase 10: a failed risk check on an EXIT (exits only reduce risk and proceed)
    SIGNAL_REJECTED_INACTIVE_MODEL = "SIGNAL_REJECTED_INACTIVE_MODEL"  # Phase 8: observation not from the FROZEN_ACTIVE model


SYSTEM_VERSION = "APEX-INTRADAY-V1-PHASE6"


@dataclass(frozen=True)
class PortfolioEvent:
    """Spec section 14: every event carries the full identification set
    listed there -- symbol/strategy_id are optional (None for a portfolio-
    wide event with no single associated ticker/strategy).
    """
    event_type: PortfolioEventType
    event_id: str
    timestamp: pd.Timestamp
    evaluation_timestamp: pd.Timestamp
    market_timestamp: pd.Timestamp | None
    portfolio_id: str
    symbol: str | None
    strategy_id: str | None
    reason_codes: list[str] = field(default_factory=list)
    payload: dict[str, Any] = field(default_factory=dict)
    system_version: str = SYSTEM_VERSION
