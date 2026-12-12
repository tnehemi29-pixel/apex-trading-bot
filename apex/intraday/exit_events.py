"""Exit-pipeline event taxonomy and exit-attribution reasons (Phase 5,
spec sections 4, 20). A separate taxonomy from Phase 4's EntryEventType --
these describe the exit pipeline's own lifecycle.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any

import pandas as pd


class ExitEventType(str, Enum):
    EXIT_EVALUATED = "EXIT_EVALUATED"
    EXIT_CANDIDATE = "EXIT_CANDIDATE"
    EXIT_APPROVED = "EXIT_APPROVED"
    EXIT_REJECTED = "EXIT_REJECTED"
    EXIT_SUBMITTED = "EXIT_SUBMITTED"
    EXIT_PENDING = "EXIT_PENDING"
    EXIT_FILLED = "EXIT_FILLED"
    EXIT_PARTIAL = "EXIT_PARTIAL"
    EXIT_CANCELLED = "EXIT_CANCELLED"
    EXIT_EXPIRED = "EXIT_EXPIRED"
    EXIT_ERROR = "EXIT_ERROR"
    HOLD = "HOLD"


class ExitReason(str, Enum):
    """Spec section 20 -- every closed trade's reason must match the
    actual rule that triggered it. APEX-V1's frozen strategy has exactly
    one validated exit mechanism (the same regime-gate-plus-sizing
    eligibility check apex.intraday.strategy_gate already reuses for
    entries): SIGNAL_REVERSAL, REGIME_CHANGE, and ELIGIBILITY_LOST are the
    only reasons apex.intraday.exit_engine's real strategy-exit path ever
    constructs. STOP_CONDITION, PROFIT_TARGET, and TIME_EXIT are defined
    here because the taxonomy must be able to express them, but nothing in
    this codebase constructs them -- V1 has no stop-loss, profit-target,
    or holding-period rule to reuse, and inventing one would be exactly
    the "new exit rule" this phase is instructed not to add (see spec
    section 5 and section 34's research firewall; any such rule belongs in
    research/future_hypotheses.md first). DTE_EXIT and LIQUIDITY_EXIT ARE
    real and constructed -- they mirror the identical infrastructure
    safety floors apex.intraday.entry_engine already enforces on the way
    in (option_min_dte_days, option_min_open_interest, max_spread_fraction),
    applied symmetrically on the way out.
    """
    SIGNAL_REVERSAL = "SIGNAL_REVERSAL"
    REGIME_CHANGE = "REGIME_CHANGE"
    ELIGIBILITY_LOST = "ELIGIBILITY_LOST"
    STRATEGY_EXIT = "STRATEGY_EXIT"
    STOP_CONDITION = "STOP_CONDITION"  # reserved vocabulary -- never constructed, see class docstring
    PROFIT_TARGET = "PROFIT_TARGET"  # reserved vocabulary -- never constructed, see class docstring
    TIME_EXIT = "TIME_EXIT"  # reserved vocabulary -- never constructed, see class docstring
    DTE_EXIT = "DTE_EXIT"
    LIQUIDITY_EXIT = "LIQUIDITY_EXIT"
    RISK_EXIT = "RISK_EXIT"
    DATA_BLOCKED = "DATA_BLOCKED"
    POSITION_MISMATCH = "POSITION_MISMATCH"
    OTHER = "OTHER"


@dataclass(frozen=True)
class ExitEvent:
    """Spec section 4: every event requires timestamp, ticker, position_id,
    strategy_version, model_version, and reason -- carried as first-class
    fields here rather than buried in a generic `data` dict.
    """
    event_type: ExitEventType
    ticker: str
    position_id: str
    timestamp: pd.Timestamp
    event_id: str
    strategy_version: str
    model_version: str
    reason: str
    data: dict[str, Any] = field(default_factory=dict)
