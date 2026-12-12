"""Signal/opportunity event taxonomy (Phase 3, spec section 3).

Deliberately a separate taxonomy from apex.intraday.events.EventType (Phase
1/2's market-data events) -- these describe state/evaluation outcomes, not
market-data arrival. They are NOT trades: ENTRY_CANDIDATE and
EXIT_CANDIDATE mean "this is now worth evaluating," not "an order was
placed" (no order-placement code exists anywhere in Phase 3).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any

import pandas as pd


class SignalEventType(str, Enum):
    SIGNAL_INITIALIZED = "SIGNAL_INITIALIZED"
    SIGNAL_UNCHANGED = "SIGNAL_UNCHANGED"
    SIGNAL_STRENGTHENED = "SIGNAL_STRENGTHENED"
    SIGNAL_WEAKENED = "SIGNAL_WEAKENED"
    SIGNAL_REVERSED = "SIGNAL_REVERSED"
    CONFIDENCE_INCREASED = "CONFIDENCE_INCREASED"
    CONFIDENCE_DECREASED = "CONFIDENCE_DECREASED"
    REGIME_CHANGED = "REGIME_CHANGED"
    ENTRY_CANDIDATE = "ENTRY_CANDIDATE"
    EXIT_CANDIDATE = "EXIT_CANDIDATE"
    NO_ACTION = "NO_ACTION"
    DATA_STALE = "DATA_STALE"
    MODEL_UNAVAILABLE = "MODEL_UNAVAILABLE"
    RISK_BLOCKED = "RISK_BLOCKED"
    LOOKAHEAD_VIOLATION = "LOOKAHEAD_VIOLATION"  # spec section 19
    STATE_MISMATCH = "STATE_MISMATCH"  # spec section 24


@dataclass(frozen=True)
class SignalEvent:
    event_type: SignalEventType
    ticker: str
    market_timestamp: pd.Timestamp
    evaluation_timestamp: pd.Timestamp
    event_id: str
    data: dict[str, Any] = field(default_factory=dict)


def generate_event_id(prefix: str, ticker: str, timestamp: pd.Timestamp) -> str:
    """Deterministic, human-legible event ID, e.g. APEX-SIGNAL-20260914-SPY-094500
    (spec section 7's own example format). Deterministic in the sense that
    the same (prefix, ticker, timestamp) always produces the same ID --
    that determinism is what makes duplicate detection possible without a
    separate lookup, not a source of randomness/uniqueness on its own
    (two distinct observations at the exact same wall-clock second would
    collide, same as the spec's own example scheme would).
    """
    ts = timestamp.tz_convert("UTC") if timestamp.tzinfo is not None else timestamp
    return f"APEX-{prefix}-{ts.strftime('%Y%m%d')}-{ticker}-{ts.strftime('%H%M%S')}"
