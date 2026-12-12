"""Entry-pipeline event taxonomy (Phase 4, spec section 30). A separate
taxonomy from Phase 3's SignalEventType (signal/opportunity state) and
Phase 1/2's EventType (market data/scheduling) -- these describe the
paper-order pipeline's own lifecycle specifically.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any

import pandas as pd


class EntryEventType(str, Enum):
    ENTRY_APPROVED = "ENTRY_APPROVED"
    ENTRY_REJECTED = "ENTRY_REJECTED"
    ENTRY_SUBMITTED = "ENTRY_SUBMITTED"
    ENTRY_FILLED = "ENTRY_FILLED"
    ENTRY_PARTIAL = "ENTRY_PARTIAL"
    ENTRY_CANCELLED = "ENTRY_CANCELLED"
    ENTRY_ERROR = "ENTRY_ERROR"


@dataclass(frozen=True)
class EntryEvent:
    event_type: EntryEventType
    candidate_id: str
    ticker: str
    timestamp: pd.Timestamp
    event_id: str
    data: dict[str, Any] = field(default_factory=dict)
