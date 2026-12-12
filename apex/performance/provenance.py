"""Research-period provenance labels (spec section 18) and version
attribution helpers (section 19).

Labels come ONLY from explicit configuration (`ResearchPeriod` entries in
`PerformanceConfig.research_periods`). This module never infers a label
from dates or performance, never edits a configured period, and reports
anything that matches no configured period as UNCLASSIFIED -- so research
and prospective results cannot be silently blended, and an unlabeled record
is visibly unlabeled instead of being assumed PROSPECTIVE_PAPER.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

import pandas as pd

from apex.performance.common import IntegrityIssue


class ResearchLabel(str, Enum):
    DISCOVERY = "DISCOVERY"
    TRAINING = "TRAINING"
    VALIDATION = "VALIDATION"
    OUT_OF_SAMPLE = "OUT_OF_SAMPLE"
    PROSPECTIVE_PAPER = "PROSPECTIVE_PAPER"
    UNCLASSIFIED = "UNCLASSIFIED"


@dataclass(frozen=True)
class ResearchPeriod:
    """[start, end) half-open interval in UTC. `source` names the research
    document/registry entry that defines the boundary (provenance of the
    label itself)."""
    label: ResearchLabel
    start: pd.Timestamp
    end: pd.Timestamp | None  # None = open-ended (e.g. an ongoing prospective period)
    source: str = ""


def validate_periods(periods: tuple[ResearchPeriod, ...]) -> list[IntegrityIssue]:
    issues: list[IntegrityIssue] = []
    for p in periods:
        if p.start.tzinfo is None or (p.end is not None and p.end.tzinfo is None):
            issues.append(IntegrityIssue("RESEARCH_PERIOD_NAIVE_TIMESTAMP", f"{p.label.value} period boundaries must be tz-aware", "ERROR"))
    ordered = sorted((p for p in periods if p.start.tzinfo is not None), key=lambda p: p.start)
    for a, b in zip(ordered, ordered[1:]):
        if a.end is None or a.end > b.start:
            issues.append(IntegrityIssue(
                "RESEARCH_PERIOD_OVERLAP", f"{a.label.value} and {b.label.value} periods overlap; ambiguous records are UNCLASSIFIED", "ERROR",
            ))
    return issues


def classify(timestamp: pd.Timestamp | None, periods: tuple[ResearchPeriod, ...]) -> ResearchLabel:
    """Label for one timestamp. Ambiguous (overlapping) or unmatched
    timestamps are UNCLASSIFIED."""
    if timestamp is None or pd.isna(timestamp) or timestamp.tzinfo is None:
        return ResearchLabel.UNCLASSIFIED
    matches = {p.label for p in periods if p.start.tzinfo is not None and timestamp >= p.start and (p.end is None or timestamp < p.end)}
    if len(matches) == 1:
        return next(iter(matches))
    return ResearchLabel.UNCLASSIFIED
