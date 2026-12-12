"""Phase 18 -- counterfactual analysis (section 6). Every result is labeled `COUNTERFACTUAL` (enforced at construction,
not just by convention) and is a pure, deterministic recomputation over the session's own already-recorded intraday
bars (`apex.ops.session.SessionStore`'s journal -- the SAME decoded market data the real cycle already saw, never a
new simulation). Nothing here is automatically treated as evidence for anything: a `CounterfactualResult` is inert
data; turning one into a hypothesis is a SEPARATE, explicit step a human or `AdaptiveHypothesisGenerator` takes later
(section 23), and a static check (`tests/test_p18_counterfactuals.py::test_no_function_here_produces_a_hypothesis`)
confirms this module has no path to `StructuredHypothesis` at all.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import pandas as pd

from apex.quant.trade_learning import TradeLearningRecord
from apex.research_lab.common import to_plain

COUNTERFACTUAL_LABEL = "COUNTERFACTUAL"
COUNTERFACTUAL_KINDS = ("ENTRY_ONE_BAR_LATER", "ENTRY_ONE_BAR_EARLIER", "SMALLER_SIZE", "STAYED_FLAT", "ALTERNATE_EXIT", "POST_EXIT_DRIFT")


class CounterfactualError(ValueError):
    pass


@dataclass(frozen=True)
class CounterfactualResult:
    kind: str
    description: str
    hypothetical_pnl: float | None
    comparison_to_actual: float | None  # hypothetical - actual, in the same units as hypothetical_pnl; None when not computable
    label: str = COUNTERFACTUAL_LABEL

    def __post_init__(self) -> None:
        if self.label != COUNTERFACTUAL_LABEL:
            raise CounterfactualError(f"a counterfactual result must carry label={COUNTERFACTUAL_LABEL!r}, got {self.label!r}")
        if self.kind not in COUNTERFACTUAL_KINDS:
            raise CounterfactualError(f"kind must be one of {COUNTERFACTUAL_KINDS}, got {self.kind!r}")

    def as_dict(self) -> dict:
        return to_plain(self)


def intraday_closes(ops: Any, session_id: str, ticker: str) -> pd.Series:
    """The session's own recorded intraday closes for one asset -- read from the journal it already wrote, decoded
    the same way `apex.ops.prospective.session_observations` already does. Not a new data source."""
    from apex.ops.session import SessionStore
    from apex.ops.state_codec import decode
    rows: list[tuple[pd.Timestamp, float]] = []
    for rec in SessionStore(ops.paper_dir, session_id).journal():
        if rec.get("kind") != "CYCLE_BEGIN":
            continue
        inp = decode(rec["inputs"])
        sl = inp.get("market_data", {}).get(ticker)
        if sl is not None and getattr(sl, "bar", None) is not None:
            rows.append((pd.Timestamp(rec["now"]), float(sl.bar.close)))
    rows.sort(key=lambda x: x[0])
    return pd.Series([v for _, v in rows], index=pd.DatetimeIndex([t for t, _ in rows]))


def _nearest_idx(closes: pd.Series, ts: pd.Timestamp) -> int | None:
    if not len(closes):
        return None
    idx = closes.index.get_indexer([pd.Timestamp(ts)], method="nearest")[0]
    return int(idx) if idx >= 0 else None


def _side(direction: str) -> float:
    return 1.0 if direction == "buy" else -1.0


def entry_shift_counterfactual(record: TradeLearningRecord, closes: pd.Series, bars: int) -> CounterfactualResult:
    """`bars=+1` -> one bar later, `bars=-1` -> one bar earlier. The actual EXIT bar is held fixed; only the entry
    moment moves, so this isolates the effect of entry timing alone."""
    kind = "ENTRY_ONE_BAR_LATER" if bars > 0 else "ENTRY_ONE_BAR_EARLIER"
    ei, xi = _nearest_idx(closes, record.entry.entry_timestamp), _nearest_idx(closes, record.outcome.exit_timestamp)
    if ei is None or xi is None or ei + bars < 0 or ei + bars >= len(closes):
        return CounterfactualResult(kind, f"entry shifted by {bars} bar(s): insufficient intraday data to compute", None, None)
    hyp_entry = float(closes.iloc[ei + bars])
    hyp_pnl = _side(record.entry.direction) * (float(closes.iloc[xi]) - hyp_entry) * record.outcome.quantity_exited
    return CounterfactualResult(kind, f"entry at bar {ei + bars} instead of {ei} (price {hyp_entry:.4f} vs actual {record.entry.entry_price:.4f}), same exit bar",
                                hyp_pnl, hyp_pnl - record.outcome.net_pnl)


def smaller_size_counterfactual(record: TradeLearningRecord, scale: float = 0.5) -> CounterfactualResult:
    if not (0 < scale < 1):
        raise CounterfactualError("scale must be strictly between 0 and 1 (a SMALLER size, per section 6's own example)")
    hyp_pnl = record.outcome.net_pnl * scale
    return CounterfactualResult("SMALLER_SIZE", f"position scaled to {scale:.0%} of the actual size", hyp_pnl, hyp_pnl - record.outcome.net_pnl)


def stayed_flat_counterfactual(record: TradeLearningRecord) -> CounterfactualResult:
    return CounterfactualResult("STAYED_FLAT", "no position taken at all", 0.0, 0.0 - record.outcome.net_pnl)


def alternate_exit_counterfactual(record: TradeLearningRecord, closes: pd.Series, bars_later: int = 1) -> CounterfactualResult:
    """The 'configured alternative exit condition' this module can compute without a second exit engine: exiting
    `bars_later` bars after the actual exit instead of at it (i.e., holding longer under otherwise identical rules)."""
    xi = _nearest_idx(closes, record.outcome.exit_timestamp)
    ei = _nearest_idx(closes, record.entry.entry_timestamp)
    if xi is None or ei is None or xi + bars_later >= len(closes):
        return CounterfactualResult("ALTERNATE_EXIT", f"exiting {bars_later} bar(s) later than actual: insufficient intraday data to compute", None, None)
    hyp_exit = float(closes.iloc[xi + bars_later])
    hyp_pnl = _side(record.entry.direction) * (hyp_exit - record.entry.entry_price) * record.outcome.quantity_exited
    return CounterfactualResult("ALTERNATE_EXIT", f"held {bars_later} bar(s) past the actual exit (price {hyp_exit:.4f} vs actual exit {record.outcome.exit_price:.4f})",
                                hyp_pnl, hyp_pnl - record.outcome.net_pnl)


def post_exit_drift_counterfactual(record: TradeLearningRecord, closes: pd.Series) -> CounterfactualResult:
    """What happened to the asset AFTER the actual exit, through the last bar this session recorded -- descriptive
    only; the strategy already closed the position, so this has no hypothetical P&L of its own (`None`), just the
    asset's own subsequent path."""
    xi = _nearest_idx(closes, record.outcome.exit_timestamp)
    if xi is None or xi >= len(closes) - 1:
        return CounterfactualResult("POST_EXIT_DRIFT", "no bars recorded after the actual exit this session", None, None)
    later = float(closes.iloc[-1])
    drift = (later / record.outcome.exit_price) - 1
    return CounterfactualResult("POST_EXIT_DRIFT", f"asset moved {drift:+.4%} from the exit price through the session's last recorded bar", None, drift)


def all_counterfactuals(ops: Any, record: TradeLearningRecord) -> list[CounterfactualResult]:
    closes = intraday_closes(ops, record.session_id, record.asset)
    return [entry_shift_counterfactual(record, closes, 1), entry_shift_counterfactual(record, closes, -1), smaller_size_counterfactual(record),
           stayed_flat_counterfactual(record), alternate_exit_counterfactual(record, closes), post_exit_drift_counterfactual(record, closes)]
