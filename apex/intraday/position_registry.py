"""Open-position registry with entry attribution (Phase 5).

Fills a gap surfaced by Phase 5's own requirements, not a change to any
entry decision logic: Phase 4's `PaperPortfolioLedger.positions` is only
`{ticker: quantity}` -- it never retained the entry price, entry signal,
entry timestamp, or cost basis needed to compute realized P&L, holding
period, or "signal at entry vs. signal at exit" once a position is later
closed. `apex.intraday.entry_engine.EntryEngine` gains an optional
`position_registry` collaborator (mirroring how it already took an
optional `opportunity_engine` in Phase 4) that records this attribution
the moment a fill confirms a position -- this is bookkeeping of what the
entry engine already decided, not a change to what it decides.
"""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from apex.intraday.ids import new_id


@dataclass
class PositionRecord:
    position_id: str
    ticker: str
    asset_class: str
    direction: str  # "long" | "short" -- the position's own direction, distinct from an order's buy/sell side
    quantity: float  # current open quantity; reduced by partial exits, reaches 0 at full close
    original_quantity: float  # quantity at entry -- never changes
    contract_multiplier: float
    entry_price: float
    entry_timestamp: pd.Timestamp
    entry_market_timestamp: pd.Timestamp
    entry_signal: float
    entry_confidence: float
    entry_regime: str | None
    entry_model_version: str
    entry_strategy_version: str
    entry_candidate_id: str
    cost_basis: float  # total dollars committed at entry (quantity * multiplier * entry_price + entry fees)
    option_symbol: str | None = None
    entry_fees: float = 0.0  # fees paid on entry; deducted from realized P&L pro rata as quantity exits
    realized_pnl: float = 0.0  # accumulates across partial exits, net of exit fees and the exited share of entry fees
    exited_quantity: float = 0.0
    peak_unrealized_pnl: float = float("-inf")
    max_favorable_excursion: float = 0.0  # best unrealized P&L ever observed (>= 0)
    max_adverse_excursion: float = 0.0  # worst unrealized P&L ever observed, as a magnitude (>= 0)


class PositionRegistry:
    """One open PositionRecord per ticker (APEX-V1's frozen strategy has
    no add-to-position behavior, matching apex.intraday.entry_engine's own
    position check) -- closed positions are removed from the "open" view
    but the caller (apex.intraday.exit_store) is responsible for
    persisting the closed record before it's dropped.
    """

    def __init__(self) -> None:
        self._positions: dict[str, PositionRecord] = {}

    def open_position(
        self, ticker: str, asset_class: str, direction: str, quantity: float, contract_multiplier: float,
        entry_price: float, entry_timestamp: pd.Timestamp, entry_market_timestamp: pd.Timestamp,
        entry_signal: float, entry_confidence: float, entry_regime: str | None, entry_model_version: str,
        entry_strategy_version: str, entry_candidate_id: str, cost_basis: float, option_symbol: str | None = None,
        entry_fees: float = 0.0,
    ) -> PositionRecord:
        record = PositionRecord(
            position_id=new_id("position"), ticker=ticker, asset_class=asset_class, direction=direction,
            quantity=quantity, original_quantity=quantity, contract_multiplier=contract_multiplier,
            entry_price=entry_price, entry_timestamp=entry_timestamp, entry_market_timestamp=entry_market_timestamp,
            entry_signal=entry_signal, entry_confidence=entry_confidence, entry_regime=entry_regime,
            entry_model_version=entry_model_version, entry_strategy_version=entry_strategy_version,
            entry_candidate_id=entry_candidate_id, cost_basis=cost_basis, option_symbol=option_symbol,
            entry_fees=entry_fees,
        )
        self._positions[ticker] = record
        return record

    def get(self, ticker: str) -> PositionRecord | None:
        return self._positions.get(ticker)

    def open_positions(self) -> list[PositionRecord]:
        """Added for Phase 6 (apex.intraday.portfolio_state): portfolio-
        wide aggregation needs every open position, not just one ticker
        at a time.
        """
        return list(self._positions.values())

    def update_unrealized(self, ticker: str, current_price: float) -> float | None:
        """Recomputes unrealized P&L for the still-open quantity and
        updates peak/MAE/MFE (spec section 19). Returns the current
        unrealized P&L, or None if no such position is open.
        """
        record = self._positions.get(ticker)
        if record is None:
            return None
        sign = 1 if record.direction == "long" else -1
        unrealized = sign * (current_price - record.entry_price) * record.quantity * record.contract_multiplier
        record.peak_unrealized_pnl = max(record.peak_unrealized_pnl, unrealized)
        record.max_favorable_excursion = max(record.max_favorable_excursion, unrealized)
        record.max_adverse_excursion = max(record.max_adverse_excursion, -unrealized)
        return unrealized

    def apply_partial_exit(self, ticker: str, exited_quantity: float, exit_price: float, fees: float) -> float:
        """Records a partial (or final) exit fill's realized P&L and
        reduces the tracked open quantity -- does NOT itself remove the
        position from the registry even if quantity reaches zero; the
        caller (apex.intraday.exit_engine) calls `close()` explicitly once
        it has confirmed full closure, keeping "is this fully closed" an
        explicit decision rather than an incidental side effect of
        arithmetic reaching exactly zero.
        """
        record = self._positions[ticker]
        sign = 1 if record.direction == "long" else -1
        # Bug fix (Phase 7 audit): entry fees were never deducted from
        # realized P&L, so a round trip's reported P&L exceeded its true
        # cash result by exactly the entry fees. The exited share of the
        # entry fees is now charged here, pro rata by quantity.
        entry_fee_share = record.entry_fees * (exited_quantity / record.original_quantity) if record.original_quantity else 0.0
        realized = sign * (exit_price - record.entry_price) * exited_quantity * record.contract_multiplier - fees - entry_fee_share
        record.realized_pnl += realized
        record.exited_quantity += exited_quantity
        record.quantity = max(record.original_quantity - record.exited_quantity, 0.0)
        return realized

    @staticmethod
    def remaining_entry_fees(record: PositionRecord) -> float:
        """Entry fees not yet charged to realized P&L (the still-open share)."""
        if not record.original_quantity:
            return 0.0
        return record.entry_fees * (record.quantity / record.original_quantity)

    def close(self, ticker: str) -> PositionRecord | None:
        return self._positions.pop(ticker, None)
