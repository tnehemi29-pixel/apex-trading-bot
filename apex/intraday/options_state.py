"""Options signal/position state (Phase 3, spec section 17).

Tracked separately from the underlying's SignalState -- an options
contract has its own price, IV, Greeks, DTE, and liquidity, and the
correct action for the option is not assumed to match the underlying's.
An underlying signal change only marks the option position as needing
re-evaluation; it does not, by itself, decide what that re-evaluation
concludes (that decision belongs to whatever exit/entry logic evaluates
it -- none of which Phase 3 invents a new version of).
"""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from apex.intraday.options import OptionQuote
from apex.intraday.position_state_machine import PositionState


@dataclass
class OptionPositionState:
    underlying_ticker: str
    option_symbol: str
    position_state: PositionState
    latest_quote: OptionQuote | None
    needs_reevaluation: bool = False
    last_reevaluation_reason: str | None = None
    last_updated: pd.Timestamp | None = None


class OptionsStateTracker:
    """Holds OptionPositionState per tracked contract, keyed by
    option_symbol. Stores whatever apex.intraday.providers.
    yfinance_options actually reported for a contract's Greeks/IV/etc.
    (None where that provider doesn't supply a field, never fabricated --
    see that module's docstring) -- this class computes nothing about the
    contract itself, only tracks state and re-evaluation flags.
    """

    def __init__(self) -> None:
        self._positions: dict[str, OptionPositionState] = {}
        self._by_underlying: dict[str, set[str]] = {}

    def track(self, underlying_ticker: str, option_symbol: str, position_state: PositionState = PositionState.FLAT) -> None:
        if option_symbol not in self._positions:
            self._positions[option_symbol] = OptionPositionState(
                underlying_ticker=underlying_ticker, option_symbol=option_symbol,
                position_state=position_state, latest_quote=None,
            )
        self._by_underlying.setdefault(underlying_ticker, set()).add(option_symbol)

    def update_quote(self, quote: OptionQuote) -> None:
        state = self._positions.get(quote.option_symbol)
        if state is None:
            self.track(quote.underlying, quote.option_symbol)
            state = self._positions[quote.option_symbol]
        state.latest_quote = quote
        state.last_updated = quote.received_timestamp

    def get(self, option_symbol: str) -> OptionPositionState | None:
        return self._positions.get(option_symbol)

    def positions_for_underlying(self, underlying_ticker: str) -> list[OptionPositionState]:
        symbols = self._by_underlying.get(underlying_ticker, set())
        return [self._positions[s] for s in symbols]

    def on_underlying_signal_change(self, underlying_ticker: str, reason: str) -> list[OptionPositionState]:
        """Spec section 17: "An underlying signal change must trigger
        re-evaluation of the option position." Marks every tracked option
        position on this underlying as needing re-evaluation and returns
        them -- it does not itself decide or execute any action.
        """
        affected = self.positions_for_underlying(underlying_ticker)
        for state in affected:
            state.needs_reevaluation = True
            state.last_reevaluation_reason = reason
        return affected

    def clear_reevaluation_flag(self, option_symbol: str) -> None:
        state = self._positions.get(option_symbol)
        if state is not None:
            state.needs_reevaluation = False
            state.last_reevaluation_reason = None
