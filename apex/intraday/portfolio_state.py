"""Formal portfolio state (Phase 6, spec section 2).

A `PortfolioState` is a computed snapshot, not a second source of truth --
it is derived entirely from `apex.intraday.capital.PaperPortfolioLedger`
(cash/reservations/positions) and `apex.intraday.position_registry.
PositionRegistry` (entry attribution/excursion tracking), both already
built and tested in Phase 4/5. Nothing here stores cash or quantity
independently; `build_portfolio_state()` is a pure function of those two
existing objects plus a mark-price map.

**Arithmetic, stated plainly:** Phase 4/5's ledger and position registry
already use plain `float` throughout (not `Decimal`) -- an established
convention this phase does not retrofit, since doing so would mean
rewriting already-validated Phase 4/5 code well beyond this phase's
"infrastructure and portfolio control, not strategy optimization"
mandate, and risk introducing new bugs into working code for a stylistic
change (see the phase's own "do not replace correct behavior for
stylistic reasons" instruction). The practical mitigation applied
instead: every money figure this module produces is rounded to the cent
(`round(x, 2)`) via `_money()` before it is stored or reported, so float
noise does not compound or leak into persisted records -- it does not
eliminate float representation error, but it stops it from accumulating
visibly across a chain of derived figures.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

import pandas as pd

from apex.intraday.capital import PaperPortfolioLedger
from apex.intraday.position_registry import PositionRegistry


class RiskState(str, Enum):
    NORMAL = "NORMAL"
    WARNING = "WARNING"
    HALTED = "HALTED"


class TradingState(str, Enum):
    ACTIVE = "ACTIVE"
    ENTRIES_BLOCKED = "ENTRIES_BLOCKED"  # e.g. data stale, halt active -- exits may still proceed
    HALTED = "HALTED"  # no new activity of any kind


def _money(x: float) -> float:
    return round(x, 2)


@dataclass(frozen=True)
class PositionSnapshot:
    """One open position as marked in a PortfolioState (Phase 7): the
    per-position detail needed to attribute unrealized P&L by
    strategy/asset/asset class -- PortfolioState alone only carries totals.
    `unrealized_pnl` is net of `remaining_entry_fees`, matching how
    PortfolioState.unrealized_pnl is defined.
    """
    ticker: str
    asset_class: str
    strategy_version: str
    direction: str
    quantity: float
    contract_multiplier: float
    entry_price: float
    mark_price: float | None  # None if no market data was available this cycle (entry price used for value)
    market_value: float
    unrealized_pnl: float
    remaining_entry_fees: float
    entry_candidate_id: str


@dataclass(frozen=True)
class PortfolioState:
    portfolio_id: str
    timestamp: pd.Timestamp
    cash: float
    reserved_cash: float
    available_cash: float
    gross_exposure: float
    net_exposure: float
    equity: float
    unrealized_pnl: float
    realized_pnl: float
    total_pnl: float
    daily_pnl: float
    peak_equity: float
    drawdown: float  # negative fraction, e.g. -0.05 for a 5% drawdown from peak
    open_position_count: int
    long_exposure: float
    short_exposure: float
    options_exposure: float
    etf_exposure: float
    risk_state: RiskState
    trading_state: TradingState
    # Added for Phase 7: the latest market data timestamp this snapshot was
    # marked with (None if no market data was available). `timestamp` is
    # the evaluation time; enforcing market_timestamp <= timestamp is the
    # performance engine's look-ahead check.
    market_timestamp: pd.Timestamp | None = None
    positions: tuple = ()  # tuple[PositionSnapshot, ...] (Phase 7)


class PortfolioStateTracker:
    """Maintains `peak_equity` and the day's starting equity across calls
    (both are path-dependent -- they cannot be recomputed from a single
    ledger/registry snapshot alone) and produces a fresh `PortfolioState`
    on demand. `risk_state`/`trading_state` are supplied by the caller
    (apex.intraday.risk_engine.RiskEngine owns that decision) rather than
    computed here -- this class only does portfolio arithmetic.
    """

    def __init__(self, portfolio_id: str, initial_cash: float, day_start_equity: float | None = None) -> None:
        self.portfolio_id = portfolio_id
        self._peak_equity = initial_cash
        self._day_start_equity = day_start_equity if day_start_equity is not None else initial_cash
        self._cumulative_realized_pnl = 0.0

    def start_new_day(self, equity: float) -> None:
        self._day_start_equity = equity

    def record_realized_pnl(self, amount: float) -> None:
        """Called by the caller (apex.intraday.portfolio_engine) with the
        INCREMENTAL realized P&L from every exit fill, partial or full, the
        moment it happens. Necessary because
        apex.intraday.position_registry.PositionRegistry.close() removes a
        PositionRecord entirely once it's fully closed -- without this
        running total, a fully-closed position's realized P&L would
        silently vanish from every subsequent PortfolioState instead of
        remaining part of the portfolio's cumulative total for the day
        (caught by tests/test_intraday_end_to_end.py's full-day simulation:
        realized_pnl read back as exactly 0.0 after two profitable round
        trips, since both positions had already fully closed).
        """
        self._cumulative_realized_pnl += amount

    def build(
        self,
        ledger: PaperPortfolioLedger,
        registry: PositionRegistry,
        mark_prices: dict[str, float],
        timestamp: pd.Timestamp,
        risk_state: RiskState = RiskState.NORMAL,
        trading_state: TradingState = TradingState.ACTIVE,
        market_timestamp: pd.Timestamp | None = None,
    ) -> PortfolioState:
        reserved_cash = ledger.total_reserved_cash()
        available_cash = ledger.available_cash()

        long_exposure = 0.0
        short_exposure = 0.0
        options_exposure = 0.0
        etf_exposure = 0.0
        unrealized_pnl = 0.0
        # NOT re-summed from registry.open_positions()'s own .realized_pnl
        # field: every exit fill's incremental realized P&L is already
        # added to this running total via record_realized_pnl() the
        # moment it happens (see that method's docstring for why summing
        # open positions alone silently drops closed positions' P&L).
        realized_pnl = self._cumulative_realized_pnl
        open_count = 0
        snapshots: list[PositionSnapshot] = []

        for record in registry.open_positions():
            price = mark_prices.get(record.ticker)
            unrealized = registry.update_unrealized(record.ticker, price) if price is not None else None
            market_value = record.quantity * record.contract_multiplier * (price if price is not None else record.entry_price)
            if record.direction == "long":
                long_exposure += market_value
            else:
                short_exposure += market_value
            if record.asset_class == "OPTION":
                options_exposure += market_value
            else:
                etf_exposure += market_value
            # Net of the entry fees not yet charged to realized P&L (the
            # still-open share), so that realized + unrealized equals
            # equity - initial capital exactly (Phase 7 audit fix; see
            # PositionRegistry.apply_partial_exit).
            remaining_fees = registry.remaining_entry_fees(record)
            net_unrealized = (unrealized or 0.0) - remaining_fees
            unrealized_pnl += net_unrealized
            snapshots.append(PositionSnapshot(
                ticker=record.ticker, asset_class=record.asset_class, strategy_version=record.entry_strategy_version,
                direction=record.direction, quantity=record.quantity, contract_multiplier=record.contract_multiplier,
                entry_price=record.entry_price, mark_price=price, market_value=_money(market_value),
                unrealized_pnl=_money(net_unrealized), remaining_entry_fees=_money(remaining_fees),
                entry_candidate_id=record.entry_candidate_id,
            ))
            if record.quantity != 0:
                open_count += 1

        gross_exposure = long_exposure + short_exposure
        net_exposure = long_exposure - short_exposure
        equity = ledger.cash + long_exposure - short_exposure  # short exposure is a liability, not an asset
        total_pnl = unrealized_pnl + realized_pnl
        daily_pnl = equity - self._day_start_equity

        self._peak_equity = max(self._peak_equity, equity)
        drawdown = (equity - self._peak_equity) / self._peak_equity if self._peak_equity else 0.0

        return PortfolioState(
            portfolio_id=self.portfolio_id,
            timestamp=timestamp,
            cash=_money(ledger.cash),
            reserved_cash=_money(reserved_cash),
            available_cash=_money(available_cash),
            gross_exposure=_money(gross_exposure),
            net_exposure=_money(net_exposure),
            equity=_money(equity),
            unrealized_pnl=_money(unrealized_pnl),
            realized_pnl=_money(realized_pnl),
            total_pnl=_money(total_pnl),
            daily_pnl=_money(daily_pnl),
            peak_equity=_money(self._peak_equity),
            drawdown=round(drawdown, 6),
            open_position_count=open_count,
            long_exposure=_money(long_exposure),
            short_exposure=_money(short_exposure),
            options_exposure=_money(options_exposure),
            etf_exposure=_money(etf_exposure),
            risk_state=risk_state,
            trading_state=trading_state,
            market_timestamp=market_timestamp,
            positions=tuple(snapshots),
        )
