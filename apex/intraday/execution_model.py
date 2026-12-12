"""Simulated paper-order execution (Phase 4, spec sections 11-12, 15).

Entirely local simulation -- never calls apex.execution.broker.
alpaca_paper.AlpacaPaperBroker or any real API. This is deliberate: the
once-daily APEX-V1 job already submits real orders to a real Alpaca paper
account once per day; running the continuous intraday engine's far more
frequent evaluations against that same account would (a) risk hammering
Alpaca's API, and (b) mix two different order-submission mechanisms into
one account's history, contaminating V1's own track record. The intraday
engine keeps its own, fully separate simulated portfolio
(apex.intraday.capital.PaperPortfolioLedger).

The active execution assumption (`ExecutionAssumption.AGGRESSOR`, i.e.
"cross the spread") is the frozen default for prospective use, per spec
section 12's "the active assumption must be part of the frozen prospective
configuration" -- see research/intraday_v1_spec.md's Phase 4 section.
Fee rate (5 bps) is not invented: it is the exact transaction_cost_bps
APEX-V1 already uses (scripts/prospective_daily_job.py's COST_BPS).
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

import pandas as pd

APEX_V1_FEE_BPS = 5.0  # reused verbatim from scripts/prospective_daily_job.py's COST_BPS


class ExecutionAssumption(str, Enum):
    AGGRESSOR = "AGGRESSOR"  # buy at ask, sell at bid -- crosses the spread, the conservative assumption
    MIDPOINT = "MIDPOINT"  # fill at (bid+ask)/2 -- optimistic, not the default


@dataclass(frozen=True)
class ExecutionConfig:
    assumption: ExecutionAssumption = ExecutionAssumption.AGGRESSOR
    additional_slippage_bps: float = 0.0  # beyond spread-crossing; infra default, not validated (section 35)
    fee_bps: float = APEX_V1_FEE_BPS


class ExecutionError(RuntimeError):
    pass


@dataclass(frozen=True)
class SimulatedFill:
    quote_timestamp: pd.Timestamp
    expected_price: float
    execution_price: float
    spread: float | None
    slippage: float
    fees: float


def _reference_prices(bid: float | None, ask: float | None, last: float | None) -> tuple[float, float, float | None]:
    """Returns (expected_price, base_fill_price, spread) from whatever
    quote fields are actually available -- never fabricates a bid/ask that
    wasn't provided (matches apex.intraday.providers' own "flag rather than
    invent" discipline). Falls back to `last` only when no bid/ask exists.
    """
    if bid is not None and ask is not None:
        mid = (bid + ask) / 2.0
        return mid, bid, ask
    if last is not None:
        return last, last, last
    raise ExecutionError("no usable price (bid/ask/last all missing) to simulate a fill against")


def simulate_fill(
    direction: str, quantity: float, quote_timestamp: pd.Timestamp,
    bid: float | None, ask: float | None, last: float | None,
    config: ExecutionConfig = ExecutionConfig(), contract_multiplier: float = 1.0,
) -> SimulatedFill:
    """Simulates one fill. `direction` is "buy" or "sell". Works for both
    ETF quotes (apex.intraday.bar.Quote) and option quotes
    (apex.intraday.options.OptionQuote) -- callers pass in bid/ask/last
    from whichever, this function doesn't need to know which.

    `contract_multiplier` (100 for standard equity options, 1 for ETFs)
    scales notional-based figures (slippage dollars, fees) -- `quantity`
    is always the number of shares/contracts, and `execution_price`/
    `expected_price` are always the raw per-share/per-contract price
    (never pre-multiplied), matching how option premiums are actually
    quoted. Getting this wrong would misstate an option trade's real
    notional by 100x.
    """
    if direction not in ("buy", "sell"):
        raise ValueError(f"direction must be 'buy' or 'sell', got {direction!r}")

    expected_price, bid_or_last, ask_or_last = _reference_prices(bid, ask, last)
    spread = (ask_or_last - bid_or_last) if (bid is not None and ask is not None) else None

    if config.assumption == ExecutionAssumption.MIDPOINT:
        base_price = expected_price
    else:  # AGGRESSOR -- cross the spread
        base_price = ask_or_last if direction == "buy" else bid_or_last

    slippage_multiplier = 1 + (config.additional_slippage_bps / 10_000) if direction == "buy" else 1 - (config.additional_slippage_bps / 10_000)
    execution_price = base_price * slippage_multiplier

    notional_quantity = quantity * contract_multiplier
    slippage = abs(execution_price - expected_price) * notional_quantity
    fees = abs(execution_price * notional_quantity) * (config.fee_bps / 10_000)

    return SimulatedFill(
        quote_timestamp=quote_timestamp, expected_price=expected_price, execution_price=execution_price,
        spread=spread, slippage=slippage, fees=fees,
    )
