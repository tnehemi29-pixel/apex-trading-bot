"""Position-level risk view (Phase 6, spec section 3).

`PositionRisk` is a computed view over an existing
`apex.intraday.position_registry.PositionRecord` plus current market data
-- not a new source of truth. ETF share sizing and options contract
sizing are never conflated: `market_value`/`cost_basis` always route
through the position's own `contract_multiplier` (1 for ETFs, 100 for a
standard equity option), matching the same discipline
`apex.intraday.entry_engine`/`exit_engine` already established.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

import pandas as pd

from apex.intraday.options import OptionQuote
from apex.intraday.position_registry import PositionRecord


class LiquidityStatus(str, Enum):
    OK = "OK"
    THIN = "THIN"
    UNKNOWN = "UNKNOWN"  # no quote data available to judge -- never guessed


class PositionRiskStatus(str, Enum):
    NORMAL = "NORMAL"
    ELEVATED = "ELEVATED"  # e.g. large unrealized loss, wide spread, near expiration
    UNKNOWN = "UNKNOWN"


@dataclass(frozen=True)
class PositionRisk:
    symbol: str
    asset_class: str
    quantity: float
    entry_price: float
    current_price: float
    market_value: float
    cost_basis: float
    unrealized_pnl: float
    unrealized_pnl_pct: float | None
    realized_pnl: float
    portfolio_weight: float | None
    direction: str
    days_held: float
    liquidity_status: LiquidityStatus
    risk_status: PositionRiskStatus
    # Options-only fields (spec section 3) -- None for an ETF position,
    # and None (never fabricated) for any field a real option quote
    # doesn't supply (apex.intraday.providers.yfinance_options never
    # supplies Greeks -- see that module's docstring).
    underlying: str | None = None
    contract_id: str | None = None
    expiration: pd.Timestamp | None = None
    strike: float | None = None
    option_type: str | None = None
    delta: float | None = None
    gamma: float | None = None
    theta: float | None = None
    vega: float | None = None
    implied_volatility: float | None = None
    open_interest: float | None = None
    bid: float | None = None
    ask: float | None = None
    spread_pct: float | None = None
    days_to_expiration: float | None = None
    contract_multiplier: float = 1.0


def build_position_risk(
    record: PositionRecord,
    current_price: float | None,
    now: pd.Timestamp,
    portfolio_equity: float | None = None,
    option_quote: OptionQuote | None = None,
    thin_spread_threshold: float = 0.02,
) -> PositionRisk:
    price = current_price if current_price is not None else record.entry_price
    market_value = record.quantity * record.contract_multiplier * price
    cost_basis = record.cost_basis
    sign = 1 if record.direction == "long" else -1
    unrealized_pnl = sign * (price - record.entry_price) * record.quantity * record.contract_multiplier
    unrealized_pnl_pct = (unrealized_pnl / abs(cost_basis)) if cost_basis else None
    portfolio_weight = (abs(market_value) / portfolio_equity) if portfolio_equity else None
    days_held = (now - record.entry_timestamp).total_seconds() / 86400.0

    liquidity_status = LiquidityStatus.UNKNOWN
    spread_pct = None
    if option_quote is not None and option_quote.bid is not None and option_quote.ask is not None and option_quote.bid > 0:
        spread_pct = (option_quote.ask - option_quote.bid) / option_quote.bid
        liquidity_status = LiquidityStatus.THIN if spread_pct > thin_spread_threshold else LiquidityStatus.OK

    days_to_expiration = None
    if option_quote is not None and option_quote.expiration is not None:
        days_to_expiration = (option_quote.expiration - now).total_seconds() / 86400.0

    risk_status = PositionRiskStatus.UNKNOWN
    if current_price is not None:
        risk_status = PositionRiskStatus.NORMAL
        if unrealized_pnl_pct is not None and unrealized_pnl_pct < -0.10:
            risk_status = PositionRiskStatus.ELEVATED
        if liquidity_status == LiquidityStatus.THIN:
            risk_status = PositionRiskStatus.ELEVATED
        if days_to_expiration is not None and days_to_expiration <= 1.0:
            risk_status = PositionRiskStatus.ELEVATED

    if record.asset_class != "OPTION":
        return PositionRisk(
            symbol=record.ticker, asset_class=record.asset_class, quantity=record.quantity,
            entry_price=record.entry_price, current_price=price, market_value=market_value, cost_basis=cost_basis,
            unrealized_pnl=unrealized_pnl, unrealized_pnl_pct=unrealized_pnl_pct, realized_pnl=record.realized_pnl,
            portfolio_weight=portfolio_weight, direction=record.direction, days_held=days_held,
            liquidity_status=liquidity_status, risk_status=risk_status, contract_multiplier=record.contract_multiplier,
        )

    return PositionRisk(
        symbol=record.ticker, asset_class=record.asset_class, quantity=record.quantity,
        entry_price=record.entry_price, current_price=price, market_value=market_value, cost_basis=cost_basis,
        unrealized_pnl=unrealized_pnl, unrealized_pnl_pct=unrealized_pnl_pct, realized_pnl=record.realized_pnl,
        portfolio_weight=portfolio_weight, direction=record.direction, days_held=days_held,
        liquidity_status=liquidity_status, risk_status=risk_status,
        underlying=option_quote.underlying if option_quote else record.ticker,
        contract_id=record.option_symbol,
        expiration=option_quote.expiration if option_quote else None,
        strike=option_quote.strike if option_quote else None,
        option_type=option_quote.call_put if option_quote else None,
        delta=option_quote.delta if option_quote else None,
        gamma=option_quote.gamma if option_quote else None,
        theta=option_quote.theta if option_quote else None,
        vega=option_quote.vega if option_quote else None,
        implied_volatility=option_quote.implied_volatility if option_quote else None,
        open_interest=option_quote.open_interest if option_quote else None,
        bid=option_quote.bid if option_quote else None,
        ask=option_quote.ask if option_quote else None,
        spread_pct=spread_pct,
        days_to_expiration=days_to_expiration,
        contract_multiplier=record.contract_multiplier,
    )
