"""Alpaca paper-trading broker implementation.

Hard safety property, not a configuration option: this class ALWAYS connects
`paper=True`. There is no parameter, flag, or environment variable anywhere
in this file that can flip it to live trading — that boundary is enforced by
the ground rules for this whole project (no real capital, ever, from this
codebase), and it's enforced here in code, not just in a docstring.

Practically, this is also self-checking: Alpaca's paper and live API keys are
different credentials tied to different endpoints. If `.env` ever contained
live keys by mistake, connecting with `paper=True` (which targets
paper-api.alpaca.markets) would simply fail authentication rather than
silently placing real orders — Alpaca itself rejects live keys on the paper
endpoint and vice versa.

Credentials are read from environment variables (loaded from `.env` via
python-dotenv by the caller, or set directly) — never hardcoded, never passed
through chat, never logged.
"""

import os

from alpaca.trading.client import TradingClient
from alpaca.trading.enums import OrderSide, TimeInForce
from alpaca.trading.requests import GetOrdersRequest, MarketOrderRequest

from .base import AccountInfo, Broker, OrderResult, Position


class AlpacaConfigError(RuntimeError):
    pass


class AlpacaPaperBroker(Broker):
    def __init__(self, api_key_id: str | None = None, secret_key: str | None = None):
        api_key_id = api_key_id or os.environ.get("ALPACA_API_KEY_ID")
        secret_key = secret_key or os.environ.get("ALPACA_API_SECRET_KEY")
        if not api_key_id or not secret_key:
            raise AlpacaConfigError(
                "ALPACA_API_KEY_ID and ALPACA_API_SECRET_KEY must be set (e.g. in ~/apex/.env) "
                "before connecting to Alpaca."
            )
        self._client = TradingClient(api_key=api_key_id, secret_key=secret_key, paper=True)  # never configurable

    def account(self) -> AccountInfo:
        acc = self._client.get_account()
        return AccountInfo(
            equity=float(acc.equity),
            cash=float(acc.cash),
            buying_power=float(acc.buying_power),
            is_paper=True,  # a fact about this class, not read from Alpaca's response (see module docstring)
        )

    def positions(self) -> list[Position]:
        return [
            Position(
                symbol=p.symbol,
                qty=float(p.qty),
                avg_entry_price=float(p.avg_entry_price),
                market_value=float(p.market_value),
                unrealized_pl=float(p.unrealized_pl),
            )
            for p in self._client.get_all_positions()
        ]

    def submit_market_order(self, symbol: str, qty: float, side: str, time_in_force: str = "day") -> OrderResult:
        if side not in ("buy", "sell"):
            raise ValueError(f"side must be 'buy' or 'sell', got {side!r}")
        order_request = MarketOrderRequest(
            symbol=symbol,
            qty=qty,
            side=OrderSide.BUY if side == "buy" else OrderSide.SELL,
            time_in_force=TimeInForce(time_in_force),
        )
        order = self._client.submit_order(order_data=order_request)
        return _to_order_result(order)

    def cancel_order(self, order_id: str) -> None:
        self._client.cancel_order_by_id(order_id)

    def order_status(self, order_id: str) -> OrderResult:
        return _to_order_result(self._client.get_order_by_id(order_id))

    def recent_orders(self, limit: int = 50) -> list[OrderResult]:
        request = GetOrdersRequest(limit=limit)
        return [_to_order_result(o) for o in self._client.get_orders(filter=request)]


def _to_order_result(order) -> OrderResult:
    return OrderResult(
        order_id=str(order.id),
        symbol=order.symbol,
        qty=float(order.qty) if order.qty is not None else 0.0,
        side=order.side.value if hasattr(order.side, "value") else str(order.side),
        status=order.status.value if hasattr(order.status, "value") else str(order.status),
        submitted_at=str(order.submitted_at),
    )
