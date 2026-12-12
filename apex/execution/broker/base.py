"""Module 8/Volume IX — Broker abstraction.

The rest of the platform talks to this interface only, never to a
broker-specific SDK directly, so the broker underneath can be swapped without
touching strategy logic.
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass


@dataclass
class AccountInfo:
    equity: float
    cash: float
    buying_power: float
    is_paper: bool


@dataclass
class Position:
    symbol: str
    qty: float
    avg_entry_price: float
    market_value: float
    unrealized_pl: float


@dataclass
class OrderResult:
    order_id: str
    symbol: str
    qty: float
    side: str
    status: str
    submitted_at: str


class Broker(ABC):
    @abstractmethod
    def account(self) -> AccountInfo:
        raise NotImplementedError

    @abstractmethod
    def positions(self) -> list[Position]:
        raise NotImplementedError

    @abstractmethod
    def submit_market_order(self, symbol: str, qty: float, side: str, time_in_force: str = "day") -> OrderResult:
        raise NotImplementedError

    @abstractmethod
    def cancel_order(self, order_id: str) -> None:
        raise NotImplementedError

    @abstractmethod
    def order_status(self, order_id: str) -> OrderResult:
        raise NotImplementedError

    @abstractmethod
    def recent_orders(self, limit: int = 50) -> list[OrderResult]:
        raise NotImplementedError
