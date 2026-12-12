"""Provider abstractions for intraday market data (Phase 2).

Mirrors the existing apex.data.providers.base.DataProvider and
apex.execution.broker.base.Broker pattern: an ABC per data source so
nothing downstream (cache, validation, the data engine) is ever hard-coded
to one vendor. yfinance is the only concrete implementation today (see
yfinance_market_data.py / yfinance_options.py), same as the daily job's
YFinanceProvider.
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass

import pandas as pd

from apex.intraday.bar import Bar, BarInterval, Quote
from apex.intraday.options import OptionQuote


@dataclass(frozen=True)
class ProviderHealth:
    healthy: bool
    message: str = ""


class MarketDataProvider(ABC):
    @abstractmethod
    def connect(self) -> None:
        raise NotImplementedError

    @abstractmethod
    def disconnect(self) -> None:
        raise NotImplementedError

    @abstractmethod
    def get_latest_bar(self, ticker: str, interval: BarInterval) -> Bar | None:
        raise NotImplementedError

    @abstractmethod
    def get_bars(self, ticker: str, interval: BarInterval, start: pd.Timestamp, end: pd.Timestamp) -> list[Bar]:
        raise NotImplementedError

    @abstractmethod
    def get_quote(self, ticker: str) -> Quote | None:
        raise NotImplementedError

    @abstractmethod
    def health_check(self) -> ProviderHealth:
        raise NotImplementedError


class OptionsDataProvider(ABC):
    @abstractmethod
    def connect(self) -> None:
        raise NotImplementedError

    @abstractmethod
    def disconnect(self) -> None:
        raise NotImplementedError

    @abstractmethod
    def get_chain(self, underlying: str) -> list[OptionQuote]:
        raise NotImplementedError

    @abstractmethod
    def get_quote(self, option_symbol: str, underlying: str) -> OptionQuote | None:
        raise NotImplementedError

    @abstractmethod
    def health_check(self) -> ProviderHealth:
        raise NotImplementedError
