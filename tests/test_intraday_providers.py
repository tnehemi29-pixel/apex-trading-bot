"""Tests for the yfinance-backed intraday providers. No real network calls
-- yfinance's module-level functions are patched, mirroring
tests/test_alpaca_broker.py's approach of mocking the SDK boundary rather
than the provider's own translation logic.
"""

from unittest.mock import patch

import pandas as pd
import pytest

from apex.intraday.bar import BarInterval
from apex.intraday.providers.yfinance_market_data import YFinanceMarketDataProvider
from apex.intraday.providers.yfinance_options import YFinanceOptionsProvider


def _fake_bars_df():
    index = pd.date_range("2024-06-10 09:30:00", periods=3, freq="5min", tz="America/New_York")
    return pd.DataFrame({
        "Open": [100.0, 100.5, 101.0],
        "High": [101.0, 101.5, 102.0],
        "Low": [99.5, 100.0, 100.5],
        "Close": [100.5, 101.0, 101.5],
        "Volume": [1000, 1100, 1200],
    }, index=index)


def test_get_bars_parses_yfinance_dataframe():
    provider = YFinanceMarketDataProvider()
    with patch("apex.intraday.providers.yfinance_market_data.yf.download", return_value=_fake_bars_df()):
        bars = provider.get_bars("SPY", BarInterval.FIVE_MINUTES, pd.Timestamp("2024-06-10", tz="UTC"), pd.Timestamp("2024-06-11", tz="UTC"))

    assert len(bars) == 3
    assert bars[0].ticker == "SPY"
    assert bars[0].interval == BarInterval.FIVE_MINUTES
    assert bars[0].close == 100.5
    assert bars == sorted(bars, key=lambda b: b.market_timestamp)


def test_get_bars_returns_empty_list_on_empty_response():
    provider = YFinanceMarketDataProvider()
    with patch("apex.intraday.providers.yfinance_market_data.yf.download", return_value=pd.DataFrame()):
        bars = provider.get_bars("SPY", BarInterval.FIVE_MINUTES, pd.Timestamp("2024-06-10", tz="UTC"), pd.Timestamp("2024-06-11", tz="UTC"))
    assert bars == []


def test_get_quote_derives_last_from_latest_bar_and_leaves_bid_ask_none():
    provider = YFinanceMarketDataProvider()
    with patch("apex.intraday.providers.yfinance_market_data.yf.download", return_value=_fake_bars_df()):
        quote = provider.get_quote("SPY")

    assert quote is not None
    assert quote.last == 101.5  # close of the last bar
    assert quote.bid is None
    assert quote.ask is None


def test_health_check_true_on_data():
    provider = YFinanceMarketDataProvider()
    with patch("apex.intraday.providers.yfinance_market_data.yf.download", return_value=_fake_bars_df()):
        health = provider.health_check()
    assert health.healthy


def test_health_check_false_on_empty_data():
    provider = YFinanceMarketDataProvider()
    with patch("apex.intraday.providers.yfinance_market_data.yf.download", return_value=pd.DataFrame()):
        health = provider.health_check()
    assert not health.healthy


def test_health_check_false_on_exception():
    provider = YFinanceMarketDataProvider()
    with patch("apex.intraday.providers.yfinance_market_data.yf.download", side_effect=RuntimeError("boom")):
        health = provider.health_check()
    assert not health.healthy
    assert "boom" in health.message


def _fake_option_chain():
    from types import SimpleNamespace

    calls = pd.DataFrame({
        "contractSymbol": ["SPY240621C00500000"],
        "strike": [500.0],
        "lastTradeDate": [pd.Timestamp("2024-06-10 15:00:00", tz="UTC")],
        "lastPrice": [1.10],
        "bid": [1.05],
        "ask": [1.15],
        "volume": [50],
        "openInterest": [200],
        "impliedVolatility": [0.21],
    })
    puts = pd.DataFrame({
        "contractSymbol": ["SPY240621P00500000"],
        "strike": [500.0],
        "lastTradeDate": [pd.Timestamp("2024-06-10 15:00:00", tz="UTC")],
        "lastPrice": [1.20],
        "bid": [1.15],
        "ask": [1.25],
        "volume": [40],
        "openInterest": [150],
        "impliedVolatility": [0.23],
    })
    return SimpleNamespace(calls=calls, puts=puts)


def test_options_provider_get_chain_maps_calls_and_puts():
    provider = YFinanceOptionsProvider()
    fake_ticker = type("FakeTicker", (), {
        "options": ["2024-06-21"],
        "option_chain": lambda self, exp: _fake_option_chain(),
    })()
    with patch("apex.intraday.providers.yfinance_options.yf.Ticker", return_value=fake_ticker):
        quotes = provider.get_chain("SPY")

    assert len(quotes) == 2
    call_quote = next(q for q in quotes if q.call_put == "call")
    assert call_quote.strike == 500.0
    assert call_quote.mid == pytest.approx(1.10, abs=0.01)
    # yfinance never provides Greeks -- always None, never fabricated.
    assert call_quote.delta is None
    assert call_quote.gamma is None


def test_options_provider_empty_expirations_returns_empty_chain():
    provider = YFinanceOptionsProvider()
    fake_ticker = type("FakeTicker", (), {"options": []})()
    with patch("apex.intraday.providers.yfinance_options.yf.Ticker", return_value=fake_ticker):
        assert provider.get_chain("SPY") == []
