"""Tests for apex.intraday.validation.validate_option_quote / validate_chain."""

import pandas as pd

from apex.intraday.options import OptionQuote
from apex.intraday.validation import validate_chain, validate_option_quote

NOW = pd.Timestamp("2024-06-10 10:00:00", tz="America/New_York")


def _quote(symbol="SPY240621C00500000", strike=500.0, call_put="call", expiration="2024-06-21", bid=1.0, ask=1.2) -> OptionQuote:
    return OptionQuote(
        underlying="SPY", option_symbol=symbol, call_put=call_put, strike=strike,
        expiration=pd.Timestamp(expiration, tz="UTC"),
        market_timestamp=NOW, received_timestamp=NOW,
        bid=bid, ask=ask, last=1.1, mid=1.1, volume=100, open_interest=500,
        implied_volatility=0.22,
    )


def test_normal_quote_is_valid():
    result = validate_option_quote(_quote())
    assert result.valid


def test_greeks_missing_is_not_an_error():
    # yfinance never provides Greeks -- missing (None) must not be flagged
    # as invalid, since that would make every real quote from that provider
    # fail validation.
    quote = _quote()
    assert quote.delta is None
    result = validate_option_quote(quote)
    assert result.valid


def test_non_positive_strike_is_an_error():
    result = validate_option_quote(_quote(strike=0.0))
    assert not result.valid
    assert any("strike" in e for e in result.errors)


def test_invalid_call_put_is_an_error():
    result = validate_option_quote(_quote(call_put="banana"))
    assert not result.valid


def test_bid_greater_than_ask_is_an_error():
    result = validate_option_quote(_quote(bid=2.0, ask=1.0))
    assert not result.valid
    assert any("bid" in e and "ask" in e for e in result.errors)


def test_expiration_before_market_timestamp_is_a_warning():
    result = validate_option_quote(_quote(expiration="2024-06-01"))  # before NOW (2024-06-10)
    assert result.valid  # a warning, not blocking
    assert any("expiration" in w for w in result.warnings)


def test_validate_chain_duplicate_symbol_is_an_error():
    chain = [_quote(symbol="A"), _quote(symbol="A")]
    result = validate_chain(chain)
    assert not result.valid
    assert any("duplicate" in e for e in result.errors)


def test_validate_chain_aggregates_per_quote_errors():
    chain = [_quote(symbol="A", strike=500.0), _quote(symbol="B", strike=-1.0)]
    result = validate_chain(chain)
    assert not result.valid
    assert len(result.errors) == 1
