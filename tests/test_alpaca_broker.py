"""Unit tests for the Alpaca paper broker wrapper. No real network calls and
no real credentials -- TradingClient is fully mocked, since these tests
verify OUR translation logic (Broker interface <-> Alpaca's SDK objects), not
Alpaca's API itself.
"""

from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from apex.execution.broker.alpaca_paper import AlpacaConfigError, AlpacaPaperBroker


def _fake_account():
    return SimpleNamespace(equity="10000.00", cash="5000.00", buying_power="10000.00")


def _fake_position():
    return SimpleNamespace(symbol="SPY", qty="10", avg_entry_price="450.00", market_value="4550.00", unrealized_pl="50.00")


def _fake_order(order_id="abc-123", symbol="SPY", qty="5", side="buy", status="filled"):
    return SimpleNamespace(
        id=order_id, symbol=symbol, qty=qty,
        side=SimpleNamespace(value=side), status=SimpleNamespace(value=status),
        submitted_at="2025-01-01T10:00:00Z",
    )


def test_missing_credentials_raises_config_error(monkeypatch):
    monkeypatch.delenv("ALPACA_API_KEY_ID", raising=False)
    monkeypatch.delenv("ALPACA_API_SECRET_KEY", raising=False)
    with pytest.raises(AlpacaConfigError):
        AlpacaPaperBroker()


def test_connects_with_paper_true_always():
    with patch("apex.execution.broker.alpaca_paper.TradingClient") as mock_client_cls:
        AlpacaPaperBroker(api_key_id="fake_id", secret_key="fake_secret")
        _, kwargs = mock_client_cls.call_args
        assert kwargs["paper"] is True
        assert kwargs["api_key"] == "fake_id"
        assert kwargs["secret_key"] == "fake_secret"


def test_account_translation():
    with patch("apex.execution.broker.alpaca_paper.TradingClient") as mock_client_cls:
        mock_client = MagicMock()
        mock_client.get_account.return_value = _fake_account()
        mock_client_cls.return_value = mock_client

        broker = AlpacaPaperBroker(api_key_id="x", secret_key="y")
        acc = broker.account()

        assert acc.equity == 10000.00
        assert acc.cash == 5000.00
        assert acc.buying_power == 10000.00
        assert acc.is_paper is True


def test_positions_translation():
    with patch("apex.execution.broker.alpaca_paper.TradingClient") as mock_client_cls:
        mock_client = MagicMock()
        mock_client.get_all_positions.return_value = [_fake_position()]
        mock_client_cls.return_value = mock_client

        broker = AlpacaPaperBroker(api_key_id="x", secret_key="y")
        positions = broker.positions()

        assert len(positions) == 1
        assert positions[0].symbol == "SPY"
        assert positions[0].qty == 10.0
        assert positions[0].unrealized_pl == 50.0


def test_submit_market_order_rejects_invalid_side():
    with patch("apex.execution.broker.alpaca_paper.TradingClient") as mock_client_cls:
        mock_client_cls.return_value = MagicMock()
        broker = AlpacaPaperBroker(api_key_id="x", secret_key="y")
        with pytest.raises(ValueError):
            broker.submit_market_order("SPY", 1, side="sideways")


def test_submit_market_order_translation():
    with patch("apex.execution.broker.alpaca_paper.TradingClient") as mock_client_cls:
        mock_client = MagicMock()
        mock_client.submit_order.return_value = _fake_order()
        mock_client_cls.return_value = mock_client

        broker = AlpacaPaperBroker(api_key_id="x", secret_key="y")
        result = broker.submit_market_order("SPY", 5, side="buy")

        assert result.order_id == "abc-123"
        assert result.symbol == "SPY"
        assert result.qty == 5.0
        assert result.side == "buy"
        assert result.status == "filled"

        # confirm what was actually sent to Alpaca's SDK
        sent_request = mock_client.submit_order.call_args.kwargs["order_data"]
        assert sent_request.symbol == "SPY"
        assert sent_request.qty == 5


def test_cancel_order_delegates_to_client():
    with patch("apex.execution.broker.alpaca_paper.TradingClient") as mock_client_cls:
        mock_client = MagicMock()
        mock_client_cls.return_value = mock_client
        broker = AlpacaPaperBroker(api_key_id="x", secret_key="y")

        broker.cancel_order("abc-123")
        mock_client.cancel_order_by_id.assert_called_once_with("abc-123")


def test_recent_orders_translation():
    with patch("apex.execution.broker.alpaca_paper.TradingClient") as mock_client_cls:
        mock_client = MagicMock()
        mock_client.get_orders.return_value = [_fake_order(order_id="o1"), _fake_order(order_id="o2", side="sell")]
        mock_client_cls.return_value = mock_client

        broker = AlpacaPaperBroker(api_key_id="x", secret_key="y")
        orders = broker.recent_orders(limit=10)

        assert [o.order_id for o in orders] == ["o1", "o2"]
        assert orders[1].side == "sell"
