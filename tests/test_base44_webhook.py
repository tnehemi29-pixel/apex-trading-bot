from unittest.mock import MagicMock, patch

import pytest

from apex.execution.base44_webhook import Base44ConfigError, send_portfolio_update


def test_missing_api_key_raises(monkeypatch):
    monkeypatch.delenv("BASE44_WEBHOOK_API_KEY", raising=False)
    monkeypatch.setenv("BASE44_WEBHOOK_URL", "https://example.base44.app/webhook")
    with pytest.raises(Base44ConfigError):
        send_portfolio_update({"dummy": True})


def test_missing_url_raises(monkeypatch):
    monkeypatch.setenv("BASE44_WEBHOOK_API_KEY", "fake-secret-value")
    monkeypatch.delenv("BASE44_WEBHOOK_URL", raising=False)
    with pytest.raises(Base44ConfigError):
        send_portfolio_update({"dummy": True})


def test_default_auth_uses_bearer_scheme(monkeypatch):
    monkeypatch.setenv("BASE44_WEBHOOK_API_KEY", "fake-secret-value")
    monkeypatch.setenv("BASE44_WEBHOOK_URL", "https://example.base44.app/webhook")
    monkeypatch.delenv("BASE44_AUTH_HEADER", raising=False)
    monkeypatch.delenv("BASE44_AUTH_SCHEME", raising=False)

    with patch("apex.execution.base44_webhook.requests.post") as mock_post:
        mock_post.return_value = MagicMock(status_code=200, text="ok")
        send_portfolio_update({"dummy": True})

        args, kwargs = mock_post.call_args
        assert args[0] == "https://example.base44.app/webhook"
        assert kwargs["headers"]["Authorization"] == "Bearer fake-secret-value"
        assert kwargs["json"] == {"dummy": True}


def test_custom_header_and_scheme_are_configurable(monkeypatch):
    monkeypatch.setenv("BASE44_WEBHOOK_API_KEY", "fake-secret-value")
    monkeypatch.setenv("BASE44_WEBHOOK_URL", "https://example.base44.app/webhook")
    monkeypatch.setenv("BASE44_AUTH_HEADER", "X-API-Key")
    monkeypatch.setenv("BASE44_AUTH_SCHEME", "")

    with patch("apex.execution.base44_webhook.requests.post") as mock_post:
        mock_post.return_value = MagicMock(status_code=200, text="ok")
        send_portfolio_update({"dummy": True})

        _, kwargs = mock_post.call_args
        assert kwargs["headers"]["X-API-Key"] == "fake-secret-value"
        assert "Authorization" not in kwargs["headers"]


def test_posts_to_configured_url(monkeypatch):
    monkeypatch.setenv("BASE44_WEBHOOK_API_KEY", "fake-secret-value")
    monkeypatch.setenv("BASE44_WEBHOOK_URL", "https://example.base44.app/webhook")

    with patch("apex.execution.base44_webhook.requests.post") as mock_post:
        mock_post.return_value = MagicMock(status_code=200, text="ok")
        send_portfolio_update({"dummy": True})

        args, _ = mock_post.call_args
        assert args[0] == "https://example.base44.app/webhook"


def test_returns_response_object(monkeypatch):
    monkeypatch.setenv("BASE44_WEBHOOK_API_KEY", "fake-secret-value")
    monkeypatch.setenv("BASE44_WEBHOOK_URL", "https://example.base44.app/webhook")

    with patch("apex.execution.base44_webhook.requests.post") as mock_post:
        fake_response = MagicMock(status_code=201, text="created")
        mock_post.return_value = fake_response
        result = send_portfolio_update({"dummy": True})
        assert result is fake_response


def test_secret_never_appears_in_str_of_config_error(monkeypatch):
    monkeypatch.delenv("BASE44_WEBHOOK_API_KEY", raising=False)
    monkeypatch.setenv("BASE44_WEBHOOK_URL", "https://example.base44.app/webhook")
    try:
        send_portfolio_update({"dummy": True})
    except Base44ConfigError as exc:
        assert "fake-secret-value" not in str(exc)
