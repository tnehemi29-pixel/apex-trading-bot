from unittest.mock import MagicMock, patch

import pytest

from apex.execution.email_report import EmailConfigError, send_email


def test_missing_credentials_raises(monkeypatch):
    monkeypatch.delenv("EMAIL_ADDRESS", raising=False)
    monkeypatch.delenv("EMAIL_APP_PASSWORD", raising=False)
    with pytest.raises(EmailConfigError):
        send_email("subject", "body")


def test_sends_with_correct_smtp_calls():
    with patch("apex.execution.email_report.smtplib.SMTP") as mock_smtp_cls:
        mock_server = MagicMock()
        mock_smtp_cls.return_value.__enter__.return_value = mock_server

        send_email(
            "Test Subject", "Test Body",
            from_address="bot@example.com", app_password="fake_pw", to_address="me@example.com",
        )

        mock_smtp_cls.assert_called_once_with("smtp.gmail.com", 587)
        mock_server.starttls.assert_called_once()
        mock_server.login.assert_called_once_with("bot@example.com", "fake_pw")
        mock_server.send_message.assert_called_once()

        sent_msg = mock_server.send_message.call_args[0][0]
        assert sent_msg["Subject"] == "Test Subject"
        assert sent_msg["From"] == "bot@example.com"
        assert sent_msg["To"] == "me@example.com"
        assert "Test Body" in sent_msg.get_content()


def test_defaults_to_address_to_from_address_when_unspecified():
    with patch("apex.execution.email_report.smtplib.SMTP") as mock_smtp_cls:
        mock_server = MagicMock()
        mock_smtp_cls.return_value.__enter__.return_value = mock_server

        send_email("Subject", "Body", from_address="me@example.com", app_password="pw")

        sent_msg = mock_server.send_message.call_args[0][0]
        assert sent_msg["To"] == "me@example.com"


def test_reads_credentials_from_env_when_not_passed(monkeypatch):
    monkeypatch.setenv("EMAIL_ADDRESS", "env@example.com")
    monkeypatch.setenv("EMAIL_APP_PASSWORD", "env_pw")
    with patch("apex.execution.email_report.smtplib.SMTP") as mock_smtp_cls:
        mock_server = MagicMock()
        mock_smtp_cls.return_value.__enter__.return_value = mock_server

        send_email("Subject", "Body")

        mock_server.login.assert_called_once_with("env@example.com", "env_pw")
