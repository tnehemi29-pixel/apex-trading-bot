"""Daily wrap-up email via Gmail SMTP (App Password auth).

Credentials read from environment variables only (EMAIL_ADDRESS /
EMAIL_APP_PASSWORD), loaded from a gitignored .env by the caller -- never
hardcoded, never passed through chat, never logged. Same pattern as the
Alpaca broker credentials.
"""

import os
import smtplib
from email.message import EmailMessage


class EmailConfigError(RuntimeError):
    pass


def send_email(
    subject: str,
    body: str,
    to_address: str | None = None,
    from_address: str | None = None,
    app_password: str | None = None,
    smtp_host: str = "smtp.gmail.com",
    smtp_port: int = 587,
) -> None:
    from_address = from_address or os.environ.get("EMAIL_ADDRESS")
    app_password = app_password or os.environ.get("EMAIL_APP_PASSWORD")
    to_address = to_address or from_address  # default: send to self

    if not from_address or not app_password:
        raise EmailConfigError(
            "EMAIL_ADDRESS and EMAIL_APP_PASSWORD must be set (e.g. in ~/apex/.env) before sending email."
        )

    msg = EmailMessage()
    msg["Subject"] = subject
    msg["From"] = from_address
    msg["To"] = to_address
    msg.set_content(body)

    with smtplib.SMTP(smtp_host, smtp_port) as server:
        server.starttls()
        server.login(from_address, app_password)
        server.send_message(msg)
