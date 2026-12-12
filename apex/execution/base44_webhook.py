"""APEX -> Base44 portfolio-data webhook client.

Sends the already-built, already-validated portfolio export payload to the
user's own Base44 site. This credential (BASE44_WEBHOOK_API_KEY) is scoped
to this one purpose -- it is NOT a brokerage credential, grants no trading
permission, and this module never talks to a broker.

Auth format defaults to `Authorization: Bearer <secret>` (Base44's stated
default), but the header name and scheme are configurable via env vars in
case Base44's actual webhook expects something else:
  - BASE44_AUTH_HEADER  (default: "Authorization")
  - BASE44_AUTH_SCHEME  (default: "Bearer"; set to "" for a bare-value header,
    e.g. `X-API-Key: <secret>`)

The secret is read from the environment on every call and is never logged,
printed, or included in any report/response object returned to callers.
"""

import os

import requests

DEFAULT_AUTH_HEADER = "Authorization"
DEFAULT_AUTH_SCHEME = "Bearer"
DEFAULT_TIMEOUT_SECONDS = 10.0


class Base44ConfigError(RuntimeError):
    pass


def _auth_headers() -> dict[str, str]:
    api_key = os.environ.get("BASE44_WEBHOOK_API_KEY")
    if not api_key:
        raise Base44ConfigError(
            "BASE44_WEBHOOK_API_KEY is not set. Run scripts/generate_base44_secret.py "
            "to create one, then paste the same value into Base44's webhook configuration."
        )
    header_name = os.environ.get("BASE44_AUTH_HEADER", DEFAULT_AUTH_HEADER)
    scheme = os.environ.get("BASE44_AUTH_SCHEME", DEFAULT_AUTH_SCHEME)
    value = f"{scheme} {api_key}" if scheme else api_key
    return {header_name: value, "Content-Type": "application/json"}


def _webhook_url() -> str:
    url = os.environ.get("BASE44_WEBHOOK_URL")
    if not url:
        raise Base44ConfigError(
            "BASE44_WEBHOOK_URL is not set. Add it to .env -- this is the endpoint URL "
            "Base44 gives you for receiving webhook data (separate from the API key)."
        )
    return url


def send_portfolio_update(payload: dict, timeout: float = DEFAULT_TIMEOUT_SECONDS) -> requests.Response:
    """POSTs `payload` as JSON to the configured Base44 webhook. Raises
    Base44ConfigError if not configured; raises requests exceptions on
    network/HTTP failure (callers should catch broadly, same pattern as
    email sending elsewhere in this codebase -- a failed sync must never
    block or alter trading, reporting, or the local export file).
    """
    url = _webhook_url()
    headers = _auth_headers()
    response = requests.post(url, json=payload, headers=headers, timeout=timeout)
    return response
