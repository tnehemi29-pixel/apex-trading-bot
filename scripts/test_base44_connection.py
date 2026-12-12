"""Connection test for the APEX -> Base44 webhook. Sends ONLY a small,
clearly-fake dummy payload -- no real portfolio data, no ledger/equity-curve
reads, no broker import, no trades. Safe to run any time, as often as
wanted, purely to verify BASE44_WEBHOOK_URL / BASE44_WEBHOOK_API_KEY are
configured correctly and Base44 accepts the request.

Never prints the secret -- only the HTTP status code and a truncated
response body.
"""

import sys
from pathlib import Path

APEX_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(APEX_ROOT))

from dotenv import load_dotenv

load_dotenv(APEX_ROOT / ".env")

from apex.execution.base44_webhook import Base44ConfigError, send_portfolio_update

# Matches Base44's own documented test example exactly: "test": true tells
# ingestApexPortfolio to validate the payload and return the normal receipt
# shape WITHOUT writing anything -- safe to run any time.
DUMMY_PAYLOAD = {
    "test": True,
    "portfolio": {
        "timestamp": "1970-01-01T00:00:00Z",
        "strategy_version": "APEX-CONNECTION-TEST",
        "total_value": 100000.0,
    },
}


def main():
    try:
        response = send_portfolio_update(DUMMY_PAYLOAD)
    except Base44ConfigError as exc:
        print(f"NOT CONFIGURED: {exc}")
        sys.exit(1)
    except Exception as exc:
        print(f"CONNECTION FAILED: {type(exc).__name__}: {exc}")
        sys.exit(1)

    body_preview = response.text[:300]
    print(f"HTTP {response.status_code}")
    print(f"Response body (truncated): {body_preview}")

    if 200 <= response.status_code < 300:
        print("SUCCESS: Base44 accepted the dummy payload.")
        sys.exit(0)
    else:
        print("FAILED: Base44 did not return a 2xx status -- check the URL, header format, and secret.")
        sys.exit(1)


if __name__ == "__main__":
    main()
