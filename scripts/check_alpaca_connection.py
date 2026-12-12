"""Read-only connection check: confirms ~/apex/.env credentials actually work
against Alpaca's PAPER endpoint. Does not place any orders.
"""

import sys
from pathlib import Path

from dotenv import load_dotenv

from apex.execution.broker.alpaca_paper import AlpacaConfigError, AlpacaPaperBroker

load_dotenv(Path(__file__).resolve().parent.parent / ".env")


def main():
    try:
        broker = AlpacaPaperBroker()
    except AlpacaConfigError as exc:
        print(f"Config error: {exc}")
        sys.exit(1)

    try:
        acc = broker.account()
    except Exception as exc:
        print(f"Connection failed: {type(exc).__name__}: {exc}")
        print("(If this says 'unauthorized', double-check the keys in ~/apex/.env are PAPER keys,")
        print(" not live keys -- Alpaca rejects the wrong kind on this endpoint.)")
        sys.exit(1)

    print("Connected to Alpaca paper account successfully.")
    print(f"  is_paper      : {acc.is_paper}")
    print(f"  equity        : ${acc.equity:,.2f}")
    print(f"  cash          : ${acc.cash:,.2f}")
    print(f"  buying_power  : ${acc.buying_power:,.2f}")

    positions = broker.positions()
    print(f"\nOpen positions: {len(positions)}")
    for p in positions:
        print(f"  {p.symbol}: {p.qty} shares, unrealized P&L ${p.unrealized_pl:,.2f}")


if __name__ == "__main__":
    main()
