"""Immutable trade ledger for APEX-V1 prospective paper trading.

Every row gets a unique ID. Rows are never deleted or overwritten -- a
correction is a NEW row referencing the original ID via `correction_of`,
never an edit in place.
"""

import csv
import uuid
from pathlib import Path

LEDGER_COLUMNS = [
    "trade_id", "correction_of", "date", "ticker", "strategy_version", "git_commit",
    "regime", "signal_expected_return", "signal_confidence", "action",
    "target_qty", "prior_qty", "delta_qty", "execution_price", "order_id",
    "transaction_cost_bps", "dry_run", "notes",
]


def append_trade(ledger_path: Path, row: dict, correction_of: str | None = None) -> str:
    """Appends one immutable ledger row. Returns the new trade_id."""
    ledger_path.parent.mkdir(parents=True, exist_ok=True)
    trade_id = str(uuid.uuid4())
    is_new = not ledger_path.exists()
    with open(ledger_path, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=LEDGER_COLUMNS)
        if is_new:
            writer.writeheader()
        full_row = {"trade_id": trade_id, "correction_of": correction_of or "", **row}
        writer.writerow({k: full_row.get(k, "") for k in LEDGER_COLUMNS})
    return trade_id


def load_ledger(ledger_path: Path):
    import pandas as pd

    if not ledger_path.exists():
        return pd.DataFrame(columns=LEDGER_COLUMNS)
    return pd.read_csv(ledger_path, parse_dates=["date"])


EQUITY_CURVE_COLUMNS = ["date", "run_at", "equity", "cash", "git_commit", "strategy_version"]


def append_equity_snapshot(path: Path, row: dict) -> None:
    """Appends one row to the equity curve -- the basis for every weekly/
    monthly/milestone return calculation. Append-only, same discipline as
    the trade ledger.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    is_new = not path.exists()
    with open(path, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=EQUITY_CURVE_COLUMNS)
        if is_new:
            writer.writeheader()
        writer.writerow({k: row.get(k, "") for k in EQUITY_CURVE_COLUMNS})


def load_equity_curve(path: Path):
    import pandas as pd

    if not path.exists():
        return pd.DataFrame(columns=EQUITY_CURVE_COLUMNS)
    return pd.read_csv(path, parse_dates=["date"])
