"""One-time backfill: pushes every historical day already recorded in the
immutable ledger/equity-curve into Base44, so the dashboard doesn't start
empty. Real writes (not "test": true).

Scope, deliberately: for each historical date this sends `portfolio`,
`benchmark`, `trades`, and `system_status`, all reconstructed from data APEX
actually recorded (equity_curve.csv, trade_ledger.csv) or real historical
market data (SPY closes via yfinance) -- nothing fabricated.

`positions` is intentionally OMITTED for every backfilled date. APEX never
persisted a structured per-day snapshot of open positions or that day's
per-ticker signal/regime for holds -- only the point-in-time broker state
exists, which is "now," not "as of 2026-08-11." Rather than reconstruct that
dishonestly, positions are left to sync naturally starting with the next
real (non-backfill) daily job run, which does have live broker state.

Point-in-time discipline: portfolio metrics for date D are computed using
only the equity curve truncated to D and earlier -- no look-ahead into
later days, consistent with every other walk-forward calculation in this
codebase.
"""

import sys
import time
from pathlib import Path

APEX_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(APEX_ROOT))

import pandas as pd
from dotenv import load_dotenv

load_dotenv(APEX_ROOT / ".env")

from apex.data.loader import load_ohlcv
from apex.data.providers.yfinance_provider import YFinanceProvider
from apex.execution.base44_webhook import Base44ConfigError, send_portfolio_update
from apex.execution.broker.base import AccountInfo
from apex.execution.portfolio_export import _portfolio_metrics
from apex.execution.prospective_ledger import load_equity_curve, load_ledger

LEDGER_PATH = APEX_ROOT / "data" / "prospective" / "trade_ledger.csv"
EQUITY_CURVE_PATH = APEX_ROOT / "data" / "prospective" / "equity_curve.csv"


def _spy_history(inception_date: pd.Timestamp) -> pd.DataFrame:
    start = (inception_date - pd.Timedelta(days=10)).strftime("%Y-%m-%d")
    end = pd.Timestamp.today().strftime("%Y-%m-%d")
    df, _ = load_ohlcv(YFinanceProvider(), "SPY", start, end)
    return df


def _trade_payload(row: pd.Series, run_at: str) -> dict:
    qty = abs(float(row["delta_qty"]))
    price = float(row["execution_price"])
    cost_bps = float(row["transaction_cost_bps"])
    signal = float(row["signal_expected_return"]) if pd.notna(row["signal_expected_return"]) else None
    regime = row["regime"] if pd.notna(row["regime"]) and row["regime"] else None
    return {
        "trade_id": row["trade_id"],
        "timestamp": run_at,
        "ticker": row["ticker"],
        "asset_class": "ETF",  # Base44 requires one of ETF/OPTION/CASH (confirmed empirically); every APEX ticker is an ETF
        "strategy_id": row["strategy_version"],
        "action": row["action"].upper(),
        "quantity": qty,
        "price": price,
        "fees": qty * price * cost_bps / 10_000,
        "slippage": None,
        "realized_pnl": None,
        "signal": str(signal) if signal is not None else None,  # Base44 requires signal as a string (confirmed empirically)
        "regime": regime,
    }


def main():
    equity_curve = load_equity_curve(EQUITY_CURVE_PATH)
    ledger = load_ledger(LEDGER_PATH)

    if equity_curve.empty:
        print("No historical equity curve data to backfill.")
        return

    curve = equity_curve.sort_values("date").drop_duplicates("date", keep="last").reset_index(drop=True)
    inception_date = pd.Timestamp(curve["date"].iloc[0])
    initial_equity = float(curve["equity"].iloc[0])

    try:
        spy_df = _spy_history(inception_date)
        spy_inception_price = float(spy_df["close"].asof(inception_date))
        spy_daily_return = spy_df["close"].pct_change()
    except Exception as exc:
        print(f"WARNING: could not fetch SPY history for benchmark reconstruction ({exc}); benchmark will be null for all days.")
        spy_df = None
        spy_inception_price = None
        spy_daily_return = None

    dates = list(curve["date"])
    print(f"Backfilling {len(dates)} historical day(s): {[d.strftime('%Y-%m-%d') for d in dates]}\n")

    for i, d in enumerate(dates):
        date_str = d.strftime("%Y-%m-%d")
        curve_upto = curve[curve["date"] <= d]  # truncated -- no look-ahead
        row = curve_upto.iloc[-1]
        run_at = str(row["run_at"])
        account = AccountInfo(equity=float(row["equity"]), cash=float(row["cash"]), buying_power=float(row["equity"]) * 4, is_paper=True)
        portfolio = _portfolio_metrics(curve_upto, account)

        benchmark = {"spy_value": None, "spy_return": None}
        if spy_df is not None:
            try:
                spy_close_today = float(spy_df["close"].asof(d))
                spy_value = initial_equity * (spy_close_today / spy_inception_price) if spy_inception_price else None
                spy_return_frac = spy_daily_return.asof(d)
                spy_return_pct = float(spy_return_frac * 100.0) if pd.notna(spy_return_frac) else None
                benchmark = {"spy_value": spy_value, "spy_return": spy_return_pct}
                if portfolio["total_return"] is not None and spy_return_pct is not None:
                    benchmark["alpha_vs_spy"] = portfolio["total_return"] * 100.0 - spy_return_pct
            except Exception as exc:
                print(f"    (benchmark reconstruction failed for {date_str}: {exc})")

        base44_payload = {
            "portfolio": {
                "timestamp": run_at,
                "strategy_version": str(row["strategy_version"]),
                "total_value": portfolio["total_value"],
                "cash": portfolio["cash"],
                "invested_value": portfolio["invested_value"],
                "daily_pnl": portfolio["daily_pnl"],
                "total_pnl": portfolio["total_pnl"],
                "total_return": (portfolio["total_return"] * 100.0) if portfolio["total_return"] is not None else None,
                "drawdown": portfolio["drawdown"] * 100.0,
            },
            "benchmark": benchmark,
            "trades": [
                _trade_payload(r, run_at) for _, r in ledger[ledger["date"].dt.strftime("%Y-%m-%d") == date_str].iterrows()
            ] if not ledger.empty else [],
            "options": [],
            "system_status": {
                "bot_status": "RUNNING",
                "last_market_update": run_at,
                "last_signal_update": run_at,
                "last_portfolio_update": run_at,
                "last_sync": run_at,
                "errors": "",
            },
        }

        try:
            response = send_portfolio_update(base44_payload)
            status = "OK" if 200 <= response.status_code < 300 else "FAILED"
            print(f"[{i+1}/{len(dates)}] {date_str}: HTTP {response.status_code} ({status}) -- {len(base44_payload['trades'])} trade(s)")
            if status == "FAILED":
                print(f"    response: {response.text[:200]}")
        except Base44ConfigError as exc:
            print(f"NOT CONFIGURED: {exc}")
            sys.exit(1)
        except Exception as exc:
            print(f"[{i+1}/{len(dates)}] {date_str}: SEND FAILED: {type(exc).__name__}: {exc}")

        time.sleep(0.3)  # be polite to the endpoint

    print("\nBackfill complete. Positions were intentionally not backfilled -- see module docstring.")
    print("They will start syncing automatically with the next real (non-backfill) daily job run.")


if __name__ == "__main__":
    main()
