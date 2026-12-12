"""Weekly APEX-V1 report. Reports trailing-5-trading-day stats if enough
history exists; states INSUFFICIENT DATA otherwise -- never fabricated.
Meant to be run once a week (e.g. via its own scheduled task, added
separately once V1 has accumulated enough history to be worth reporting).
"""

import sys
from pathlib import Path

APEX_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(APEX_ROOT))

from apex.execution.prospective_evaluation import evaluate_period, trading_days_observed
from apex.execution.prospective_ledger import load_ledger

EQUITY_CURVE_PATH = APEX_ROOT / "data" / "prospective" / "equity_curve.csv"
LEDGER_PATH = APEX_ROOT / "data" / "prospective" / "trade_ledger.csv"
WEEK_WINDOW = 5


def main():
    n_days = trading_days_observed(EQUITY_CURVE_PATH)
    print(f"=== APEX-V1 Weekly Report (n_days observed: {n_days}) ===\n")

    result = evaluate_period(EQUITY_CURVE_PATH, min_days=WEEK_WINDOW, window_days=WEEK_WINDOW)
    if not result.sufficient:
        print(f"INSUFFICIENT DATA: {n_days} of {WEEK_WINDOW} trading days needed for a weekly window.")
        return

    print(f"Weekly return: {result.total_return:.4%}")
    print(f"Rolling Sharpe (5-day window): {result.sharpe:.4f}  (not statistically meaningful at this sample size --")
    print("  reported as a raw observation only, consistent with the pre-registered evaluation schedule.)")
    print(f"Rolling max drawdown: {result.max_dd:.4%}")
    print(f"Win rate: {result.win_rate:.2%}")

    ledger = load_ledger(LEDGER_PATH)
    if not ledger.empty:
        import pandas as pd
        recent = ledger[ledger["date"] >= ledger["date"].max() - pd.Timedelta(days=7)]
        print(f"\nTrades in trailing window: {len(recent)} (hold/no-signal days are not logged as trades)")


if __name__ == "__main__":
    main()
