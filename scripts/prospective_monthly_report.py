"""Monthly APEX-V1 report (trailing ~21 trading days). Same INSUFFICIENT
DATA discipline as the weekly report -- no fabricated statistics.
"""

import sys
from pathlib import Path

APEX_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(APEX_ROOT))

from apex.execution.prospective_evaluation import evaluate_period, trading_days_observed
from apex.execution.prospective_ledger import load_ledger

EQUITY_CURVE_PATH = APEX_ROOT / "data" / "prospective" / "equity_curve.csv"
LEDGER_PATH = APEX_ROOT / "data" / "prospective" / "trade_ledger.csv"
MONTH_WINDOW = 21


def main():
    n_days = trading_days_observed(EQUITY_CURVE_PATH)
    print(f"=== APEX-V1 Monthly Report (n_days observed: {n_days}) ===\n")

    result = evaluate_period(EQUITY_CURVE_PATH, min_days=MONTH_WINDOW, window_days=MONTH_WINDOW)
    if not result.sufficient:
        print(f"INSUFFICIENT DATA: {n_days} of {MONTH_WINDOW} trading days needed for a monthly window.")
        return

    print(f"Monthly return: {result.total_return:.4%}")
    print(f"Sharpe (21-day window): {result.sharpe:.4f}")
    print(f"Max drawdown: {result.max_dd:.4%}")
    print(f"Win rate: {result.win_rate:.2%}")
    if n_days < 90:
        print("\nNOTE: fewer than 90 days of total history -- treat this as an early observation,")
        print("  not as evidence toward the pre-registered evaluation milestones.")

    ledger = load_ledger(LEDGER_PATH)
    if not ledger.empty:
        import pandas as pd
        recent = ledger[ledger["date"] >= ledger["date"].max() - pd.Timedelta(days=31)]
        print(f"\nTrades in trailing month: {len(recent)}")
        if "ticker" in recent.columns and len(recent):
            print("By ticker:")
            print(recent["ticker"].value_counts().to_string())


if __name__ == "__main__":
    main()
