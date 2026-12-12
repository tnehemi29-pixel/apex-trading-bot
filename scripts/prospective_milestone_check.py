"""Check progress toward the pre-registered 30/60/90/180/252-trading-day
evaluation milestones. Run any time -- prints honest progress, never
fabricates an evaluation before enough real data exists.
"""

import sys
from pathlib import Path

APEX_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(APEX_ROOT))

from apex.execution.prospective_evaluation import evaluate_period, milestone_status

EQUITY_CURVE_PATH = APEX_ROOT / "data" / "prospective" / "equity_curve.csv"


def main():
    print("=== APEX-V1 Milestone Status ===\n")
    status = milestone_status(EQUITY_CURVE_PATH)
    for milestone, state in status.items():
        print(f"  {milestone} trading days: {state}")

    print("\n=== Since-Inception Snapshot (informational, not a formal milestone) ===")
    result = evaluate_period(EQUITY_CURVE_PATH, min_days=1)
    if not result.sufficient:
        print("  No data yet.")
    else:
        print(f"  n_days={result.n_days}  total_return={result.total_return:.4%}  "
              f"start_equity=${result.start_equity:,.2f}  end_equity=${result.end_equity:,.2f}")
        if result.n_days < 30:
            print("  NOTE: fewer than 30 days of data -- Sharpe/drawdown are not statistically meaningful yet,")
            print("  shown only as a raw observation, not evidence.")
        else:
            print(f"  sharpe={result.sharpe:.4f}  max_dd={result.max_dd:.4%}  win_rate={result.win_rate:.2%}")


if __name__ == "__main__":
    main()
