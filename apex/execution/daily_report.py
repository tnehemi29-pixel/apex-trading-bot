"""Persistent daily log + report generator for the autonomous paper-trading
job. Every run appends one row to a local CSV (the actual "experiment
registry" / audit trail for live paper decisions) and produces a markdown
report from real data -- returns/win-rate that need history are reported as
"insufficient history" rather than fabricated when there isn't enough yet.
"""

import csv
from dataclasses import asdict
from pathlib import Path

import pandas as pd

from .broker.base import AccountInfo, Position
from .signal_to_order import ExecutionDecision

LOG_COLUMNS = [
    "run_at", "timestamp", "ticker", "close_price", "regime", "gated_flat",
    "expected_return", "confidence", "forecast_vol", "target_position_frac",
    "account_equity", "cash", "target_qty", "current_qty", "delta_qty",
    "action", "order_id", "dry_run",
]


def append_log_row(log_path: Path, decision: ExecutionDecision, account: AccountInfo, run_at: str) -> None:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    is_new = not log_path.exists()
    with open(log_path, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=LOG_COLUMNS)
        if is_new:
            writer.writeheader()
        # `account` reflects state as of THIS call (post-decision, possibly
        # post-fill); it must win over decision.account_equity, which was
        # only a snapshot taken before the order was placed.
        row = {"run_at": run_at, **asdict(decision), "cash": account.cash, "account_equity": account.equity}
        writer.writerow({k: row.get(k, "") for k in LOG_COLUMNS})


def load_log(log_path: Path) -> pd.DataFrame:
    if not log_path.exists():
        return pd.DataFrame(columns=LOG_COLUMNS)
    return pd.read_csv(log_path, parse_dates=["run_at"])


def _period_return(log_df: pd.DataFrame, days: int) -> float | None:
    if log_df.empty:
        return None
    cutoff = log_df["run_at"].max() - pd.Timedelta(days=days)
    window = log_df[log_df["run_at"] >= cutoff]
    if len(window) < 2:
        return None
    start_equity = window.iloc[0]["account_equity"]
    end_equity = window.iloc[-1]["account_equity"]
    if start_equity <= 0:
        return None
    return float(end_equity / start_equity - 1)


def _fmt_pct(x: float | None) -> str:
    return "insufficient history" if x is None else f"{x:+.2%}"


def generate_report_text(
    decision: ExecutionDecision,
    account: AccountInfo,
    positions: list[Position],
    log_df: pd.DataFrame,
) -> str:
    daily_ret = _period_return(log_df, 1)
    weekly_ret = _period_return(log_df, 7)
    monthly_ret = _period_return(log_df, 30)

    first_equity = log_df.iloc[0]["account_equity"] if not log_df.empty else account.equity
    total_ret = (account.equity / first_equity - 1) if first_equity > 0 else None

    completed = log_df[log_df["action"] != "hold"] if not log_df.empty else log_df
    n_trades = len(completed)

    lines = [
        f"# Daily Report - {decision.ticker} - {decision.timestamp}",
        "",
        "## Performance",
        f"- Portfolio value: ${account.equity:,.2f}",
        f"- Cash: ${account.cash:,.2f}",
        f"- Daily return: {_fmt_pct(daily_ret)}",
        f"- Weekly return: {_fmt_pct(weekly_ret)}",
        f"- Monthly return: {_fmt_pct(monthly_ret)}",
        f"- Total return since tracking began: {_fmt_pct(total_ret)}",
        "",
        "## Today's Decision",
        f"- Regime: {decision.regime} (gated flat: {decision.gated_flat})",
        f"- Expected return: {decision.expected_return:.4%}",
        f"- Confidence: {decision.confidence:.3f}",
        f"- Forecast volatility (annualized): {decision.forecast_vol:.2%}",
        f"- Target position: {decision.target_position_frac:.2%} of equity",
        f"- Action: {decision.action.upper()}"
        + (f" ({decision.delta_qty:+d} shares, order {decision.order_id})" if decision.order_id else "")
        + (" (blocked: duplicate order already pending)" if decision.blocked_duplicate_order else ""),
        "",
        "## Portfolio",
        f"- Open positions: {len(positions)}",
    ]
    for p in positions:
        lines.append(f"  - {p.symbol}: {p.qty} shares, unrealized P&L ${p.unrealized_pl:,.2f}")

    lines += [
        "",
        "## Trade History (this tracking log)",
        f"- Non-hold decisions recorded: {n_trades}",
        "",
        "## Notes",
        "- Signal: momentum + mean-reversion ensemble, 5-day horizon, Bull-regime gated"
        " (only signal family with validated evidence -- see research checkpoints).",
        "- This report reflects the PAPER trading account only. No real capital is involved.",
    ]
    return "\n".join(lines)
