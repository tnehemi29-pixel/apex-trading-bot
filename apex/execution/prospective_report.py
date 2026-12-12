"""Report and dashboard generation for APEX-V1 prospective multi-asset
paper trading. Two distinct outputs:
  - daily report: appended history, one file per day (like the single-asset
    daily_report.py before it).
  - dashboard snapshot: current-state-only, overwritten each run (this is
    the one file in this module that is NOT append-only/immutable -- it's
    explicitly a "right now" view, distinct from the ledger and daily log).
"""

from dataclasses import dataclass

from apex.execution.signal_to_order import ExecutionDecision

STRATEGY_VERSION = "APEX-V1"


@dataclass
class TickerOutcome:
    decision: ExecutionDecision
    benchmark_return: float | None  # today's own buy-and-hold daily return, None if unavailable
    error: str | None = None  # if set, decision is meaningless for this ticker today


def generate_daily_report_text(outcomes: dict[str, TickerOutcome], account_equity: float, git_commit: str, run_date: str) -> str:
    lines = [
        f"# APEX-V1 Daily Report — {run_date}",
        "",
        "**PAPER TRADING — NOT REAL MONEY**",
        "",
        f"Strategy version: {STRATEGY_VERSION}  |  Git commit: {git_commit}",
        f"Account equity: ${account_equity:,.2f}",
        "",
        "## Per-Instrument Summary",
        "",
        "| Ticker | Regime | Signal | Confidence | Action | Target % | Benchmark Return | Status |",
        "|---|---|---:|---:|---|---:|---:|---|",
    ]
    for ticker, outcome in outcomes.items():
        if outcome.error:
            lines.append(f"| {ticker} | - | - | - | - | - | - | **SYSTEM ERROR: {outcome.error}** |")
            continue
        d = outcome.decision
        signal_str = f"{d.expected_return:.4%}" if d.expected_return == d.expected_return else "NO SIGNAL"
        bench_str = f"{outcome.benchmark_return:.4%}" if outcome.benchmark_return is not None else "n/a"
        status = "blocked (duplicate order)" if d.blocked_duplicate_order else ("gated flat" if d.gated_flat else "active")
        lines.append(
            f"| {ticker} | {d.regime or 'n/a'} | {signal_str} | {d.confidence:.3f} | {d.action.upper()} "
            f"| {d.target_position_frac:.2%} | {bench_str} | {status} |"
        )

    lines += ["", "## Trades Executed Today", ""]
    trades = [o for o in outcomes.values() if not o.error and o.decision.order_id]
    if not trades:
        lines.append("None.")
    else:
        for outcome in trades:
            d = outcome.decision
            lines.append(f"- {d.ticker}: {d.action.upper()} {abs(d.delta_qty)} shares, order {d.order_id}")

    lines += ["", "## No-Signal / Errors", ""]
    errored = [t for t, o in outcomes.items() if o.error]
    gated = [t for t, o in outcomes.items() if not o.error and o.decision.gated_flat]
    lines.append(f"System errors: {errored or 'none'}")
    lines.append(f"Gated flat (regime not qualifying): {gated or 'none'}")

    return "\n".join(lines)


def generate_dashboard_text(outcomes: dict[str, TickerOutcome], account_equity: float, cash: float, positions, git_commit: str, run_date: str) -> str:
    lines = [
        "# APEX-V1 Dashboard",
        "",
        "**PAPER TRADING — NOT REAL MONEY**",
        "",
        f"Last updated: {run_date}  |  Strategy version: {STRATEGY_VERSION}  |  Git commit: {git_commit}",
        "",
        f"Portfolio value: ${account_equity:,.2f}  |  Cash: ${cash:,.2f}",
        "",
        "## Current Positions",
    ]
    if not positions:
        lines.append("None.")
    else:
        for p in positions:
            lines.append(f"- {p.symbol}: {p.qty} shares, unrealized P&L ${p.unrealized_pl:,.2f}")

    lines += ["", "## Current Signals (regime, per instrument)", ""]
    for ticker, outcome in outcomes.items():
        if outcome.error:
            lines.append(f"- {ticker}: SYSTEM ERROR ({outcome.error})")
        else:
            d = outcome.decision
            lines.append(f"- {ticker}: {d.regime or 'n/a'} — {d.action.upper()}")

    lines += ["", "## Regime Distribution (today)", ""]
    regime_counts: dict[str, int] = {}
    for outcome in outcomes.values():
        if not outcome.error and outcome.decision.regime:
            regime_counts[outcome.decision.regime] = regime_counts.get(outcome.decision.regime, 0) + 1
    for regime, count in sorted(regime_counts.items()):
        lines.append(f"- {regime}: {count} instrument(s)")

    return "\n".join(lines)
