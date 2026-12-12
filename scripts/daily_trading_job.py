"""Autonomous daily paper-trading job -- meant to be invoked once per trading
day by a scheduler, unattended, no manual confirmation. PAPER ACCOUNT ONLY.

Startup verification (per the "Autonomous Paper Trading Mode" spec):
  - Confirms the broker is genuinely a paper account before doing anything
    else. AlpacaPaperBroker already hard-codes paper=True with no way to
    override it (see apex/execution/broker/alpaca_paper.py), so this is a
    defense-in-depth assertion, not the only thing standing between this
    script and a live order.

What this does NOT do (deferred, not silently dropped):
  - No live/web dashboard -- the report is a markdown file.
  - No AI-generated narrative -- that's better done by an actual Claude
    invocation (e.g. a scheduled agent run) reading this script's report,
    not faked by string templates pretending to be analysis.
  - No intraday position/exit management -- the validated signal is a daily
    decision, not an intraday one; there's nothing to manage between runs.
"""

import sys
from datetime import datetime, timezone
from pathlib import Path

APEX_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(APEX_ROOT))  # so this runs standalone under Task Scheduler, no PYTHONPATH needed

from dotenv import load_dotenv

from apex.data.providers.yfinance_provider import YFinanceProvider
from apex.ensemble.aggregation import EnsembleModel
from apex.execution.broker.alpaca_paper import AlpacaConfigError, AlpacaPaperBroker
from apex.execution.daily_report import append_log_row, generate_report_text, load_log
from apex.execution.email_report import EmailConfigError, send_email
from apex.execution.signal_to_order import run_signal_to_order
from apex.models.mean_reversion import MeanReversionModel
from apex.models.momentum import MomentumModel
from apex.portfolio.sizing import volatility_target_sizing
from functools import partial

load_dotenv(APEX_ROOT / ".env")

LOG_PATH = APEX_ROOT / "logs" / "paper_trading_log.csv"
REPORTS_DIR = APEX_ROOT / "reports"

TICKER = "SPY"
SIZING_FN = partial(volatility_target_sizing, target_annual_vol=0.05, max_leverage=0.5, min_confidence=0.05)


def model_factory():
    return EnsembleModel([MomentumModel(lookback=20, horizon=5), MeanReversionModel(window=20, horizon=5)])


def main():
    run_at = datetime.now(timezone.utc).isoformat()

    try:
        broker = AlpacaPaperBroker()
    except AlpacaConfigError as exc:
        print(f"STARTUP FAILED: {exc}")
        sys.exit(1)

    account = broker.account()
    if not account.is_paper:
        # Should be unreachable given AlpacaPaperBroker's hard-coded paper=True,
        # but this is exactly the kind of check that must never be silently skipped.
        print("STARTUP FAILED: broker did not report a paper account. Refusing to proceed.")
        sys.exit(1)
    print(f"Verified paper account. Equity: ${account.equity:,.2f}")

    decision = run_signal_to_order(
        TICKER, broker, YFinanceProvider(), model_factory,
        sizing_fn=SIZING_FN, gate_by_regime=True, min_trade_dollars=100.0,
        dry_run=False,  # autonomous: no confirmation, per the approved paper-only mode
    )
    print(f"Decision: {decision.action.upper()} (regime={decision.regime}, target={decision.target_position_frac:.2%})")
    if decision.order_id:
        print(f"Order submitted: {decision.order_id}")
    elif decision.blocked_duplicate_order:
        print("Held: an order for this ticker is already open/pending -- not submitting a duplicate.")

    post_account = broker.account()
    positions = broker.positions()

    append_log_row(LOG_PATH, decision, post_account, run_at)
    log_df = load_log(LOG_PATH)

    report_text = generate_report_text(decision, post_account, positions, log_df)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    report_path = REPORTS_DIR / f"{decision.timestamp[:10]}.md"
    report_path.write_text(report_text, encoding="utf-8")
    print(f"Report written: {report_path}")

    # Email failures must never take down the trading job itself -- the
    # decision is already made, submitted, and logged by this point. Surface
    # the failure loudly (non-zero exit) rather than silently swallowing it,
    # so a broken mail config doesn't go unnoticed for days.
    try:
        send_email(
            subject=f"APEX Daily Report {decision.timestamp[:10]} - {decision.action.upper()} {decision.ticker}",
            body=report_text,
        )
        print("Email sent.")
    except EmailConfigError as exc:
        print(f"EMAIL NOT SENT (config error): {exc}")
        sys.exit(2)
    except Exception as exc:
        print(f"EMAIL NOT SENT (send failed): {type(exc).__name__}: {exc}")
        sys.exit(2)


if __name__ == "__main__":
    main()
