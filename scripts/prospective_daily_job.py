"""APEX-V1 prospective multi-asset daily paper-trading job. Frozen strategy
per research/prospective_v1_spec.md -- meant to be invoked once per trading
day by a scheduler, unattended. PAPER ACCOUNT ONLY. Universe and rules are
fixed; nothing here changes based on observed performance (see Section 2/22
of the spec's originating request).
"""

import json
import subprocess
import sys
from datetime import datetime, timezone
from functools import partial
from pathlib import Path

APEX_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(APEX_ROOT))

import pandas as pd
from dotenv import load_dotenv

from apex.data.loader import load_ohlcv
from apex.data.providers.yfinance_provider import YFinanceProvider
from apex.ensemble.aggregation import EnsembleModel
from apex.execution.anomaly_check import detect_equity_anomaly
from apex.execution.base44_payload_mapper import map_export_to_base44
from apex.execution.base44_webhook import Base44ConfigError, send_portfolio_update
from apex.execution.broker.alpaca_paper import AlpacaConfigError, AlpacaPaperBroker
from apex.execution.email_report import EmailConfigError, send_email
from apex.execution.portfolio_export import build_daily_export
from apex.execution.portfolio_export_validation import validate_export
from apex.execution.prospective_ledger import append_equity_snapshot, append_trade
from apex.execution.prospective_report import TickerOutcome, generate_daily_report_text, generate_dashboard_text
from apex.execution.signal_to_order import run_signal_to_order
from apex.models.mean_reversion import MeanReversionModel
from apex.models.momentum import MomentumModel
from apex.portfolio.sizing import volatility_target_sizing

load_dotenv(APEX_ROOT / ".env")

STRATEGY_VERSION = "APEX-V1"
UNIVERSE = ["VEA", "XLF", "SPY", "IWM", "TLT", "IEF", "SHY", "AGG"]
QUALIFYING_REGIMES = {"Bull / Low Vol"}  # V1's uniform rule -- see prospective_v1_spec.md
SIZING_FN = partial(volatility_target_sizing, target_annual_vol=0.05, max_leverage=0.5, min_confidence=0.05)
COST_BPS = 5.0

LEDGER_PATH = APEX_ROOT / "data" / "prospective" / "trade_ledger.csv"
EQUITY_CURVE_PATH = APEX_ROOT / "data" / "prospective" / "equity_curve.csv"
REPORTS_DIR = APEX_ROOT / "reports" / "prospective"
DASHBOARD_PATH = REPORTS_DIR / "dashboard.md"
DAILY_LOG_PATH = APEX_ROOT / "research" / "prospective_daily_log.md"
EXPORT_PATH = APEX_ROOT / "exports" / "daily_portfolio.json"


def model_factory():
    return EnsembleModel([MomentumModel(lookback=20, horizon=5), MeanReversionModel(window=20, horizon=5)])


def get_git_commit() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=APEX_ROOT, text=True).strip()
    except Exception:
        return "UNKNOWN"


def get_benchmark_return(ticker: str) -> float | None:
    try:
        start = (pd.Timestamp.today() - pd.DateOffset(days=15)).strftime("%Y-%m-%d")
        end = pd.Timestamp.today().strftime("%Y-%m-%d")
        df, _ = load_ohlcv(YFinanceProvider(), ticker, start, end)
        return float(df["close"].pct_change().iloc[-1])
    except Exception:
        return None


def main():
    run_at = datetime.now(timezone.utc).isoformat()
    run_date = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    git_commit = get_git_commit()

    try:
        broker = AlpacaPaperBroker()
    except AlpacaConfigError as exc:
        print(f"STARTUP FAILED: {exc}")
        sys.exit(1)

    account = broker.account()
    if not account.is_paper:
        print("STARTUP FAILED: broker did not report a paper account. Refusing to proceed.")
        sys.exit(1)
    print(f"Verified paper account. Equity: ${account.equity:,.2f}")

    outcomes: dict[str, TickerOutcome] = {}
    for ticker in UNIVERSE:
        try:
            decision = run_signal_to_order(
                ticker, broker, YFinanceProvider(), model_factory,
                sizing_fn=SIZING_FN, gate_by_regime=True, qualifying_regimes=QUALIFYING_REGIMES,
                min_trade_dollars=100.0, dry_run=False,
            )
            benchmark_return = get_benchmark_return(ticker)
            outcomes[ticker] = TickerOutcome(decision=decision, benchmark_return=benchmark_return)
            print(f"{ticker}: {decision.action.upper()} (regime={decision.regime}, gated_flat={decision.gated_flat})")

            if decision.order_id or decision.action != "hold":
                append_trade(LEDGER_PATH, {
                    "date": run_date, "ticker": ticker, "strategy_version": STRATEGY_VERSION,
                    "git_commit": git_commit, "regime": decision.regime or "",
                    "signal_expected_return": decision.expected_return, "signal_confidence": decision.confidence,
                    "action": decision.action, "target_qty": decision.target_qty, "prior_qty": decision.current_qty,
                    "delta_qty": decision.delta_qty, "execution_price": decision.close_price,
                    "order_id": decision.order_id or "", "transaction_cost_bps": COST_BPS,
                    "dry_run": decision.dry_run, "notes": "blocked_duplicate" if decision.blocked_duplicate_order else "",
                })
        except Exception as exc:
            print(f"{ticker}: SYSTEM ERROR: {type(exc).__name__}: {exc}")
            outcomes[ticker] = TickerOutcome(decision=None, benchmark_return=None, error=f"{type(exc).__name__}: {exc}")

    post_account = broker.account()
    positions = broker.positions()

    append_equity_snapshot(EQUITY_CURVE_PATH, {
        "date": run_date, "run_at": run_at, "equity": post_account.equity, "cash": post_account.cash,
        "git_commit": git_commit, "strategy_version": STRATEGY_VERSION,
    })

    # Built early (right after the equity snapshot) so the anomaly check
    # below can inform the report and email too, not just the export file.
    # Wrapped defensively -- if this fails, fall back to no anomaly info
    # rather than losing the report/email/log that follow.
    export_payload = None
    anomaly = None
    try:
        export_payload = build_daily_export(
            outcomes=outcomes, account=post_account, positions=positions,
            ledger_path=LEDGER_PATH, equity_curve_path=EQUITY_CURVE_PATH,
            git_commit=git_commit, run_date=run_date, run_at=run_at,
            strategy_version=STRATEGY_VERSION, data_provider=YFinanceProvider(),
        )
        anomaly = detect_equity_anomaly(export_payload)
        if anomaly:
            print(f"WARNING: {anomaly}")
            export_payload["system_status"]["anomaly_warning"] = anomaly
    except Exception as exc:
        print(f"Portfolio export build failed before anomaly check could run: {type(exc).__name__}: {exc}")

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    report_text = generate_daily_report_text(outcomes, post_account.equity, git_commit, run_date)
    if anomaly:
        report_text = f"**{anomaly}**\n\n" + report_text
    (REPORTS_DIR / f"{run_date}.md").write_text(report_text, encoding="utf-8")
    print(f"Report written: {REPORTS_DIR / f'{run_date}.md'}")

    dashboard_text = generate_dashboard_text(outcomes, post_account.equity, post_account.cash, positions, git_commit, run_date)
    DASHBOARD_PATH.write_text(dashboard_text, encoding="utf-8")
    print(f"Dashboard updated: {DASHBOARD_PATH}")

    n_errors = sum(1 for o in outcomes.values() if o.error)
    n_trades = sum(1 for o in outcomes.values() if not o.error and o.decision.order_id)
    log_entry = (
        f"\n## {run_date}\n\n"
        f"- Run at: {run_at}\n"
        f"- Git commit: {git_commit}\n"
        f"- Account equity: ${post_account.equity:,.2f}\n"
        f"- Trades executed: {n_trades}\n"
        f"- System errors: {n_errors}\n"
        + (f"- {anomaly}\n" if anomaly else "")
        + f"- Full report: reports/prospective/{run_date}.md\n"
    )
    with open(DAILY_LOG_PATH, "a", encoding="utf-8", newline="\n") as f:
        f.write(log_entry)
    print(f"Daily log appended: {DAILY_LOG_PATH}")

    try:
        subject_prefix = "[ANOMALY] " if anomaly else ""
        send_email(
            subject=f"{subject_prefix}APEX-V1 Daily Report {run_date} ({n_trades} trades, {n_errors} errors)",
            body=report_text,
        )
        print("Email sent.")
    except EmailConfigError as exc:
        print(f"EMAIL NOT SENT (config error): {exc}")
    except Exception as exc:
        print(f"EMAIL NOT SENT (send failed): {type(exc).__name__}: {exc}")

    # Portfolio data export (for the external Base44 tracking site). Purely
    # additive and read-only w.r.t. strategy state -- built from data already
    # computed above. Never blocks or alters anything preceding it, and never
    # publishes a payload that fails validation.
    try:
        if export_payload is None:
            raise RuntimeError("export payload was not built (see earlier error)")
        validation = validate_export(export_payload)
        for w in validation.warnings:
            print(f"EXPORT WARNING: {w}")
        if validation.valid:
            EXPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
            EXPORT_PATH.write_text(json.dumps(export_payload, indent=2, default=str), encoding="utf-8")
            print(f"Portfolio export published: {EXPORT_PATH}")

            # Push the same validated payload to Base44. Own try/except so a
            # sync failure (or missing config) never affects the local export
            # file already written above, or anything preceding it. Never
            # logs the webhook secret or auth headers.
            try:
                base44_payload = map_export_to_base44(export_payload)
                response = send_portfolio_update(base44_payload)
                if 200 <= response.status_code < 300:
                    print(f"Base44 sync: HTTP {response.status_code} (sent)")
                else:
                    print(f"Base44 sync FAILED: HTTP {response.status_code}")
            except Base44ConfigError as exc:
                print(f"Base44 sync NOT SENT (not configured): {exc}")
            except Exception as exc:
                print(f"Base44 sync NOT SENT (send failed): {type(exc).__name__}: {exc}")
        else:
            for e in validation.errors:
                print(f"EXPORT VALIDATION ERROR: {e}")
            print("Portfolio export NOT published (validation failed) -- prior day's file, if any, left untouched.")
    except Exception as exc:
        print(f"Portfolio export NOT published (build failed): {type(exc).__name__}: {exc}")


if __name__ == "__main__":
    main()
