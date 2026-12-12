from apex.execution.broker.base import Position
from apex.execution.prospective_report import TickerOutcome, generate_daily_report_text, generate_dashboard_text
from apex.execution.signal_to_order import ExecutionDecision


def _decision(ticker="SPY", regime="Bull / Low Vol", gated_flat=False, action="buy", order_id="o1", blocked=False):
    return ExecutionDecision(
        timestamp="2026-08-10", ticker=ticker, close_price=500.0, regime=regime, gated_flat=gated_flat,
        expected_return=0.002, confidence=0.1, forecast_vol=0.12, target_position_frac=0.3,
        account_equity=100_000.0, target_qty=60, current_qty=0, delta_qty=60,
        action=action, dry_run=False, order_id=order_id, blocked_duplicate_order=blocked,
    )


def test_daily_report_includes_all_tickers():
    outcomes = {
        "SPY": TickerOutcome(decision=_decision("SPY"), benchmark_return=0.01),
        "IWM": TickerOutcome(decision=_decision("IWM", action="hold", order_id=None), benchmark_return=-0.005),
    }
    report = generate_daily_report_text(outcomes, account_equity=100_000.0, git_commit="abc123", run_date="2026-08-10")
    assert "SPY" in report
    assert "IWM" in report
    assert "abc123" in report
    assert "PAPER TRADING" in report


def test_daily_report_lists_executed_trades():
    outcomes = {"SPY": TickerOutcome(decision=_decision("SPY", order_id="order-xyz"), benchmark_return=0.01)}
    report = generate_daily_report_text(outcomes, 100_000.0, "abc123", "2026-08-10")
    assert "order-xyz" in report


def test_daily_report_shows_system_error_without_fabricating_decision():
    outcomes = {"TLT": TickerOutcome(decision=None, benchmark_return=None, error="data fetch failed")}
    report = generate_daily_report_text(outcomes, 100_000.0, "abc123", "2026-08-10")
    assert "SYSTEM ERROR" in report
    assert "data fetch failed" in report


def test_daily_report_no_trades_says_none():
    outcomes = {"SPY": TickerOutcome(decision=_decision("SPY", action="hold", order_id=None), benchmark_return=0.0)}
    report = generate_daily_report_text(outcomes, 100_000.0, "abc123", "2026-08-10")
    assert "None." in report


def test_dashboard_shows_positions_and_regimes():
    outcomes = {
        "SPY": TickerOutcome(decision=_decision("SPY", regime="Bull / Low Vol"), benchmark_return=0.01),
        "TLT": TickerOutcome(decision=_decision("TLT", regime="Bear / High Vol", gated_flat=True, action="hold", order_id=None), benchmark_return=-0.02),
    }
    positions = [Position(symbol="SPY", qty=60, avg_entry_price=495.0, market_value=30000.0, unrealized_pl=300.0)]
    dashboard = generate_dashboard_text(outcomes, 100_000.0, 70_000.0, positions, "abc123", "2026-08-10")
    assert "SPY: 60 shares" in dashboard
    assert "Bull / Low Vol" in dashboard
    assert "Bear / High Vol" in dashboard
    assert "PAPER TRADING" in dashboard


def test_dashboard_handles_errored_ticker():
    outcomes = {"AGG": TickerOutcome(decision=None, benchmark_return=None, error="timeout")}
    dashboard = generate_dashboard_text(outcomes, 100_000.0, 100_000.0, [], "abc123", "2026-08-10")
    assert "SYSTEM ERROR" in dashboard
    assert "timeout" in dashboard
