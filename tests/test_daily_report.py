import tempfile
from pathlib import Path

import pandas as pd
import pytest

from apex.execution.broker.base import AccountInfo, Position
from apex.execution.daily_report import append_log_row, generate_report_text, load_log
from apex.execution.signal_to_order import ExecutionDecision


def _decision(action="buy", order_id="o1", timestamp="2025-01-02", blocked_duplicate_order=False):
    return ExecutionDecision(
        timestamp=timestamp, ticker="SPY", close_price=500.0, regime="Bull / Low Vol", gated_flat=False,
        expected_return=0.002, confidence=0.1, forecast_vol=0.12, target_position_frac=0.4,
        account_equity=100_000.0, target_qty=80, current_qty=0, delta_qty=80,
        action=action, dry_run=False, order_id=order_id, blocked_duplicate_order=blocked_duplicate_order,
    )


def _account(equity=100_000.0, cash=50_000.0):
    return AccountInfo(equity=equity, cash=cash, buying_power=equity * 2, is_paper=True)


def test_append_and_load_log_round_trip():
    with tempfile.TemporaryDirectory() as d:
        log_path = Path(d) / "log.csv"
        append_log_row(log_path, _decision(), _account(), run_at="2025-01-02T09:35:00")
        df = load_log(log_path)
        assert len(df) == 1
        assert df.iloc[0]["ticker"] == "SPY"
        assert df.iloc[0]["action"] == "buy"


def test_load_log_missing_file_returns_empty_frame():
    df = load_log(Path("/nonexistent/path/log.csv"))
    assert df.empty


def test_append_log_multiple_rows_accumulate():
    with tempfile.TemporaryDirectory() as d:
        log_path = Path(d) / "log.csv"
        append_log_row(log_path, _decision(order_id="o1"), _account(equity=100_000), run_at="2025-01-02T09:35:00")
        append_log_row(log_path, _decision(action="hold", order_id=None), _account(equity=101_000), run_at="2025-01-03T09:35:00")
        df = load_log(log_path)
        assert len(df) == 2
        assert list(df["account_equity"]) == [100_000.0, 101_000.0]


def test_generate_report_handles_no_history_gracefully():
    report = generate_report_text(_decision(), _account(), positions=[], log_df=pd.DataFrame(columns=[]))
    assert "insufficient history" in report
    assert "SPY" in report
    assert "Portfolio value: $100,000.00" in report


def test_generate_report_computes_daily_return_with_history():
    with tempfile.TemporaryDirectory() as d:
        log_path = Path(d) / "log.csv"
        append_log_row(log_path, _decision(), _account(equity=100_000), run_at="2025-01-01T09:35:00")
        append_log_row(log_path, _decision(), _account(equity=102_000), run_at="2025-01-02T09:35:00")
        log_df = load_log(log_path)

        report = generate_report_text(_decision(), _account(equity=102_000), positions=[], log_df=log_df)
        assert "+2.00%" in report  # (102000/100000 - 1)


def test_generate_report_notes_blocked_duplicate_order():
    decision = _decision(action="hold", order_id=None, blocked_duplicate_order=True)
    report = generate_report_text(decision, _account(), positions=[], log_df=pd.DataFrame(columns=[]))
    assert "blocked: duplicate order already pending" in report


def test_generate_report_lists_open_positions():
    positions = [Position(symbol="SPY", qty=10, avg_entry_price=490.0, market_value=5000.0, unrealized_pl=100.0)]
    report = generate_report_text(_decision(), _account(), positions, pd.DataFrame(columns=[]))
    assert "SPY: 10 shares" in report
    assert "$100.00" in report
