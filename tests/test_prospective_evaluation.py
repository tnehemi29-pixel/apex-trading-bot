import tempfile
from pathlib import Path

from apex.execution.prospective_evaluation import (
    MILESTONES,
    evaluate_period,
    milestone_status,
    trading_days_observed,
)
from apex.execution.prospective_ledger import append_equity_snapshot


def _write_curve(path, equities):
    for i, eq in enumerate(equities):
        append_equity_snapshot(path, {
            "date": f"2026-01-{i+1:02d}", "run_at": f"t{i}", "equity": eq, "cash": eq * 0.5,
            "git_commit": "abc", "strategy_version": "APEX-V1",
        })


def test_trading_days_observed_empty():
    assert trading_days_observed(Path("/nonexistent/curve.csv")) == 0


def test_trading_days_observed_counts_unique_dates():
    with tempfile.TemporaryDirectory() as d:
        path = Path(d) / "curve.csv"
        _write_curve(path, [100000, 100100, 100050])
        assert trading_days_observed(path) == 3


def test_evaluate_period_insufficient_data():
    with tempfile.TemporaryDirectory() as d:
        path = Path(d) / "curve.csv"
        _write_curve(path, [100000, 100100])
        result = evaluate_period(path, min_days=30)
        assert result.sufficient is False
        assert result.n_days == 2
        assert result.total_return is None


def test_evaluate_period_computes_real_stats_when_sufficient():
    with tempfile.TemporaryDirectory() as d:
        path = Path(d) / "curve.csv"
        equities = [100000 * (1.001 ** i) for i in range(35)]  # steady small uptrend
        _write_curve(path, equities)
        result = evaluate_period(path, min_days=30)
        assert result.sufficient is True
        assert result.n_days == 35
        assert result.total_return > 0
        assert result.start_equity == equities[0]
        assert result.end_equity == equities[-1]


def test_evaluate_period_window_uses_only_trailing_days():
    with tempfile.TemporaryDirectory() as d:
        path = Path(d) / "curve.csv"
        # first half flat, second half rising -- a 5-day window should only see the rise
        equities = [100000] * 10 + [100000 * (1.01 ** i) for i in range(1, 6)]
        _write_curve(path, equities)
        result = evaluate_period(path, min_days=5, window_days=5)
        assert result.sufficient is True
        assert result.total_return > 0.03  # captures the rising tail, not the flat start


def test_milestone_status_reports_progress_honestly():
    with tempfile.TemporaryDirectory() as d:
        path = Path(d) / "curve.csv"
        _write_curve(path, [100000] * 10)
        status = milestone_status(path)
        assert status[30] == "NOT YET REACHED (10 of 30 trading days observed)"
        assert all(m in status for m in MILESTONES)


def test_milestone_status_reached_when_enough_days():
    with tempfile.TemporaryDirectory() as d:
        path = Path(d) / "curve.csv"
        _write_curve(path, [100000] * 35)
        status = milestone_status(path)
        assert status[30] == "REACHED"
        assert "NOT YET REACHED" in status[60]
