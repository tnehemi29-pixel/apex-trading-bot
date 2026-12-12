import tempfile
from pathlib import Path

from apex.execution.prospective_ledger import append_equity_snapshot, append_trade, load_equity_curve, load_ledger


def _row(ticker="SPY", action="buy"):
    return {
        "date": "2026-08-10", "ticker": ticker, "strategy_version": "APEX-V1",
        "git_commit": "abc123", "regime": "Bull / Low Vol", "signal_expected_return": 0.002,
        "signal_confidence": 0.1, "action": action, "target_qty": 10, "prior_qty": 0,
        "delta_qty": 10, "execution_price": 500.0, "order_id": "o1",
        "transaction_cost_bps": 5.0, "dry_run": False, "notes": "",
    }


def test_append_trade_creates_file_with_unique_id():
    with tempfile.TemporaryDirectory() as d:
        path = Path(d) / "ledger.csv"
        trade_id = append_trade(path, _row())
        assert path.exists()
        df = load_ledger(path)
        assert len(df) == 1
        assert df.iloc[0]["trade_id"] == trade_id
        assert df.iloc[0]["ticker"] == "SPY"


def test_append_trade_never_overwrites_prior_rows():
    with tempfile.TemporaryDirectory() as d:
        path = Path(d) / "ledger.csv"
        id1 = append_trade(path, _row(ticker="SPY"))
        id2 = append_trade(path, _row(ticker="IWM"))
        df = load_ledger(path)
        assert len(df) == 2
        assert set(df["trade_id"]) == {id1, id2}
        assert list(df["ticker"]) == ["SPY", "IWM"]


def test_trade_ids_are_unique_across_many_appends():
    with tempfile.TemporaryDirectory() as d:
        path = Path(d) / "ledger.csv"
        ids = [append_trade(path, _row()) for _ in range(20)]
        assert len(set(ids)) == 20  # all unique


def test_correction_creates_new_row_referencing_original():
    with tempfile.TemporaryDirectory() as d:
        path = Path(d) / "ledger.csv"
        original_id = append_trade(path, _row())
        correction_id = append_trade(path, _row(action="correction"), correction_of=original_id)
        df = load_ledger(path)
        assert len(df) == 2  # original preserved, not overwritten
        correction_row = df[df["trade_id"] == correction_id].iloc[0]
        assert correction_row["correction_of"] == original_id
        original_row = df[df["trade_id"] == original_id].iloc[0]
        assert original_row["action"] == "buy"  # unchanged


def test_load_ledger_missing_file_returns_empty_frame():
    df = load_ledger(Path("/nonexistent/ledger.csv"))
    assert df.empty


def test_equity_snapshot_appends_and_accumulates():
    with tempfile.TemporaryDirectory() as d:
        path = Path(d) / "equity_curve.csv"
        append_equity_snapshot(path, {"date": "2026-08-10", "run_at": "t1", "equity": 100000.0, "cash": 100000.0, "git_commit": "a", "strategy_version": "APEX-V1"})
        append_equity_snapshot(path, {"date": "2026-08-11", "run_at": "t2", "equity": 100500.0, "cash": 65000.0, "git_commit": "a", "strategy_version": "APEX-V1"})
        df = load_equity_curve(path)
        assert len(df) == 2
        assert list(df["equity"]) == [100000.0, 100500.0]


def test_load_equity_curve_missing_file_returns_empty_frame():
    df = load_equity_curve(Path("/nonexistent/equity_curve.csv"))
    assert df.empty
