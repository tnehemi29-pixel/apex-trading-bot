import tempfile
from pathlib import Path

from apex.execution.broker.base import AccountInfo, Position
from apex.execution.portfolio_export import build_daily_export
from apex.execution.prospective_ledger import append_equity_snapshot, append_trade
from apex.execution.prospective_report import TickerOutcome
from apex.execution.signal_to_order import ExecutionDecision


def _decision(ticker="SPY", regime="Bull / Low Vol", gated_flat=False, action="buy", order_id="o1", expected_return=0.002, confidence=0.1):
    return ExecutionDecision(
        timestamp="2026-08-10", ticker=ticker, close_price=500.0, regime=regime, gated_flat=gated_flat,
        expected_return=expected_return, confidence=confidence, forecast_vol=0.12, target_position_frac=0.3,
        account_equity=100_000.0, target_qty=60, current_qty=0, delta_qty=60,
        action=action, dry_run=False, order_id=order_id, blocked_duplicate_order=False,
    )


def _account(equity=101_000.0, cash=50_000.0):
    return AccountInfo(equity=equity, cash=cash, buying_power=equity * 4, is_paper=True)


def _ledger_row(ticker="SPY", action="buy", date="2026-08-10"):
    return {
        "date": date, "ticker": ticker, "strategy_version": "APEX-V1",
        "git_commit": "abc123", "regime": "Bull / Low Vol", "signal_expected_return": 0.002,
        "signal_confidence": 0.1, "action": action, "target_qty": 60, "prior_qty": 0,
        "delta_qty": 60, "execution_price": 500.0, "order_id": "o1",
        "transaction_cost_bps": 5.0, "dry_run": False, "notes": "",
    }


def test_build_export_has_all_top_level_fields():
    with tempfile.TemporaryDirectory() as d:
        ledger_path = Path(d) / "ledger.csv"
        equity_path = Path(d) / "equity_curve.csv"
        append_equity_snapshot(equity_path, {"date": "2026-08-10", "run_at": "t1", "equity": 100_000.0, "cash": 100_000.0, "git_commit": "a", "strategy_version": "APEX-V1"})
        append_trade(ledger_path, _ledger_row())

        outcomes = {"SPY": TickerOutcome(decision=_decision(), benchmark_return=0.01)}
        positions = [Position(symbol="SPY", qty=60, avg_entry_price=500.0, market_value=30_600.0, unrealized_pl=600.0)]

        payload = build_daily_export(
            outcomes=outcomes, account=_account(), positions=positions,
            ledger_path=ledger_path, equity_curve_path=equity_path,
            git_commit="abc123", run_date="2026-08-10", run_at="2026-08-10T14:00:00+00:00",
            strategy_version="APEX-V1", data_provider=None,
        )

        for key in ["timestamp", "strategy_version", "portfolio", "benchmark", "positions", "trades", "signals", "risk", "options", "research_notes", "system_status"]:
            assert key in payload

        assert payload["options"] == []  # APEX does not trade options
        assert payload["portfolio"]["total_value"] == 101_000.0
        assert payload["portfolio"]["cash"] == 50_000.0
        assert payload["portfolio"]["invested_value"] == 51_000.0


def test_build_export_position_fields_and_weight():
    with tempfile.TemporaryDirectory() as d:
        ledger_path = Path(d) / "ledger.csv"
        equity_path = Path(d) / "equity_curve.csv"
        append_equity_snapshot(equity_path, {"date": "2026-08-10", "run_at": "t1", "equity": 100_000.0, "cash": 100_000.0, "git_commit": "a", "strategy_version": "APEX-V1"})

        outcomes = {"SPY": TickerOutcome(decision=_decision(), benchmark_return=0.01)}
        positions = [Position(symbol="SPY", qty=60, avg_entry_price=500.0, market_value=30_000.0, unrealized_pl=0.0)]

        payload = build_daily_export(
            outcomes=outcomes, account=_account(equity=100_000.0, cash=70_000.0), positions=positions,
            ledger_path=ledger_path, equity_curve_path=equity_path,
            git_commit="abc123", run_date="2026-08-10", run_at="2026-08-10T14:00:00+00:00",
            strategy_version="APEX-V1", data_provider=None,
        )

        pos = payload["positions"][0]
        assert pos["ticker"] == "SPY"
        assert pos["asset_class"] == "us_equity_etf"
        assert pos["weight"] == 0.3
        assert pos["signal"] == 0.002
        assert pos["regime"] == "Bull / Low Vol"


def test_build_export_trades_come_from_todays_ledger_rows_only():
    with tempfile.TemporaryDirectory() as d:
        ledger_path = Path(d) / "ledger.csv"
        equity_path = Path(d) / "equity_curve.csv"
        append_equity_snapshot(equity_path, {"date": "2026-08-09", "run_at": "t0", "equity": 100_000.0, "cash": 100_000.0, "git_commit": "a", "strategy_version": "APEX-V1"})
        append_trade(ledger_path, _ledger_row(ticker="SPY", date="2026-08-09"))  # yesterday
        append_trade(ledger_path, _ledger_row(ticker="IWM", date="2026-08-10"))  # today

        outcomes = {
            "SPY": TickerOutcome(decision=_decision(ticker="SPY", order_id=None, action="hold"), benchmark_return=0.0),
            "IWM": TickerOutcome(decision=_decision(ticker="IWM"), benchmark_return=0.0),
        }
        positions = [Position(symbol="IWM", qty=60, avg_entry_price=500.0, market_value=30_000.0, unrealized_pl=0.0)]

        payload = build_daily_export(
            outcomes=outcomes, account=_account(), positions=positions,
            ledger_path=ledger_path, equity_curve_path=equity_path,
            git_commit="abc123", run_date="2026-08-10", run_at="2026-08-10T14:00:00+00:00",
            strategy_version="APEX-V1", data_provider=None,
        )

        assert len(payload["trades"]) == 1
        assert payload["trades"][0]["ticker"] == "IWM"
        assert payload["trades"][0]["fees"] == 60 * 500.0 * 5.0 / 10_000
        assert payload["trades"][0]["slippage"] is None  # not tracked -- must not be fabricated
        assert payload["trades"][0]["realized_pnl"] is None  # not tracked -- must not be fabricated


def test_build_export_signals_include_all_tickers_including_errors():
    with tempfile.TemporaryDirectory() as d:
        ledger_path = Path(d) / "ledger.csv"
        equity_path = Path(d) / "equity_curve.csv"

        outcomes = {
            "SPY": TickerOutcome(decision=_decision(ticker="SPY"), benchmark_return=0.01),
            "TLT": TickerOutcome(decision=None, benchmark_return=None, error="data fetch failed"),
        }
        payload = build_daily_export(
            outcomes=outcomes, account=_account(), positions=[],
            ledger_path=ledger_path, equity_curve_path=equity_path,
            git_commit="abc123", run_date="2026-08-10", run_at="2026-08-10T14:00:00+00:00",
            strategy_version="APEX-V1", data_provider=None,
        )

        tickers = {s["ticker"] for s in payload["signals"]}
        assert tickers == {"SPY", "TLT"}
        tlt_signal = next(s for s in payload["signals"] if s["ticker"] == "TLT")
        assert tlt_signal["error"] == "data fetch failed"
        assert tlt_signal["signal"] is None


def test_build_export_no_data_provider_leaves_spy_value_null_not_fabricated():
    with tempfile.TemporaryDirectory() as d:
        ledger_path = Path(d) / "ledger.csv"
        equity_path = Path(d) / "equity_curve.csv"
        append_equity_snapshot(equity_path, {"date": "2026-08-10", "run_at": "t1", "equity": 100_000.0, "cash": 100_000.0, "git_commit": "a", "strategy_version": "APEX-V1"})

        outcomes = {"SPY": TickerOutcome(decision=_decision(), benchmark_return=0.015)}
        payload = build_daily_export(
            outcomes=outcomes, account=_account(), positions=[],
            ledger_path=ledger_path, equity_curve_path=equity_path,
            git_commit="abc123", run_date="2026-08-10", run_at="2026-08-10T14:00:00+00:00",
            strategy_version="APEX-V1", data_provider=None,
        )
        assert payload["benchmark"]["spy_value"] is None
        assert payload["benchmark"]["spy_return"] == 0.015


def test_build_export_no_secrets_anywhere_in_payload():
    with tempfile.TemporaryDirectory() as d:
        ledger_path = Path(d) / "ledger.csv"
        equity_path = Path(d) / "equity_curve.csv"
        payload = build_daily_export(
            outcomes={}, account=_account(), positions=[],
            ledger_path=ledger_path, equity_curve_path=equity_path,
            git_commit="abc123", run_date="2026-08-10", run_at="2026-08-10T14:00:00+00:00",
            strategy_version="APEX-V1", data_provider=None,
        )
        import json
        serialized = json.dumps(payload, default=str).lower()
        for marker in ("api_key", "secret", "password", "alpaca_api"):
            assert marker not in serialized
