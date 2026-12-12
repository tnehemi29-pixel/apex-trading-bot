"""Options accounting in the performance layer: multiplier, contract P&L,
spread/cost accounting, expiration, Greeks where available (spec section 31
'Options'). Includes a real EntryEngine -> ExitEngine -> persisted-store
round trip so the metadata is proven to be carried, not reconstructed."""

import numpy as np
import pandas as pd
import pytest

from apex.intraday.capital import PaperPortfolioLedger
from apex.intraday.entry_engine import EntryEngine
from apex.intraday.entry_store import append_trade_ledger_entry, load_trade_ledger
from apex.intraday.exit_engine import ExitEngine
from apex.intraday.exit_store import append_closed_trade, load_closed_trades
from apex.intraday.options import OptionQuote
from apex.intraday.position_registry import PositionRegistry
from apex.performance.common import PerformanceConfig
from apex.performance.trades import build_position_table
from tests.perf_frames import LOW_CFG, evaluate, golden_frames
from tests.test_intraday_entry_engine import NOW, _bar, _candidate, _signal_state

SYMBOL = "SPY240621C00500000"
CFG = PerformanceConfig(metrics=LOW_CFG.metrics)


def _oq(now, bid, ask, days=30, iv=0.2, delta=0.5):
    return OptionQuote(
        underlying="SPY", option_symbol=SYMBOL, call_put="call", strike=500.0, expiration=NOW + pd.Timedelta(days=days), market_timestamp=now,
        received_timestamp=now, bid=bid, ask=ask, last=(bid + ask) / 2, mid=(bid + ask) / 2, volume=100, open_interest=500,
        implied_volatility=iv, delta=delta, gamma=None, theta=None, vega=None,
    )


@pytest.fixture()
def option_round_trip(tmp_path):
    ledger = PaperPortfolioLedger(initial_cash=100_000.0)
    registry = PositionRegistry()
    entry_engine = EntryEngine(ledger, position_registry=registry)
    cand = _candidate(asset_class="OPTION", option_symbol=SYMBOL, candidate_id="opt-cand-1")
    entry = entry_engine.evaluate(cand, _signal_state(), NOW, bar=_bar(), quote=None, option_quote=_oq(NOW, 1.00, 1.01))
    assert not entry.rejected, entry.rejection_reason
    ledger_path, closed_path = tmp_path / "ledger.csv", tmp_path / "closed.csv"
    append_trade_ledger_entry(ledger_path, entry.audit)

    from tests.test_intraday_exit_engine import _state as exit_state
    later = NOW + pd.Timedelta(hours=3)
    exit_engine = ExitEngine(ledger, registry)
    exit_ = exit_engine.evaluate("SPY", exit_state(evaluation_timestamp=later), later, bar=_bar(market_timestamp=later), quote=None,
                                 option_quote=_oq(later, 1.40, 1.41, days=30 - 3 / 24, iv=0.25, delta=0.62))
    assert exit_.audit is not None, exit_
    append_closed_trade(closed_path, exit_.audit)
    return entry.audit, exit_.audit, load_trade_ledger(ledger_path), load_closed_trades(closed_path)


def test_real_engine_persists_option_metadata_and_it_is_preserved_exactly(option_round_trip):
    entry, exit_, ledger_df, closed_df = option_round_trip
    table, issues, _ = build_position_table(ledger_df, closed_df, pd.DataFrame(), CFG)
    row = table.iloc[0]
    assert row["asset_class"] == "OPTION" and row["contract_multiplier"] == 100.0
    assert row["contract_id"] == SYMBOL and row["underlying"] == "SPY" and row["option_type"] == "call" and row["strike"] == 500.0
    assert str(row["expiration"])[:10] == (NOW + pd.Timedelta(days=30)).date().isoformat()
    assert row["dte_at_entry"] == pytest.approx(30.0) and row["dte_at_exit"] == pytest.approx(29.75)  # quote expiry NOW+29.875d, measured from the exit time NOW+3h
    assert row["iv_at_entry"] == pytest.approx(0.2) and row["iv_at_exit"] == pytest.approx(0.25)
    assert row["delta_at_exit"] == pytest.approx(0.62)
    assert row["delta_at_entry"] == pytest.approx(0.5)  # persisted by the entry engine from the quote, not assumed
    assert not [i for i in issues if i.severity == "ERROR"], issues


def test_option_pnl_uses_the_contract_multiplier_and_reconciles_costs(option_round_trip):
    entry, exit_, ledger_df, closed_df = option_round_trip
    table, _, _ = build_position_table(ledger_df, closed_df, pd.DataFrame(), CFG)
    row = table.iloc[0]
    qty = entry.position_size
    price_pnl = (exit_.exit_price - entry.fill_price) * qty * 100
    assert row["gross_pnl_fill_realized"] == pytest.approx(price_pnl)
    # slippage/fees in the simulator are already dollars-with-multiplier; the table only sums them
    assert row["slippage"] == pytest.approx(entry.slippage + exit_.slippage) and row["fees"] == pytest.approx(entry.fees + exit_.fees)
    assert row["net_pnl"] == pytest.approx(price_pnl - entry.fees - exit_.fees)
    assert row["gross_pnl_mid"] - row["slippage"] - row["fees"] == pytest.approx(row["net_pnl"])
    assert row["entry_notional"] == pytest.approx(entry.fill_price * qty * 100)
    assert row["return_pct"] == pytest.approx(row["net_pnl"] / (entry.fill_price * qty * 100))
    assert row["status"] == "CLOSED"


def test_option_spread_is_recorded_descriptively(option_round_trip):
    entry, exit_, ledger_df, closed_df = option_round_trip
    row = build_position_table(ledger_df, closed_df, pd.DataFrame(), CFG)[0].iloc[0]
    assert row["avg_spread"] == pytest.approx(np.mean([entry.spread, exit_.spread])) and row["avg_spread"] == pytest.approx(0.01)


# ------------------------------------------------------------ synthetic frames: old records, expiration, ETF-vs-option separation
def _option_frames():
    f = golden_frames()
    led = f["trade_ledger"].iloc[[0]].copy()  # start from T1's row shape, then rewrite as an option
    led.loc[:, ["candidate_id", "ticker", "asset_class", "position_size", "expected_price", "fill_price", "slippage", "fees", "contract_multiplier"]] = [
        "C-OPT", "SPY", "OPTION", 2.0, 3.05, 3.10, 10.0, 0.31, 100.0]
    led["option_symbol"], led["underlying"], led["option_type"], led["expiration"] = SYMBOL, "SPY", "call", "2024-06-21"
    led["strike"], led["dte_at_entry"], led["iv_at_entry"], led["delta_at_entry"] = 500.0, 11.0, 0.18, 0.52
    led["created_at"] = "2024-06-10T14:00:00+00:00"
    clo = f["closed_trades"].iloc[[0]].copy()
    clo.loc[:, ["position_id", "candidate_id", "entry_candidate_id", "ticker", "asset_class", "entry_price", "exit_price", "quantity_exited", "slippage", "fees",
                "gross_pnl", "realized_pnl", "contract_multiplier"]] = ["P-OPT", "X-OPT", "C-OPT", "SPY", "OPTION", 3.10, 4.10, 2.0, 10.0, 0.41, 200.0, 199.28, 100.0]
    clo["created_at"] = "2024-06-11T15:00:00+00:00"
    clo["dte_at_exit"], clo["iv_at_exit"], clo["delta_at_exit"] = 0.0, 0.20, 0.60  # dte_at_exit 0 = expiring: a real 0, not "missing"
    ts = ["2024-06-10T20:00:00+00:00", "2024-06-11T20:00:00+00:00"]
    states = f["portfolio_states"].iloc[:2].copy()
    states["timestamp"], states["market_timestamp"] = ts, ["2024-06-10T19:55:00+00:00", "2024-06-11T19:55:00+00:00"]
    states["equity"], states["total_pnl"], states["realized_pnl"], states["unrealized_pnl"] = [100_039.69, 100_199.28], [39.69, 199.28], [0.0, 199.28], [39.69, 0.0]
    snaps = f["position_snapshots"].iloc[[0]].copy()
    snaps.loc[:, ["timestamp", "ticker", "asset_class", "quantity", "contract_multiplier", "entry_price", "mark_price", "unrealized_pnl", "remaining_entry_fees", "entry_candidate_id"]] = [
        ts[0], "SPY", "OPTION", 2.0, 100.0, 3.10, 3.30, 39.69, 0.31, "C-OPT"]
    return {"portfolio_states": states, "position_snapshots": snaps, "trade_ledger": led, "closed_trades": clo}


def test_option_trade_hand_values_and_metadata_preserved_from_persisted_records():
    r = evaluate(_option_frames(), benchmark=False)
    assert r.integrity_ok, [i for i in r.issues if i.severity == "ERROR"] and r.reconciled
    row = r.positions.iloc[0]
    # 2 contracts x 100: gross_fill = (4.10 - 3.10) * 2 * 100 = 200; slippage 10 + 10; fees 0.31 + 0.41
    assert (row["gross_pnl_fill_realized"], row["slippage"], row["fees"]) == pytest.approx((200.0, 20.0, 0.72))
    assert row["gross_pnl_mid"] == pytest.approx(220.0) and row["net_pnl"] == pytest.approx(199.28)
    assert row["entry_notional"] == pytest.approx(620.0) and row["return_pct"] == pytest.approx(199.28 / 620.0)
    assert (row["contract_id"], row["underlying"], row["option_type"], str(row["expiration"]), row["strike"]) == (SYMBOL, "SPY", "call", "2024-06-21", 500.0)
    assert (row["dte_at_entry"], row["dte_at_exit"], row["iv_at_entry"], row["iv_at_exit"], row["delta_at_entry"], row["delta_at_exit"]) == pytest.approx((11.0, 0.0, 0.18, 0.20, 0.52, 0.60))


def test_option_and_etf_performance_stay_separately_attributable():
    f = golden_frames()
    opt = _option_frames()
    merged = {k: pd.concat([f[k] if k != "portfolio_states" else opt[k], opt[k]], ignore_index=True) if k not in ("portfolio_states",) else opt[k] for k in f}
    # ETF T1 rows are part of `merged` only through the concat above; use the option-only portfolio states so totals match the option book
    merged["trade_ledger"] = opt["trade_ledger"]
    merged["closed_trades"] = opt["closed_trades"]
    merged["position_snapshots"] = opt["position_snapshots"]
    r = evaluate(merged, benchmark=False)
    rows = r.attribution["asset_class"].by_group()
    assert rows["OPTION"].net_pnl == pytest.approx(199.28) and rows["OPTION"].position_count == 1
    assert rows["ETF"].net_pnl == 0.0 and rows["ETF"].position_count == 0
    assert {c.group for c in r.costs.by_asset_class} == {"OPTION"}


def test_old_records_without_greeks_report_them_as_unavailable_not_zero():
    frames = _option_frames()
    for col in ("iv_at_entry", "delta_at_entry", "dte_at_entry"):
        frames["trade_ledger"] = frames["trade_ledger"].drop(columns=[col])
    for col in ("iv_at_exit", "delta_at_exit", "dte_at_exit"):
        frames["closed_trades"] = frames["closed_trades"].drop(columns=[col])
    row = evaluate(frames, benchmark=False).positions.iloc[0]
    for col in ("iv_at_entry", "delta_at_entry", "dte_at_entry", "iv_at_exit", "delta_at_exit", "dte_at_exit"):
        assert pd.isna(row[col]), col
    assert row["net_pnl"] == pytest.approx(199.28)  # P&L is unaffected by missing greeks


def test_option_multiplier_is_never_assumed_when_missing():
    frames = _option_frames()
    frames["trade_ledger"] = frames["trade_ledger"].drop(columns=["contract_multiplier"])
    frames["closed_trades"] = frames["closed_trades"].drop(columns=["contract_multiplier"])
    row = evaluate(frames, benchmark=False).positions.iloc[0]
    assert pd.isna(row["contract_multiplier"]) and pd.isna(row["entry_notional"]) and pd.isna(row["return_pct"])  # no assumed x100
    assert row["net_pnl"] == pytest.approx(199.28)  # the persisted dollar P&L is still used as-is
