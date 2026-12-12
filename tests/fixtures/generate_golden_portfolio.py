"""Generates tests/fixtures/golden_portfolio.json.

The golden portfolio is a small, fully hand-verifiable synthetic history.
EVERY expected value below is computed here by plain arithmetic (see the
derivation comments) and asserted against the hand-worked numbers -- the
performance engine is never used to produce them. Re-run only if the
portfolio design is deliberately changed:

    .venv-mac/bin/python tests/fixtures/generate_golden_portfolio.py

Design (initial cash 100,000; ETF multiplier 1; all numbers are the values the
intraday engine would have PERSISTED):

  T1  SPY  long  APEX-V1/m1  Bull   100 sh  in 500.00 (slip 5.00, fee 25.00)  out 510.00 (slip 5.00, fee 25.50)
        gross_fill = (510-500)*100 = 1000; net = 1000 - 25.50 - 25.00 = 949.50; gross_mid = 1000+5+5 = 1010
  T2  IWM  long  APEX-V1/m1  Bull    50 sh  in 200.00 (slip 2.50, fee 5.00)   out 196.00 (slip 2.45, fee 4.90)
        gross_fill = (196-200)*50 = -200; net = -200 - 4.90 - 5.00 = -209.90; gross_mid = -200+2.5+2.45 = -195.05
  T3  TLT  short APEX-V1/m2  Bear   100 sh  in 90.00 (slip 1.00, fee 4.50)    out 88.00 (slip 1.00, fee 4.40)
        gross_fill = -(88-90)*100 = +200; net = 200 - 4.40 - 4.50 = 191.10; gross_mid = 200+1+1 = 202
  O1  SPY  long  APEX-V1/m1  Bull    20 sh  in 505.00 (slip 1.00, fee 5.05), still open, marked 508.00 at the end
        unrealized gross_fill = (508-505)*20 = 60; net = 60 - 5.05 = 54.95; gross_mid = 60 + 1 = 61

  Total net = 949.50 - 209.90 + 191.10 + 54.95 = 985.65 ; ending equity 100,985.65
  Gross at mid = 1010 - 195.05 + 202 + 61 = 1077.95 ; slippage = 17.95 ; fees = 74.35
  (1077.95 - 17.95 - 74.35 = 985.65)
"""
import json
from pathlib import Path

INITIAL = 100_000.0
DAYS = ["2024-06-10", "2024-06-11", "2024-06-12", "2024-06-13", "2024-06-14", "2024-06-17"]
CLOSE_H = "20:00:00+00:00"  # 16:00 America/New_York (EDT)
MKT_H = "19:55:00+00:00"

trades = {
    "T1": dict(ticker="SPY", direction="long", model="m1", regime="Bull / Low Vol", qty=100, entry=500.0, exit=510.0, e_slip=5.0, e_fee=25.0, x_slip=5.0, x_fee=25.5,
               entry_day=0, exit_day=2, signal=0.6, conf=0.9, exit_regime="Bear / Low Vol"),
    "T2": dict(ticker="IWM", direction="long", model="m1", regime="Bull / Low Vol", qty=50, entry=200.0, exit=196.0, e_slip=2.5, e_fee=5.0, x_slip=2.45, x_fee=4.9,
               entry_day=0, exit_day=1, signal=0.3, conf=0.4, exit_regime="Bear / Low Vol"),
    "T3": dict(ticker="TLT", direction="short", model="m2", regime="Bear / Low Vol", qty=100, entry=90.0, exit=88.0, e_slip=1.0, e_fee=4.5, x_slip=1.0, x_fee=4.4,
               entry_day=1, exit_day=3, signal=-0.4, conf=0.5, exit_regime="Bull / Low Vol"),
    "O1": dict(ticker="SPY", direction="long", model="m1", regime="Bull / Low Vol", qty=20, entry=505.0, exit=None, e_slip=1.0, e_fee=5.05, x_slip=0, x_fee=0,
               entry_day=3, exit_day=None, signal=0.5, conf=0.8, exit_regime=None),
}
# Closing marks per day for each open position (position -> {day: mark}).
marks = {
    "T1": {0: 502.0, 1: 505.0},
    "T2": {0: 201.0},
    "T3": {1: 89.0, 2: 94.0},
    "O1": {3: 504.0, 4: 507.0, 5: 508.0},
}


def sgn(d):
    return 1 if d == "long" else -1


states, snaps, ledger, closed = [], [], [], []
cash = INITIAL
realized_cum = 0.0
open_pos = {}
for day, date in enumerate(DAYS):
    for k, t in trades.items():
        if t["entry_day"] == day:  # entry fill at 14:00Z
            notional = t["qty"] * t["entry"]
            cash += (-notional - t["e_fee"]) if t["direction"] == "long" else (notional - t["e_fee"])
            open_pos[k] = dict(qty=t["qty"], remaining_fees=t["e_fee"])
            ledger.append(dict(
                candidate_id=f"C-{k}", created_at=f"{date}T14:00:00+00:00", market_timestamp=f"{date}T13:59:00+00:00", evaluation_timestamp=f"{date}T14:00:00+00:00",
                ticker=t["ticker"], asset_class="ETF", strategy_version="APEX-V1", model_version=t["model"], regime=t["regime"], signal=t["signal"],
                confidence=t["conf"], position_size=t["qty"], expected_price=t["entry"] - sgn(t["direction"]) * t["e_slip"] / t["qty"], fill_price=t["entry"],
                spread=0.2, slippage=t["e_slip"], fees=t["e_fee"], direction=t["direction"], contract_multiplier=1.0, forecast_vol=0.10))
    for k, t in trades.items():
        if t["exit_day"] == day:  # exit fill at 15:00Z
            notional = t["qty"] * t["exit"]
            cash += (notional - t["x_fee"]) if t["direction"] == "long" else (-notional - t["x_fee"])
            gross_fill = sgn(t["direction"]) * (t["exit"] - t["entry"]) * t["qty"]
            net = gross_fill - t["x_fee"] - t["e_fee"]
            realized_cum += net
            closed.append(dict(
                position_id=f"P-{k}", candidate_id=f"X-{k}", entry_candidate_id=f"C-{k}", created_at=f"{date}T15:00:00+00:00",
                market_timestamp=f"{date}T14:59:00+00:00", evaluation_timestamp=f"{date}T15:00:00+00:00", ticker=t["ticker"], asset_class="ETF",
                strategy_version="APEX-V1", model_version=t["model"], entry_signal=t["signal"], exit_signal=0.0, entry_regime=t["regime"],
                exit_regime=t["exit_regime"], entry_price=t["entry"], exit_price=t["exit"], quantity_exited=t["qty"], remaining_quantity=0.0,
                spread=0.2, slippage=t["x_slip"], fees=t["x_fee"], realized_pnl=round(net, 2), gross_pnl=gross_fill, return_pct=net / (t["entry"] * t["qty"]),
                holding_period_seconds=(day - t["entry_day"]) * 86400 + 3600, max_favorable_excursion=0.0, max_adverse_excursion=0.0,
                exit_reason="REGIME_CHANGE", direction=t["direction"], contract_multiplier=1.0))
            del open_pos[k]
    long_mv = short_mv = unreal = 0.0
    for k in open_pos:
        t = trades[k]
        mark = marks[k][day]
        mv = t["qty"] * mark
        if t["direction"] == "long":
            long_mv += mv
        else:
            short_mv += mv
        net_unreal = sgn(t["direction"]) * (mark - t["entry"]) * t["qty"] - t["e_fee"]
        unreal += net_unreal
        snaps.append(dict(portfolio_id="golden", timestamp=f"{date}T{CLOSE_H}", ticker=t["ticker"], asset_class="ETF", strategy_version="APEX-V1",
                          direction=t["direction"], quantity=t["qty"], contract_multiplier=1.0, entry_price=t["entry"], mark_price=mark,
                          market_value=mv, unrealized_pnl=round(net_unreal, 2), remaining_entry_fees=t["e_fee"], entry_candidate_id=f"C-{k}"))
    equity = cash + long_mv - short_mv
    states.append(dict(
        portfolio_id="golden", timestamp=f"{date}T{CLOSE_H}", cash=round(cash, 2), reserved_cash=0.0, available_cash=round(cash, 2),
        gross_exposure=round(long_mv + short_mv, 2), net_exposure=round(long_mv - short_mv, 2), equity=round(equity, 2),
        unrealized_pnl=round(unreal, 2), realized_pnl=round(realized_cum, 2), total_pnl=round(unreal + realized_cum, 2), daily_pnl=0.0,
        peak_equity=0.0, drawdown=0.0, open_position_count=len(open_pos), long_exposure=round(long_mv, 2), short_exposure=round(short_mv, 2),
        options_exposure=0.0, etf_exposure=round(long_mv + short_mv, 2), risk_state="NORMAL", trading_state="ACTIVE", market_timestamp=f"{date}T{MKT_H}"))

equities = [s["equity"] for s in states]
HAND = [100220.00, 100360.60, 100335.10, 100905.65, 100965.65, 100985.65]  # worked by hand in the module docstring
assert equities == HAND, (equities, HAND)
for s in states:
    assert abs((s["equity"] - INITIAL) - s["total_pnl"]) < 0.005, s

# ---- benchmark (SPY) daily closes; 2024-06-07 is the base close before the first portfolio day
bench = {"2024-06-07": 500.0, "2024-06-10": 501.0, "2024-06-11": 503.0, "2024-06-12": 502.0, "2024-06-13": 505.0, "2024-06-14": 506.0, "2024-06-17": 508.0}

# ---- expected values (plain arithmetic; see docstring)
peak, trough = 100360.60, 100335.10
expected = {
    "initial_equity": INITIAL, "ending_equity": 100985.65, "total_pnl": 985.65, "total_return": 985.65 / INITIAL,
    "daily_equity": dict(zip(DAYS, HAND)),
    "daily_pnl": {"2024-06-10": 220.00, "2024-06-11": 140.60, "2024-06-12": -25.50, "2024-06-13": 570.55, "2024-06-14": 60.00, "2024-06-17": 20.00},
    "max_drawdown": trough / peak - 1, "drawdown_peak_date": "2024-06-11", "drawdown_trough_date": "2024-06-12", "drawdown_recovery_date": "2024-06-13",
    "trade_count": 3, "win_rate": 2 / 3, "profit_factor": (949.5 + 191.1) / 209.9, "average_win": (949.5 + 191.1) / 2, "average_loss": -209.90,
    "largest_win": 949.5, "largest_loss": -209.9,
    "net_pnl_by_trade": {"C-T1": 949.50, "C-T2": -209.90, "C-T3": 191.10, "C-O1": 54.95},
    "net_pnl_by_asset": {"SPY": 949.5 + 54.95, "IWM": -209.90, "TLT": 191.10},
    "net_pnl_by_asset_class": {"ETF": 985.65, "OPTION": 0.0, "CASH": 0.0},
    "net_pnl_by_strategy": {"APEX-V1": 985.65},
    "net_pnl_by_regime": {"Bull / Low Vol": 949.5 - 209.9 + 54.95, "Bear / Low Vol": 191.10},
    "net_pnl_by_version": {"APEX-V1 / m1": 949.5 - 209.9 + 54.95, "APEX-V1 / m2": 191.10},
    "gross_pnl_mid": 1077.95, "slippage": 17.95, "fees": 74.35, "transaction_costs": 17.95 + 74.35, "cost_drag_share_of_gross": (17.95 + 74.35) / 1077.95,
    "waterfall": {"starting_equity": INITIAL, "trading_pnl": 1077.95, "slippage": -17.95, "fees": -74.35, "other_adjustments": 0.0, "ending_equity": 100985.65},
    "benchmark_closes_note": "SPY returns are close-to-close; base close 2024-06-07 = 500.00",
}
out = {"initial_cash": INITIAL, "portfolio_states": states, "position_snapshots": snaps, "trade_ledger": ledger, "closed_trades": closed,
       "benchmark_spy_closes": bench, "expected": expected}
path = Path(__file__).with_name("golden_portfolio.json")
path.write_text(json.dumps(out, indent=1, sort_keys=True))
print("wrote", path, "equities", equities)
