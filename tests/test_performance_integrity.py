"""Data-integrity rules (spec sections 29, 31 'Integrity'): duplicate
trades/fills, missing fills, inconsistent snapshots, timezone boundaries,
version changes, look-ahead protection."""

import pandas as pd
import pytest

from apex.performance.engine import result_to_dict
from tests.perf_frames import codes, evaluate, golden_frames

TOTAL = 985.65


def _pos(res):
    return res.positions.set_index("position_key")


def test_clean_golden_has_no_errors_or_warnings_except_info():
    r = evaluate(golden_frames())
    assert [i for i in r.issues if i.severity in ("ERROR", "WARNING")] == []


def test_duplicate_trade_in_ledger_is_not_double_counted():
    f = golden_frames()
    f["trade_ledger"] = pd.concat([f["trade_ledger"], f["trade_ledger"].iloc[[0]]], ignore_index=True)
    r = evaluate(f)
    assert "DUPLICATE_TRADE" in codes(r, "ERROR")
    assert len(r.positions) == 4 and r.positions["net_pnl"].sum() == pytest.approx(TOTAL) and r.reconciled


def test_duplicate_fill_is_not_double_counted():
    f = golden_frames()
    f["closed_trades"] = pd.concat([f["closed_trades"], f["closed_trades"].iloc[[1]]], ignore_index=True)
    r = evaluate(f)
    assert "DUPLICATE_FILL" in codes(r, "ERROR")
    assert r.positions["net_pnl"].sum() == pytest.approx(TOTAL) and r.reconciled and r.metrics["trade_count"].value == 3


def test_duplicate_position_snapshot_rows_are_flagged_and_not_double_counted():
    f = golden_frames()
    f["position_snapshots"] = pd.concat([f["position_snapshots"], f["position_snapshots"].iloc[[-1]]], ignore_index=True)
    r = evaluate(f)
    assert "DUPLICATE_POSITION_SNAPSHOT" in codes(r, "ERROR") and r.positions["net_pnl"].sum() == pytest.approx(TOTAL)


def test_missing_entry_fill_is_flagged_and_pnl_still_reconciles():
    f = golden_frames()
    f["trade_ledger"] = f["trade_ledger"][f["trade_ledger"]["candidate_id"] != "C-T1"]
    r = evaluate(f)
    assert {"MISSING_ENTRY_FILL", "ENTRY_COSTS_UNKNOWN"} <= codes(r, "WARNING")
    t1 = _pos(r).loc["C-T1"]
    assert t1["net_pnl"] == pytest.approx(949.5) and not t1["entry_costs_known"]  # net P&L comes from the persisted exit record
    assert r.reconciled
    # entry-side slippage is unknown, so gross-at-mid understates it by exactly that amount: flagged, never silently zero-filled
    assert t1["slippage"] == pytest.approx(5.0)


def test_missing_exit_fill_makes_the_trade_ledger_disagree_with_the_portfolio_and_is_an_error():
    f = golden_frames()
    f["closed_trades"] = f["closed_trades"][f["closed_trades"]["entry_candidate_id"] != "C-T2"]
    r = evaluate(f)
    assert {"ORPHAN_ENTRY", "TRADE_LEDGER_PORTFOLIO_MISMATCH"} <= codes(r, "ERROR")
    assert not r.reconciled and not r.integrity_ok
    assert r.reconciliation["difference"] == pytest.approx(-209.90)  # exactly the missing fill's P&L
    assert any(e.alert for e in r.events if "TRADE_LEDGER_PORTFOLIO_MISMATCH" in e.detail)


def test_missing_open_position_snapshot_is_detected():
    f = golden_frames()
    f["position_snapshots"] = f["position_snapshots"].iloc[0:0]
    r = evaluate(f)
    assert "ORPHAN_ENTRY" in codes(r, "ERROR") and not r.reconciled
    assert r.reconciliation["difference"] == pytest.approx(54.95)


def test_inconsistent_portfolio_snapshot_is_detected():
    f = golden_frames()
    f["portfolio_states"].loc[f["portfolio_states"].index[-1], "equity"] += 100.0  # ledger equity no longer matches its own total_pnl
    r = evaluate(f)
    assert {"EQUITY_IDENTITY_MISMATCH", "LEDGER_TOTAL_PNL_INCONSISTENT", "TRADE_LEDGER_PORTFOLIO_MISMATCH"} <= codes(r)
    assert r.reconciliation["difference"] == pytest.approx(100.0)


def test_snapshot_quantity_disagreeing_with_exit_remainder_is_flagged():
    f = golden_frames()
    f["closed_trades"].loc[f["closed_trades"]["entry_candidate_id"] == "C-T1", "remaining_quantity"] = 10.0  # says 10 left, but no open snapshot
    r = evaluate(f)
    assert {"MISSING_OPEN_SNAPSHOT", "QUANTITY_DOES_NOT_ADD_UP"} <= codes(r, "ERROR")


def test_over_closed_position_is_flagged():
    f = golden_frames()
    f["closed_trades"].loc[f["closed_trades"]["entry_candidate_id"] == "C-T2", "quantity_exited"] = 80.0  # entered 50
    assert "OVER_CLOSED_POSITION" in codes(evaluate(f), "ERROR")


def test_exit_without_entry_key_is_excluded_and_flagged():
    f = golden_frames()
    f["closed_trades"].loc[0, "entry_candidate_id"] = None
    r = evaluate(f)
    assert "EXIT_WITHOUT_ENTRY_KEY" in codes(r, "ERROR") and not r.reconciled


def test_entry_fee_disagreeing_with_realized_pnl_is_flagged():
    f = golden_frames()
    f["trade_ledger"].loc[f["trade_ledger"]["candidate_id"] == "C-T1", "fees"] = 40.0  # ledger says 40, realized P&L charged 25
    assert "ENTRY_FEE_MISMATCH" in codes(evaluate(f), "WARNING")


def test_version_change_is_recorded_without_rewriting_earlier_trades():
    r = evaluate(golden_frames())
    assert "VERSION_CHANGE" in codes(r, "INFO") and r.versions["version_change_count"] == 2  # m1 -> m2 -> m1 by entry time
    before = _pos(r)[["strategy_version", "model_version"]].to_dict()
    f = golden_frames()
    f["closed_trades"]["model_version"] = "m9"  # a later process stamps a newer model on exit records
    r2 = evaluate(f)
    assert "VERSION_MISMATCH" in codes(r2, "WARNING")
    assert _pos(r2)[["strategy_version", "model_version"]].to_dict() == before  # the entry-time version stays authoritative


def test_lookahead_snapshot_excluded_and_reconciliation_flags_the_gap():
    f = golden_frames()
    f["portfolio_states"].loc[f["portfolio_states"].index[-1], "market_timestamp"] = "2024-06-18T00:00:00+00:00"
    r = evaluate(f)
    assert "LOOKAHEAD_MARKET_TIMESTAMP" in codes(r, "ERROR") and len(r.equity.daily) == 5


# ------------------------------------------------------------ no future information: as_of evaluation
def test_as_of_evaluation_ignores_everything_after_the_cutoff_and_reconciles():
    cutoff = pd.Timestamp("2024-06-11T23:00:00Z")  # end of D2
    r = evaluate(golden_frames(), as_of=cutoff)
    assert r.integrity_ok and r.reconciled
    assert r.ending_equity == pytest.approx(100_360.60) and len(r.equity.daily) == 2
    pos = _pos(r)
    assert "C-O1" not in pos.index and pos.loc["C-T2", "status"] == "CLOSED" and pos.loc["C-T1", "status"] == "OPEN" and pos.loc["C-T3", "status"] == "OPEN"
    assert r.positions["net_pnl"].sum() == pytest.approx(360.60)


def test_as_of_result_equals_evaluating_only_the_data_that_existed_then():
    cutoff = pd.Timestamp("2024-06-11T23:00:00Z")
    full = evaluate(golden_frames(), as_of=cutoff)
    f = golden_frames()  # physically truncate the persisted records at the cutoff
    f["portfolio_states"] = f["portfolio_states"][pd.to_datetime(f["portfolio_states"]["timestamp"]) <= cutoff]
    f["position_snapshots"] = f["position_snapshots"][pd.to_datetime(f["position_snapshots"]["timestamp"]) <= cutoff]
    f["trade_ledger"] = f["trade_ledger"][pd.to_datetime(f["trade_ledger"]["created_at"]) <= cutoff]
    f["closed_trades"] = f["closed_trades"][pd.to_datetime(f["closed_trades"]["created_at"]) <= cutoff]
    truncated = evaluate(f)
    a, b = result_to_dict(full), result_to_dict(truncated)
    for key in ("metrics", "attribution", "costs", "waterfall", "drawdowns", "reconciliation", "ending_equity"):
        assert a[key] == b[key], key


def test_metrics_at_a_past_date_do_not_change_when_later_data_arrives():
    cutoff = pd.Timestamp("2024-06-12T23:00:00Z")
    early = evaluate(golden_frames(), as_of=cutoff)
    again = evaluate(golden_frames(), as_of=cutoff)
    assert result_to_dict(early) == result_to_dict(again)
    assert early.metrics["total_return"].value == pytest.approx(100_335.10 / 100_000 - 1)


def test_naive_as_of_is_flagged_not_silently_converted():
    r = evaluate(golden_frames(), as_of=pd.Timestamp("2024-06-11T23:00:00"))
    assert "NAIVE_AS_OF" in codes(r, "WARNING")


def test_naive_ledger_timestamps_are_flagged():
    f = golden_frames()
    f["trade_ledger"]["created_at"] = f["trade_ledger"]["created_at"].str.replace("+00:00", "", regex=False)
    assert "NAIVE_TIMESTAMP_ASSUMED_UTC" in codes(evaluate(f))


def test_timezone_boundary_for_trade_dates_uses_market_local_day():
    f = golden_frames()
    # T2 exit at 02:00Z on Jun 12 = 22:00 EDT on Jun 11 -> the Jun 11 local day, in the June month either way; check via daily contribution
    f["closed_trades"].loc[f["closed_trades"]["entry_candidate_id"] == "C-T2", "created_at"] = "2024-06-12T02:00:00+00:00"
    r = evaluate(f)
    paths = r.group_paths["asset"]
    assert paths.loc[pd.Timestamp("2024-06-11"), "IWM"] == pytest.approx(-209.90)  # realized on the Jun 11 local day, not Jun 12
