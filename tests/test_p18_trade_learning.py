"""Phase 18 -- the trade-learning record (sections 3-7). Built entirely from the two existing, already-audited stores;
ENTRY_STATE / OUTCOME_STATE / POST_TRADE_ANALYSIS are disjoint by construction."""

from pathlib import Path

import pandas as pd
import pytest

from apex.quant.trade_learning import (BREAKEVEN_TOL, EXPLANATORY_CATEGORIES, EntryState, OutcomeState, PostTradeAnalysis, TRADE_OUTCOMES, TradeLearningError,
                                       TradeLearningStore, build_trade_learning_record, classify_outcome)
from tests.p11_fixtures import make_deploy_env, prospective_system, run_days

ROOT = Path(__file__).resolve().parents[1]


class Sink:
    def send(self, p):
        return type("R", (), {"status": "SYNCED", "attempts": 1, "error": None})()


def _closed_trades(tmp_path, sessions=6):
    ops, market, dep, svc = make_deploy_env(tmp_path, sessions)
    system = prospective_system(ops, market, svc, sinks=Sink())
    run_days(system, market, sessions)
    return ops, pd.read_csv(ops.paper_dir / "stores" / "closed_trades.csv")


# ================================================================== record creation / entry-outcome separation
def test_a_record_is_built_from_real_completed_trades_with_disjoint_sections(tmp_path):
    ops, closed = _closed_trades(tmp_path)
    assert len(closed) > 0
    for _, row in closed.iterrows():
        rec = build_trade_learning_record(ops, row["prov_session_id"], row["position_id"])
        assert isinstance(rec.entry, EntryState) and isinstance(rec.outcome, OutcomeState) and isinstance(rec.analysis, PostTradeAnalysis)
        entry_fields, outcome_fields = set(vars(rec.entry)), set(vars(rec.outcome))
        assert entry_fields.isdisjoint(outcome_fields)  # disjoint by construction -- literally different dataclasses
        assert rec.analysis.trade_outcome in TRADE_OUTCOMES
        assert rec.trade_id == f"{row['position_id']}:{row['entry_candidate_id']}"


def test_entry_state_contains_only_what_was_known_at_entry(tmp_path):
    ops, closed = _closed_trades(tmp_path)
    row = closed.iloc[0]
    rec = build_trade_learning_record(ops, row["prov_session_id"], row["position_id"])
    ledger = pd.read_csv(ops.paper_dir / "stores" / "trade_ledger.csv")
    entry_row = ledger[ledger["candidate_id"] == row["entry_candidate_id"]].iloc[0]
    assert rec.entry.entry_price == pytest.approx(float(entry_row["fill_price"]))
    assert rec.entry.entry_signal == pytest.approx(float(entry_row["signal"]))
    assert rec.entry.entry_regime == entry_row["regime"]
    # not present anywhere on EntryState: anything the closed_trades row alone knows
    assert not hasattr(rec.entry, "exit_price") and not hasattr(rec.entry, "net_pnl")


def test_outcome_state_contains_only_what_actually_happened(tmp_path):
    ops, closed = _closed_trades(tmp_path)
    row = closed.iloc[0]
    rec = build_trade_learning_record(ops, row["prov_session_id"], row["position_id"])
    assert rec.outcome.exit_price == pytest.approx(float(row["exit_price"]))
    assert rec.outcome.net_pnl == pytest.approx(float(row["realized_pnl"]))
    assert not hasattr(rec.outcome, "entry_signal") and not hasattr(rec.outcome, "trade_outcome")


def test_a_multi_day_held_position_is_still_joined_correctly(tmp_path):
    """A position entered in an EARLIER session and closed in a LATER one (held overnight) must still resolve --
    the entry row is not scoped to the closing session's own provenance stamp."""
    ops, closed = _closed_trades(tmp_path)
    ledger = pd.read_csv(ops.paper_dir / "stores" / "trade_ledger.csv")
    multi_day = None
    for _, row in closed.iterrows():
        entry_row = ledger[ledger["candidate_id"] == row["entry_candidate_id"]].iloc[0]
        if entry_row["prov_session_id"] != row["prov_session_id"]:
            multi_day = row
            break
    assert multi_day is not None, "fixture sanity: expected at least one multi-day held position"
    rec = build_trade_learning_record(ops, multi_day["prov_session_id"], multi_day["position_id"])
    assert rec.entry.entry_price > 0 and rec.outcome.exit_price > 0


def test_an_incomplete_trade_is_refused_not_guessed(tmp_path):
    ops, closed = _closed_trades(tmp_path)
    with pytest.raises(TradeLearningError):
        build_trade_learning_record(ops, closed.iloc[0]["prov_session_id"], "position-that-never-closed")


# ================================================================== outcome classification
def test_classify_outcome_covers_win_loss_breakeven():
    assert classify_outcome(100.0, 10_000.0) == "WIN"
    assert classify_outcome(-100.0, 10_000.0) == "LOSS"
    assert classify_outcome(0.0, 10_000.0) == "BREAKEVEN"
    assert classify_outcome(BREAKEVEN_TOL / 2, 1.0) == "BREAKEVEN"


def test_the_explanatory_categories_are_exactly_the_required_set():
    assert set(EXPLANATORY_CATEGORIES) == {"SIGNAL_MISFIRE", "REGIME_MISMATCH", "TIMING_ERROR", "SIZING_ERROR", "EXECUTION_COST", "LIQUIDITY_ISSUE", "DATA_ISSUE",
                                           "MODEL_ERROR", "RISK_BLOCK_SIDE_EFFECT", "UNEXPLAINED"}


def test_post_trade_analysis_rejects_an_invalid_outcome_label():
    with pytest.raises(ValueError):
        PostTradeAnalysis(trade_outcome="NOT_A_REAL_OUTCOME", asset_return_over_hold=None, benchmark_return_over_hold=None, excess_vs_benchmark=None,
                          gross_exposure_at_entry=None, net_exposure_at_entry=None, open_position_count_at_entry=None, portfolio_drawdown_at_entry=None)


# ================================================================== benchmark comparison (section 7)
def test_excess_vs_benchmark_is_computed_only_when_both_are_known(tmp_path):
    ops, closed = _closed_trades(tmp_path)
    for _, row in closed.iterrows():
        rec = build_trade_learning_record(ops, row["prov_session_id"], row["position_id"])
        if rec.analysis.benchmark_return_over_hold is not None:
            assert rec.analysis.excess_vs_benchmark == pytest.approx(rec.analysis.asset_return_over_hold - rec.analysis.benchmark_return_over_hold)


# ================================================================== learning memory / provenance
def test_the_store_is_idempotent_by_learning_id(tmp_path):
    ops, closed = _closed_trades(tmp_path)
    row = closed.iloc[0]
    rec = build_trade_learning_record(ops, row["prov_session_id"], row["position_id"])
    store = TradeLearningStore(tmp_path / "learning.jsonl")
    assert store.record(rec) is True
    assert store.record(rec) is False
    assert len(store.all()) == 1
    assert store.for_asset(rec.asset) == [rec.as_dict()]


def test_every_record_carries_full_provenance(tmp_path):
    ops, closed = _closed_trades(tmp_path)
    row = closed.iloc[0]
    rec = build_trade_learning_record(ops, row["prov_session_id"], row["position_id"])
    for f in ("learning_id", "trade_id", "session_id", "asset", "asset_class", "config_version"):
        assert getattr(rec, f)
    assert rec.entry.strategy_version == "APEX-V1" and rec.entry.model_version
