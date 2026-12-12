"""Phase 18 -- counterfactual analysis (section 6). Every result is labeled COUNTERFACTUAL; nothing here is
automatically treated as evidence for a strategy change."""

import inspect

import pandas as pd
import pytest

from apex.quant.counterfactuals import (COUNTERFACTUAL_KINDS, COUNTERFACTUAL_LABEL, CounterfactualError, CounterfactualResult, all_counterfactuals,
                                        alternate_exit_counterfactual, entry_shift_counterfactual, intraday_closes, post_exit_drift_counterfactual,
                                        smaller_size_counterfactual, stayed_flat_counterfactual)
from apex.quant.trade_learning import EntryState, OutcomeState, PostTradeAnalysis, TradeLearningRecord
from tests.p11_fixtures import make_deploy_env, prospective_system, run_days


class Sink:
    def send(self, p):
        return type("R", (), {"status": "SYNCED", "attempts": 1, "error": None})()


def _record(**kw) -> TradeLearningRecord:
    entry = dict(entry_timestamp="2024-03-01T14:35:00+00:00", entry_price=100.0, entry_signal=0.02, signal_strength=0.02, confidence=0.5, forecast_vol=0.02,
                entry_regime="Bull / Low Vol", requested_size=100.0, approved_size=50.0, risk_state_at_entry="NORMAL", direction="buy", strategy_version="APEX-V1",
                model_version="m")
    outcome = dict(exit_timestamp="2024-03-01T15:00:00+00:00", exit_price=99.0, exit_regime="Bull / Low Vol", exit_reason="X", quantity_exited=10.0, gross_pnl=-10.0,
                  net_pnl=-11.0, return_pct=-0.01, holding_period_seconds=1500.0, fees=0.5, slippage=0.5)
    entry.update({k: v for k, v in kw.items() if k in entry})
    outcome.update({k: v for k, v in kw.items() if k in outcome})
    analysis = PostTradeAnalysis("LOSS", -0.01, None, None, None, None, None, None)
    return TradeLearningRecord("LEARN-x", "pos:cand", "SES-20240301", "SPY", "ETF", "cfg", EntryState(**entry), OutcomeState(**outcome), analysis)


def _closes() -> pd.Series:
    idx = pd.date_range("2024-03-01T14:30:00+00:00", periods=8, freq="5min")
    return pd.Series([100.0, 100.0, 99.5, 99.0, 98.8, 99.2, 99.6, 100.2], index=idx)  # entry ~14:35 (idx 1), exit ~15:00 (idx 6, at 99.6... adjusted below)


# ================================================================== label / schema enforcement
def test_every_result_carries_the_counterfactual_label():
    r = stayed_flat_counterfactual(_record())
    assert r.label == COUNTERFACTUAL_LABEL
    with pytest.raises(CounterfactualError):
        CounterfactualResult("STAYED_FLAT", "x", 0.0, 0.0, label="NOT_COUNTERFACTUAL")


def test_an_unknown_kind_is_rejected():
    with pytest.raises(CounterfactualError):
        CounterfactualResult("NOT_A_REAL_KIND", "x", 0.0, 0.0)


def test_kinds_cover_every_example_the_section_names():
    assert set(COUNTERFACTUAL_KINDS) == {"ENTRY_ONE_BAR_LATER", "ENTRY_ONE_BAR_EARLIER", "SMALLER_SIZE", "STAYED_FLAT", "ALTERNATE_EXIT", "POST_EXIT_DRIFT"}


# ================================================================== each counterfactual, on a controlled synthetic path
def test_one_bar_later_and_earlier_use_the_correct_shifted_entry_price():
    closes = _closes()
    rec = _record(entry_timestamp="2024-03-01T14:35:00+00:00")
    later = entry_shift_counterfactual(rec, closes, 1)
    earlier = entry_shift_counterfactual(rec, closes, -1)
    assert later.kind == "ENTRY_ONE_BAR_LATER" and earlier.kind == "ENTRY_ONE_BAR_EARLIER"
    assert later.hypothetical_pnl is not None and earlier.hypothetical_pnl is not None
    assert later.hypothetical_pnl != earlier.hypothetical_pnl  # a real, different bar's price was used, not a no-op


def test_a_shift_beyond_the_available_bars_is_reported_as_insufficient_data_not_fabricated():
    closes = _closes()
    rec = _record(entry_timestamp=str(closes.index[0]))  # already at the first bar -- one earlier does not exist
    r = entry_shift_counterfactual(rec, closes, -1)
    assert r.hypothetical_pnl is None and "insufficient" in r.description


def test_smaller_size_scales_pnl_proportionally_and_rejects_a_non_smaller_scale():
    rec = _record(net_pnl=-100.0)
    r = smaller_size_counterfactual(rec, scale=0.4)
    assert r.hypothetical_pnl == pytest.approx(-40.0) and r.comparison_to_actual == pytest.approx(60.0)
    with pytest.raises(CounterfactualError):
        smaller_size_counterfactual(rec, scale=1.5)
    with pytest.raises(CounterfactualError):
        smaller_size_counterfactual(rec, scale=0.0)


def test_stayed_flat_is_always_exactly_zero_hypothetical_pnl():
    rec = _record(net_pnl=-500.0)
    r = stayed_flat_counterfactual(rec)
    assert r.hypothetical_pnl == 0.0 and r.comparison_to_actual == 500.0


def test_alternate_exit_uses_a_real_later_bar_and_reports_insufficient_data_at_the_edge():
    closes = _closes()
    rec = _record(exit_timestamp=str(closes.index[-1]))  # nothing after the last bar
    r = alternate_exit_counterfactual(rec, closes, bars_later=1)
    assert r.hypothetical_pnl is None and "insufficient" in r.description
    rec2 = _record(exit_timestamp=str(closes.index[2]))
    r2 = alternate_exit_counterfactual(rec2, closes, bars_later=1)
    assert r2.hypothetical_pnl is not None


def test_post_exit_drift_is_descriptive_only_and_has_no_hypothetical_pnl_of_its_own():
    closes = _closes()
    rec = _record(exit_timestamp=str(closes.index[2]), exit_price=float(closes.iloc[2]))
    r = post_exit_drift_counterfactual(rec, closes)
    assert r.hypothetical_pnl is None and r.comparison_to_actual is not None  # only the asset's own subsequent path, not a P&L claim


# ================================================================== never automatically becomes evidence
def test_no_function_here_produces_a_hypothesis():
    """The module docstring itself DISCUSSES StructuredHypothesis (to explain why it deliberately avoids it) --
    so this checks the actual code (imports and callables), not the prose, for any path to one."""
    import ast
    import apex.quant.counterfactuals as cf
    tree = ast.parse(inspect.getsource(cf))
    code = "\n".join(ast.unparse(n) for n in tree.body if not (isinstance(n, ast.Expr) and isinstance(n.value, ast.Constant) and isinstance(n.value.value, str)))
    assert "StructuredHypothesis" not in code and "ResearchFactory" not in code and "preregister" not in code


# ================================================================== on real data
def test_all_counterfactuals_run_on_every_real_completed_trade(tmp_path):
    import apex.quant.trade_learning as tl
    ops, market, dep, svc = make_deploy_env(tmp_path, 6)
    system = prospective_system(ops, market, svc, sinks=Sink())
    run_days(system, market, 6)
    closed = pd.read_csv(ops.paper_dir / "stores" / "closed_trades.csv")
    for _, row in closed.iterrows():
        rec = tl.build_trade_learning_record(ops, row["prov_session_id"], row["position_id"])
        results = all_counterfactuals(ops, rec)
        assert len(results) == 6 and {r.kind for r in results} == set(COUNTERFACTUAL_KINDS)
        assert all(r.label == COUNTERFACTUAL_LABEL for r in results)


def test_intraday_closes_reads_the_sessions_own_recorded_bars_never_a_new_source(tmp_path):
    ops, market, dep, svc = make_deploy_env(tmp_path, 1)
    system = prospective_system(ops, market, svc, sinks=Sink())
    run_days(system, market, 1)
    closes = intraday_closes(ops, "SES-20240301", market.tickers[0])
    assert len(closes) > 0 and closes.index.is_monotonic_increasing
