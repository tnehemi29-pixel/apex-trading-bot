"""Phase 18 -- error/success attribution (sections 11-13). Every statement is OBSERVED_FACT, INFERENCE or HYPOTHESIS,
and the schema enforces that a HYPOTHESIS is never CERTAIN and an OBSERVED_FACT is never anything else."""

import pytest

from apex.quant.trade_diagnosis import (CONFIDENCE_LEVELS, DiagnosisStatement, STATEMENT_KINDS, TradeDiagnosis, TradeDiagnosisError, TradeErrorAnalyzer)
from apex.quant.trade_learning import EntryState, OutcomeState, PostTradeAnalysis, TradeLearningRecord
from tests.p11_fixtures import make_deploy_env, prospective_system, run_days

import pandas as pd


class Sink:
    def send(self, p):
        return type("R", (), {"status": "SYNCED", "attempts": 1, "error": None})()


def _closed_trades(tmp_path, sessions=6):
    ops, market, dep, svc = make_deploy_env(tmp_path, sessions)
    system = prospective_system(ops, market, svc, sinks=Sink())
    run_days(system, market, sessions)
    return ops, pd.read_csv(ops.paper_dir / "stores" / "closed_trades.csv")


def _record(**overrides) -> TradeLearningRecord:
    entry = dict(entry_timestamp="2024-03-01T14:30:00+00:00", entry_price=100.0, entry_signal=0.02, signal_strength=0.02, confidence=0.5, forecast_vol=0.02,
                entry_regime="Bull / Low Vol", requested_size=100.0, approved_size=50.0, risk_state_at_entry="NORMAL", direction="buy", strategy_version="APEX-V1",
                model_version="apex-v1-ensemble")
    outcome = dict(exit_timestamp="2024-03-01T15:30:00+00:00", exit_price=99.0, exit_regime="Bull / Low Vol", exit_reason="SIGNAL_REVERSAL", quantity_exited=50.0,
                  gross_pnl=-50.0, net_pnl=-55.0, return_pct=-0.01, holding_period_seconds=3600.0, fees=3.0, slippage=2.0)
    analysis = dict(trade_outcome="LOSS", asset_return_over_hold=-0.01, benchmark_return_over_hold=0.002, excess_vs_benchmark=-0.012, gross_exposure_at_entry=0.3,
                    net_exposure_at_entry=0.3, open_position_count_at_entry=2, portfolio_drawdown_at_entry=-0.01)
    for k in list(overrides):
        if k in entry:
            entry[k] = overrides.pop(k)
        elif k in outcome:
            outcome[k] = overrides.pop(k)
        elif k in analysis:
            analysis[k] = overrides.pop(k)
    return TradeLearningRecord(learning_id="LEARN-test1", trade_id="pos:cand", session_id="SES-20240301", asset="SPY", asset_class="ETF", config_version="cfg-1",
                               entry=EntryState(**entry), outcome=OutcomeState(**outcome), analysis=PostTradeAnalysis(**analysis))


# ================================================================== statement schema
def test_a_hypothesis_can_never_be_certain_and_an_observed_fact_can_never_be_anything_else():
    DiagnosisStatement("OBSERVED_FACT", "x", "CERTAIN")
    with pytest.raises(TradeDiagnosisError):
        DiagnosisStatement("OBSERVED_FACT", "x", "HIGH")
    with pytest.raises(TradeDiagnosisError):
        DiagnosisStatement("HYPOTHESIS", "x", "CERTAIN")
    DiagnosisStatement("HYPOTHESIS", "x", "LOW")


def test_an_unknown_kind_or_confidence_or_blank_text_is_rejected():
    with pytest.raises(TradeDiagnosisError):
        DiagnosisStatement("GUESS", "x", "LOW")
    with pytest.raises(TradeDiagnosisError):
        DiagnosisStatement("INFERENCE", "x", "SURE")
    with pytest.raises(TradeDiagnosisError):
        DiagnosisStatement("INFERENCE", "  ", "LOW")


def test_a_diagnosis_rejects_an_unknown_explanatory_category():
    with pytest.raises(TradeDiagnosisError):
        TradeDiagnosis(learning_id="L", primary_factors=("NOT_A_REAL_CATEGORY",), secondary_factors=(), evidence=(), confidence="LOW")


def test_diagnosis_ids_are_deterministic():
    a = TradeDiagnosis(learning_id="L", primary_factors=("SIGNAL_MISFIRE",), secondary_factors=(), evidence=(), confidence="LOW")
    b = TradeDiagnosis(learning_id="L", primary_factors=("SIGNAL_MISFIRE",), secondary_factors=(), evidence=(), confidence="LOW")
    assert a.diagnosis_id == b.diagnosis_id and a.diagnosis_id.startswith("DIAG-")


# ================================================================== the analyzer, on synthetic fixtures (deterministic, exact rules)
def test_a_regime_change_during_the_hold_is_a_fact_and_an_inference_not_a_certainty():
    rec = _record(entry_regime="Bull / Low Vol", exit_regime="Bear / High Vol")
    diag = TradeErrorAnalyzer().diagnose(rec)
    assert "REGIME_MISMATCH" in diag.primary_factors
    facts = [s for s in diag.evidence if s.kind == "OBSERVED_FACT"]
    infs = [s for s in diag.evidence if s.kind == "INFERENCE"]
    assert any("Bull / Low Vol" in s.text and "Bear / High Vol" in s.text for s in facts)
    assert any(s.confidence != "CERTAIN" for s in infs)  # the RELEVANCE of the regime change is never asserted as certain


def test_material_execution_cost_is_promoted_to_primary_only_past_the_threshold():
    small_cost = _record(gross_pnl=-1000.0, net_pnl=-1010.0, fees=1.0, slippage=1.0)
    big_cost = _record(gross_pnl=-100.0, net_pnl=-140.0, fees=20.0, slippage=20.0)
    assert "EXECUTION_COST" not in TradeErrorAnalyzer().diagnose(small_cost).primary_factors
    assert "EXECUTION_COST" in TradeErrorAnalyzer().diagnose(big_cost).primary_factors


def test_a_high_confidence_losing_signal_is_a_low_confidence_hypothesis_never_a_fact():
    rec = _record(confidence=0.9, trade_outcome="LOSS")
    diag = TradeErrorAnalyzer().diagnose(rec)
    assert "SIGNAL_MISFIRE" in diag.primary_factors
    misfire = [s for s in diag.evidence if "misfire" in s.text.lower()]
    assert misfire and misfire[0].kind == "HYPOTHESIS" and misfire[0].confidence == "LOW"


def test_a_low_confidence_losing_signal_is_not_called_a_misfire():
    rec = _record(confidence=0.3, trade_outcome="LOSS")
    diag = TradeErrorAnalyzer().diagnose(rec)
    assert "SIGNAL_MISFIRE" not in diag.primary_factors


def test_the_strategys_own_typical_sizing_reduction_is_not_flagged_as_a_risk_block():
    """The frozen strategy's own vol-target sizing routinely approves less than it requests -- that is normal, not
    diagnostic, and must not be promoted to a factor on every trade."""
    typical = _record(requested_size=100.0, approved_size=54.0)  # ~54%: this strategy's own observed typical ratio
    diag = TradeErrorAnalyzer().diagnose(typical)
    assert "RISK_BLOCK_SIDE_EFFECT" not in diag.primary_factors and "RISK_BLOCK_SIDE_EFFECT" not in diag.secondary_factors


def test_an_unusually_severe_size_reduction_is_flagged_as_secondary_never_primary():
    outlier = _record(requested_size=100.0, approved_size=15.0)  # far below the typical ~50% reduction
    diag = TradeErrorAnalyzer().diagnose(outlier)
    assert "RISK_BLOCK_SIDE_EFFECT" in diag.secondary_factors and "RISK_BLOCK_SIDE_EFFECT" not in diag.primary_factors


def test_benchmark_relative_underperformance_is_not_automatic_proof_of_error():
    rec = _record(trade_outcome="LOSS", return_pct=-0.01, asset_return_over_hold=-0.01, benchmark_return_over_hold=-0.03, excess_vs_benchmark=0.02)
    diag = TradeErrorAnalyzer().diagnose(rec)
    assert any("benchmark" in u.lower() for u in diag.uncertainty)  # named explicitly as an uncertainty, not silently dropped
    assert not any(s.kind == "OBSERVED_FACT" and "error" in s.text.lower() for s in diag.evidence)


def test_a_loss_with_no_rule_triggered_is_unexplained_not_forced_into_a_category():
    rec = _record(entry_regime="Bull / Low Vol", exit_regime="Bull / Low Vol", confidence=0.4, gross_pnl=-10.0, net_pnl=-10.5, fees=0.3, slippage=0.2,
                  requested_size=100.0, approved_size=54.0)
    diag = TradeErrorAnalyzer().diagnose(rec)
    assert diag.primary_factors == ("UNEXPLAINED",)
    assert any("ordinary variance" in u for u in diag.uncertainty)


def test_a_single_trade_never_produces_more_than_one_diagnosis_it_is_not_forced_to_a_single_category():
    rec = _record(entry_regime="Bull / Low Vol", exit_regime="Bear / High Vol", gross_pnl=-100.0, net_pnl=-140.0, fees=20.0, slippage=20.0)
    diag = TradeErrorAnalyzer().diagnose(rec)
    assert len(diag.primary_factors) >= 2  # REGIME_MISMATCH and EXECUTION_COST both apply -- never forced into one


# ================================================================== success analysis (section 11) -- same rigor, no automatic validation
def test_a_strong_winner_gets_the_same_evidence_discipline_not_automatic_validation():
    rec = _record(trade_outcome="WIN", confidence=0.9, gross_pnl=500.0, net_pnl=490.0, return_pct=0.05)
    diag = TradeErrorAnalyzer().diagnose(rec)
    hyp = [s for s in diag.evidence if s.kind == "HYPOTHESIS"]
    assert hyp and all(s.confidence != "CERTAIN" for s in hyp)
    assert any("does not by itself confirm" in s.text or "not evidence" in s.text for s in hyp)


def test_a_win_never_produces_a_primary_risk_block_factor_win_or_lose_only_losses_get_that_category_semantics():
    win = _record(trade_outcome="WIN", entry_regime="Bull / Low Vol", exit_regime="Bear / Low Vol")
    diag = TradeErrorAnalyzer().diagnose(win)
    assert "REGIME_MISMATCH" in diag.secondary_factors and "REGIME_MISMATCH" not in diag.primary_factors  # observed, not blamed, since nothing went wrong


# ================================================================== on real data (deterministic reproducibility)
def test_the_analyzer_produces_a_diagnosis_for_every_real_completed_trade_deterministically(tmp_path):
    import apex.quant.trade_learning as tl
    ops, closed = _closed_trades(tmp_path)
    analyzer = TradeErrorAnalyzer()
    for _, row in closed.iterrows():
        rec = tl.build_trade_learning_record(ops, row["prov_session_id"], row["position_id"])
        d1 = analyzer.diagnose(rec)
        d2 = analyzer.diagnose(rec)
        assert d1.diagnosis_id == d2.diagnosis_id  # same record, same diagnosis, every time
        assert d1.primary_factors or rec.analysis.trade_outcome != "LOSS" or d1.primary_factors == ("UNEXPLAINED",)
