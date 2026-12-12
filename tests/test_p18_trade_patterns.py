"""Phase 18 -- pattern detection (sections 14-19). A pattern is `actionable` only once it clears every
configured minimum-evidence threshold; stationarity reuses Phase 8's own PSI+KS drift primitive and is reported,
never used to silently override a threshold."""

import pandas as pd
import pytest

from apex.quant.trade_diagnosis import TradeDiagnosis, DiagnosisStatement
from apex.quant.trade_learning import EntryState, OutcomeState, PostTradeAnalysis, TradeLearningRecord
from apex.quant.trade_patterns import (DEFAULT_WINDOW_CONFIG, LearningWindowConfig, PatternDetector, TradePattern, TradePatternError, TradePatternStore)
from apex.research_lab.drift import DriftConfig
from tests.p11_fixtures import make_deploy_env, prospective_system, run_days


class Sink:
    def send(self, p):
        return type("R", (), {"status": "SYNCED", "attempts": 1, "error": None})()


def _record(i: int, *, regime="Bull / Low Vol", asset_class="ETF", asset="SPY", session=None, outcome="LOSS", net_pnl=-10.0,
           exit_ts=None) -> TradeLearningRecord:
    exit_ts = exit_ts or f"2024-03-{1 + i % 28:02d}T15:00:00+00:00"
    session = session or f"SES-2024030{1 + i % 6}"
    entry = EntryState(f"2024-03-01T14:30:00+00:00", 100.0, 0.02, 0.02, 0.5, 0.02, regime, 100.0, 50.0, "NORMAL", "buy", "APEX-V1", "m")
    outcome_s = OutcomeState(exit_ts, 99.0, regime, "X", 10.0, net_pnl, net_pnl - 1.0, -0.01, 3600.0, 0.5, 0.5)
    analysis = PostTradeAnalysis(outcome, -0.01, None, None, None, None, None, None)
    return TradeLearningRecord(f"LEARN-{i}", f"pos{i}:cand{i}", session, asset, asset_class, "cfg", entry, outcome_s, analysis)


def _diag(rec: TradeLearningRecord, primary=("REGIME_MISMATCH",)) -> TradeDiagnosis:
    return TradeDiagnosis(learning_id=rec.learning_id, primary_factors=tuple(primary), secondary_factors=(),
                          evidence=(DiagnosisStatement("OBSERVED_FACT", "x", "CERTAIN"),), confidence="MODERATE")


# ================================================================== schema / validation
def test_condition_must_lead_with_a_valid_explanatory_category():
    with pytest.raises(TradePatternError):
        TradePattern("PAT-x", "d", (("not_a_category", "X"),), (), (), (), 1, 1, 1, 1, 0.5, 0.0, True, "INSUFFICIENT_DATA")


def test_win_rate_must_be_a_fraction():
    with pytest.raises(TradePatternError):
        TradePattern("PAT-x", "d", (("explanatory_category", "REGIME_MISMATCH"),), (), (), (), 1, 1, 1, 1, 1.5, 0.0, True, "INSUFFICIENT_DATA")


def test_unique_counts_cannot_exceed_total_observations():
    with pytest.raises(TradePatternError):
        TradePattern("PAT-x", "d", (("explanatory_category", "REGIME_MISMATCH"),), (), (), (), 1, 5, 1, 1, 0.5, 0.0, True, "INSUFFICIENT_DATA")


# ================================================================== minimum-evidence gating
def test_a_pattern_below_threshold_is_not_actionable_even_though_it_was_detected():
    records = [_record(i, session=f"SES-2024030{i+1}", asset=f"TIC{i}") for i in range(2)]  # only 2 observations
    diagnoses = [_diag(r) for r in records]
    detector = PatternDetector(LearningWindowConfig(min_pattern_observations=5, min_unique_sessions=3, min_unique_trades=5, min_unique_assets=2))
    patterns = {p.dimension: p for p in detector.detect(records, diagnoses)}
    assert patterns["category=REGIME_MISMATCH"].actionable is False
    assert patterns["category=REGIME_MISMATCH"].n_observations == 2


def test_a_pattern_clearing_every_threshold_is_actionable():
    records = [_record(i, session=f"SES-2024030{1 + i % 6}", asset=f"TIC{i % 3}") for i in range(8)]
    diagnoses = [_diag(r) for r in records]
    detector = PatternDetector(LearningWindowConfig(min_pattern_observations=5, min_unique_sessions=3, min_unique_trades=5, min_unique_assets=2))
    patterns = {p.dimension: p for p in detector.detect(records, diagnoses)}
    p = patterns["category=REGIME_MISMATCH"]
    assert p.actionable is True and p.n_observations == 8 and p.n_unique_sessions == 6 and p.n_unique_assets == 3


def test_meeting_the_observation_count_alone_from_one_session_is_not_enough():
    """8 observations, but all from ONE session and ONE asset -- must not be actionable despite the raw count."""
    records = [_record(i, session="SES-20240301", asset="SPY") for i in range(8)]
    diagnoses = [_diag(r) for r in records]
    detector = PatternDetector(LearningWindowConfig(min_pattern_observations=5, min_unique_sessions=3, min_unique_trades=5, min_unique_assets=2))
    patterns = {p.dimension: p for p in detector.detect(records, diagnoses)}
    p = patterns["category=REGIME_MISMATCH"]
    assert p.n_observations == 8 and p.actionable is False  # session/asset diversity thresholds not cleared


# ================================================================== dimension combinations
def test_patterns_are_also_built_by_regime_and_asset_class_never_a_derived_regime():
    records = [_record(i, regime="Bull / Low Vol" if i % 2 == 0 else "Bear / High Vol", asset_class="ETF" if i % 2 == 0 else "EQUITY",
                       session=f"SES-2024030{1 + i % 6}", asset=f"TIC{i % 3}") for i in range(8)]
    diagnoses = [_diag(r) for r in records]
    patterns = {p.dimension: p for p in PatternDetector().detect(records, diagnoses)}
    assert "category=REGIME_MISMATCH+entry_regime=Bull / Low Vol" in patterns
    assert "category=REGIME_MISMATCH+asset_class=EQUITY" in patterns
    # every value used comes straight from the record's own already-recorded fields, not a clustering of outcomes
    for p in patterns.values():
        for k, v in p.condition[1:]:
            assert k in ("entry_regime", "asset_class")


def test_a_trade_with_no_diagnosis_for_a_category_never_joins_that_patterns_evidence():
    records = [_record(0)]
    diagnoses = [_diag(records[0], primary=("EXECUTION_COST",))]  # not REGIME_MISMATCH
    patterns = {p.dimension: p for p in PatternDetector(LearningWindowConfig(1, 1, 1, 1)).detect(records, diagnoses)}
    assert "category=REGIME_MISMATCH" not in patterns
    assert patterns["category=EXECUTION_COST"].n_observations == 1


# ================================================================== stationarity (reuses Phase 8's own PSI+KS)
def test_too_few_observations_in_a_window_never_forces_a_stationarity_verdict():
    records = [_record(i, session=f"SES-2024030{1 + i % 6}", asset=f"TIC{i % 3}") for i in range(8)]
    diagnoses = [_diag(r) for r in records]
    p = {p.dimension: p for p in PatternDetector().detect(records, diagnoses)}["category=REGIME_MISMATCH"]
    assert p.stationarity_status == "INSUFFICIENT_DATA"


def test_stationarity_reports_ok_once_both_windows_clear_the_configured_min_obs():
    """40 matching trades: net_pnl is IDENTICAL across the whole series, so a real drift check should find no
    drift once it actually runs (rather than merely checking that some computation happened)."""
    records = [_record(i, session=f"SES-{20240301 + i}", asset=f"TIC{i % 4}", net_pnl=-10.0,
                       exit_ts=f"2024-03-{1 + i:02d}T15:00:00+00:00" if i < 28 else f"2024-04-{1 + i - 28:02d}T15:00:00+00:00") for i in range(40)]
    diagnoses = [_diag(r) for r in records]
    cfg = LearningWindowConfig(recent_n=15, medium_n=30, long_n=40, min_pattern_observations=5, min_unique_sessions=1, min_unique_trades=1, min_unique_assets=1)
    detector = PatternDetector(cfg, drift_config=DriftConfig(min_obs=10))
    p = {p.dimension: p for p in detector.detect(records, diagnoses)}["category=REGIME_MISMATCH"]
    assert p.stationarity_status == "OK"
    assert p.stationarity["recent_vs_medium"]["status"] == "OK"
    assert p.stationarity["recent_vs_medium"]["drifted"] is False  # identical net_pnl across the whole series


def test_non_stationarity_is_recorded_but_does_not_override_an_actionable_verdict():
    """A pattern can be BOTH actionable (enough diverse evidence) and flagged as drifting across windows --
    the two questions are answered independently, not conflated into one gate."""
    records = ([_record(i, session=f"SES-{20240301 + i}", asset=f"TIC{i % 4}", net_pnl=-10.0,
                        exit_ts=f"2024-03-{1 + i:02d}T15:00:00+00:00") for i in range(20)]
              + [_record(i, session=f"SES-{20240401 + i}", asset=f"TIC{i % 4}", net_pnl=-500.0,
                        exit_ts=f"2024-04-{1 + i - 20:02d}T15:00:00+00:00") for i in range(20, 40)])
    diagnoses = [_diag(r) for r in records]
    cfg = LearningWindowConfig(recent_n=15, medium_n=30, long_n=40, min_pattern_observations=5, min_unique_sessions=1, min_unique_trades=1, min_unique_assets=1)
    detector = PatternDetector(cfg, drift_config=DriftConfig(min_obs=10))
    p = {p.dimension: p for p in detector.detect(records, diagnoses)}["category=REGIME_MISMATCH"]
    assert p.actionable is True
    assert p.stationarity["recent_vs_medium"]["drifted"] is True


# ================================================================== store
def test_the_store_is_idempotent_by_pattern_id_and_filters_actionable(tmp_path):
    records = [_record(i, session=f"SES-2024030{1 + i % 6}", asset=f"TIC{i % 3}") for i in range(8)]
    diagnoses = [_diag(r) for r in records]
    patterns = PatternDetector().detect(records, diagnoses)
    store = TradePatternStore(tmp_path / "patterns.jsonl")
    for p in patterns:
        assert store.record(p) is True
    for p in patterns:
        assert store.record(p) is False  # idempotent
    assert len(store.all()) == len(patterns)
    assert all(r["actionable"] for r in store.actionable())


# ================================================================== on real data
def test_pattern_detection_runs_end_to_end_on_every_real_completed_trade(tmp_path):
    import apex.quant.trade_learning as tl
    from apex.quant.trade_diagnosis import TradeErrorAnalyzer
    ops, market, dep, svc = make_deploy_env(tmp_path, 6)
    system = prospective_system(ops, market, svc, sinks=Sink())
    run_days(system, market, 6)
    closed = pd.read_csv(ops.paper_dir / "stores" / "closed_trades.csv")
    records = [tl.build_trade_learning_record(ops, row["prov_session_id"], row["position_id"]) for _, row in closed.iterrows()]
    diagnoses = [TradeErrorAnalyzer().diagnose(r) for r in records]
    patterns = PatternDetector(LearningWindowConfig(min_pattern_observations=1, min_unique_sessions=1, min_unique_trades=1, min_unique_assets=1)).detect(records, diagnoses)
    assert len(patterns) > 0
    for p in patterns:
        assert p.n_observations >= 1 and p.stationarity_status in ("OK", "INSUFFICIENT_DATA")
