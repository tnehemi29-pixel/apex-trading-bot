"""Phase 18 -- the safety properties the rest of the phase exists to prove (sections 55-62): a single trade
outcome can never alter the active strategy, a hypothesis born from an observed period can never be evaluated
against that same period, and the full trades -> ... -> new frozen version chain leaves the active strategy
untouched until an explicit, named human approval."""

import pytest

from apex.quant.adaptive_hypothesis import AdaptiveHypothesisGenerator, HypothesisCooldownLedger
from apex.quant.learning_memory import LearningEpisodeStore, episode_lineage
from apex.quant.research_case import ResearchCaseStore
from apex.quant.research_factory import ResearchMemory
from apex.quant.shadow_adaptive import ActiveShadowMirror, build_scorecard, step_pair
from apex.quant.strategy_candidate import CandidateDiff, StrategyCandidateStore
from apex.quant.trade_diagnosis import TradeErrorAnalyzer
from apex.quant.trade_learning import EntryState, OutcomeState, PostTradeAnalysis, TradeLearningRecord
from apex.quant.trade_patterns import LearningWindowConfig, PatternDetector
from apex.regime.labeling import threshold_regime
from apex.research_lab import promotion as pm
from apex.research_lab.common import ActivationRejected, OOSLockedError
from apex.research_lab.datasets import OOSLockRegistry
from apex.research_lab.features import build_feature_matrix
from apex.research_lab.lifecycle import ModelState
from apex.research_lab.reproducibility import check_reproducibility
from apex.research_lab.spec import PeriodSpec
from tests.lab_flow import feed_shadow, start_shadow, supported_run


def _record(i: int, asset: str, session: str, factor_regime_pair=("Bull / Low Vol", "Bear / High Vol")) -> TradeLearningRecord:
    entry_regime, exit_regime = factor_regime_pair
    entry = EntryState(f"2024-0{1 + i % 9}-01T14:30:00+00:00", 100.0, 0.02, 0.02, 0.5, 0.02, entry_regime, 100.0, 50.0, "NORMAL", "buy", "APEX-V1", "m")
    outcome = OutcomeState(f"2024-0{1 + i % 9}-01T15:00:00+00:00", 99.0, exit_regime, "SIGNAL_REVERSAL", 10.0, -10.0, -11.0, -0.01, 3600.0, 0.5, 0.5)
    analysis = PostTradeAnalysis("LOSS", -0.01, None, None, None, None, None, None)
    return TradeLearningRecord(f"LEARN-{i}", f"pos{i}:cand{i}", session, asset, "ETF", "cfg-1", entry, outcome, analysis)


GOLDEN_TRADES = [_record(i, asset=f"TIC{i % 4}", session=f"SES-2024030{1 + i % 6}") for i in range(10)]


# ================================================================== a single trade cannot alter the active strategy
def test_a_single_losing_trade_cannot_alter_the_active_strategy():
    record = _record(0, asset="SPY", session="SES-20240301")
    diagnosis = TradeErrorAnalyzer().diagnose(record)
    pattern = next(p for p in PatternDetector().detect([record], [diagnosis]) if p.n_observations == 1)
    assert pattern.actionable is False  # one trade cannot clear the configured minimum-evidence thresholds

    import tempfile
    from pathlib import Path
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        memory = ResearchMemory(tmp_path / "mem.jsonl")
        cooldown = HypothesisCooldownLedger(tmp_path / "cd.jsonl")
        result = AdaptiveHypothesisGenerator(memory, cooldown).generate(pattern)
        assert result.outcome == "NOT_ACTIONABLE" and result.hypothesis is None
        assert memory.hypotheses() == []  # nothing was ever recorded -- the chain stopped at the pattern step


# ================================================================== feedback contamination: reuses the OOS lock registry verbatim
def test_a_hypothesis_born_from_an_observed_period_cannot_be_evaluated_against_that_same_period(tmp_path):
    registry = OOSLockRegistry(tmp_path / "oos_locks.jsonl")
    observed_period = PeriodSpec("2024-03-01", "2024-03-06")  # the window GOLDEN_TRADES' sessions actually fall in
    universe = ["TIC0", "TIC1", "TIC2", "TIC3"]
    registry.lock(observed_period, universe, locked_by="prospective_system", reason="the live paper window these trades were observed in")

    # a candidate/experiment derived from this pattern must not be FIT or SELECTED against the same locked window
    with pytest.raises(OOSLockedError):
        registry.assert_period_usable(observed_period, universe, purpose="FITTING", experiment_id="EXP-hypothetical")
    with pytest.raises(OOSLockedError):
        registry.assert_period_usable(observed_period, universe, purpose="THRESHOLD_SELECTION", experiment_id="EXP-hypothetical")

    # only EVALUATION of an already-frozen model may touch it, and every access is recorded
    registry.assert_period_usable(observed_period, universe, purpose="EVALUATION", experiment_id="EXP-hypothetical")
    lock_id = registry.locks()[0]["lock_id"]
    assert registry.evaluation_count(lock_id) == 1


# ================================================================== the golden learning episode: known, reproducible lineage
def test_the_golden_learning_episode_has_a_deterministic_reproducible_lineage(tmp_path):
    diagnoses = [TradeErrorAnalyzer().diagnose(r) for r in GOLDEN_TRADES]
    detector = PatternDetector(LearningWindowConfig(min_pattern_observations=5, min_unique_sessions=3, min_unique_trades=5, min_unique_assets=2))
    patterns = detector.detect(GOLDEN_TRADES, diagnoses)
    regime_pattern = next(p for p in patterns if p.dimension == "category=REGIME_MISMATCH")
    assert regime_pattern.actionable is True and regime_pattern.n_observations == 10 and regime_pattern.n_unique_assets == 4

    # rerunning detection from scratch reproduces the identical pattern_id -- the lineage's own root is deterministic
    patterns_again = detector.detect(GOLDEN_TRADES, diagnoses)
    regime_pattern_again = next(p for p in patterns_again if p.dimension == "category=REGIME_MISMATCH")
    assert regime_pattern_again.pattern_id == regime_pattern.pattern_id

    episodes = LearningEpisodeStore(tmp_path / "episodes.jsonl")
    diag_by_learning_id = {d.learning_id: d for d in diagnoses}
    by_trade_id = {r.trade_id: r for r in GOLDEN_TRADES}
    matching = [by_trade_id[tid] for tid in regime_pattern.trade_ids]
    episode = episodes.open_episode(regime_pattern.pattern_id, [r.learning_id for r in matching], [diag_by_learning_id[r.learning_id].diagnosis_id for r in matching])
    assert episode.status == "PATTERN_LINKED" and len(episode.trade_learning_ids) == 10

    memory, cooldown = ResearchMemory(tmp_path / "mem.jsonl"), HypothesisCooldownLedger(tmp_path / "cd.jsonl")
    hyp_result = AdaptiveHypothesisGenerator(memory, cooldown).generate(regime_pattern)
    assert hyp_result.outcome == "GENERATED"
    episode = episodes.link_hypothesis(episode.episode_id, hyp_result.hypothesis.hypothesis_id)
    assert episode.status == "HYPOTHESIS_LINKED"

    candidates = StrategyCandidateStore(tmp_path / "candidates.jsonl")
    diff = CandidateDiff("REGIME_RULE_CHANGE", "regime_gate.hold_through_transition", False, True)
    candidate = candidates.open_candidate(hyp_result.hypothesis.hypothesis_id, "v1-model", "STRATEGY_CHANGE", diff,
                                         hyp_result.hypothesis.expected_mechanism, ["model", "regime"], "MODERATE")
    assert candidate.hypothesis_id == hyp_result.hypothesis.hypothesis_id

    cases = ResearchCaseStore(tmp_path / "cases.jsonl")
    case = cases.open_case(hypothesis_id=hyp_result.hypothesis.hypothesis_id)
    episode = episodes.link_case(episode.episode_id, case.case_id)
    assert episode.status == "CASE_LINKED"

    lineage = episode_lineage(None, episode, cases, memory)
    assert lineage["pattern_id"] == regime_pattern.pattern_id
    assert lineage["downstream"] == [{"stage": "HYPOTHESIS", "ref_id": hyp_result.hypothesis.hypothesis_id, "found": True,
                                      "summary": next(h for h in memory.hypotheses() if h["hypothesis_id"] == hyp_result.hypothesis.hypothesis_id)}]


# ================================================================== end-to-end: active strategy unchanged until explicit approval
def test_the_full_chain_leaves_the_active_strategy_untouched_until_explicit_approval(tmp_path):
    diagnoses = [TradeErrorAnalyzer().diagnose(r) for r in GOLDEN_TRADES]
    detector = PatternDetector(LearningWindowConfig(min_pattern_observations=5, min_unique_sessions=3, min_unique_trades=5, min_unique_assets=2))
    pattern = next(p for p in detector.detect(GOLDEN_TRADES, diagnoses) if p.dimension == "category=REGIME_MISMATCH")
    memory, cooldown = ResearchMemory(tmp_path / "mem.jsonl"), HypothesisCooldownLedger(tmp_path / "cd.jsonl")
    hyp_result = AdaptiveHypothesisGenerator(memory, cooldown).generate(pattern)
    candidates = StrategyCandidateStore(tmp_path / "candidates.jsonl")
    diff = CandidateDiff("REGIME_RULE_CHANGE", "regime_gate.hold_through_transition", False, True)
    candidate = candidates.open_candidate(hyp_result.hypothesis.hypothesis_id, "v1-model", "STRATEGY_CHANGE", diff, hyp_result.hypothesis.expected_mechanism,
                                         ["model", "regime"], "MODERATE")

    ctx, exp, runner, _out, source = supported_run(tmp_path / "lab")
    baseline = ctx.versions.active_version("APEX-V1")
    assert baseline.model_version == "v1-model"
    candidates.link_model_version(candidate.candidate_id, exp.spec.candidate_model_version)

    # RESEARCH -> SHADOW: still no change to the active strategy
    start_shadow(ctx, exp)
    sr = feed_shadow(ctx, exp, runner, source, n=4)
    assert ctx.versions.active_version("APEX-V1").model_version == "v1-model"

    # Phase 18's own shadow-adaptive comparison, using the SAME governance-gated ShadowRunner
    mirror = ActiveShadowMirror("v1-model", ctx.shadow)
    t = exp.spec.asset_universe[0]
    f = source.frames[t]
    feats = build_feature_matrix(exp.spec.challenger.feature_set, f)
    k = int(f.index.searchsorted(exp.spec.oos_period.end_ts))
    hist_close = f["close"].iloc[: k + 1]
    regime = threshold_regime(hist_close, 20, 20).iloc[-1]
    step_pair(mirror, sr, t, hist_close, exp.spec.challenger.cost_bps, active_target_position=0.1, features=feats.iloc[: k + 1], regime=regime)
    scorecard = build_scorecard(ctx.shadow, "v1-model", exp.spec.candidate_model_version)
    assert scorecard.active["model_version"] == "v1-model" and scorecard.candidate["model_version"] == exp.spec.candidate_model_version
    assert ctx.versions.active_version("APEX-V1").model_version == "v1-model"  # still unchanged after the comparison

    # SHADOW -> PROMOTION_PENDING: still no change
    assert check_reproducibility(runner, exp.experiment_id).verdict == "REPRODUCIBLE"
    gate = pm.request_promotion(ctx, exp.experiment_id, exp.spec.candidate_model_version, "gate-bot")
    assert gate.passed and ctx.versions.get(exp.spec.candidate_model_version).state == ModelState.PROMOTION_PENDING
    assert ctx.versions.active_version("APEX-V1").model_version == "v1-model"
    with pytest.raises(ActivationRejected):
        pm.approve(ctx, exp.spec.candidate_model_version, "research_runner", "auto", "cfg-1", "APEX-V2", exp.experiment_id)  # automated actor refused
    assert ctx.versions.active_version("APEX-V1").model_version == "v1-model"

    # the ONLY step that changes anything: an explicit, named human approval
    pm.approve(ctx, exp.spec.candidate_model_version, "nehemiah", "regime-transition pattern addressed; shadow period clean", "cfg-1", "APEX-V2", exp.experiment_id)
    assert ctx.versions.active_version("APEX-V1").model_version == exp.spec.candidate_model_version
    assert ctx.versions.get("v1-model").state == ModelState.SUPERSEDED


# ================================================================== continuous multi-session simulation (section 62)
def _varied_record(i: int) -> TradeLearningRecord:
    """Wins, losses, multiple regimes, multiple assets, multiple explanatory factors, spread over many sessions --
    a stress test of the full observation -> pattern -> hypothesis loop's stability over time, not a single tidy case."""
    assets = ["SPY", "IWM", "TLT", "IEF", "XLF"]
    regimes = ["Bull / Low Vol", "Bear / High Vol", "Neutral / Moderate Vol"]
    asset, entry_regime, exit_regime = assets[i % 5], regimes[i % 3], regimes[(i + 1) % 3]
    win = i % 3 == 0
    confidence = 0.9 if i % 4 == 0 else 0.3
    cost = 5.0 if i % 7 == 0 else 0.5
    size_ratio = 0.1 if i % 11 == 0 else 0.5  # occasionally an outlier size reduction
    net_pnl = 50.0 if win else -50.0
    entry = EntryState(f"2024-{1 + i % 9:02d}-{1 + i % 27:02d}T14:30:00+00:00", 100.0, 0.02, 0.02, confidence, 0.02, entry_regime, 100.0, 100.0 * size_ratio,
                       "NORMAL", "buy", "APEX-V1", "m")
    outcome = OutcomeState(f"2024-{1 + i % 9:02d}-{1 + i % 27:02d}T15:00:00+00:00", 99.0, exit_regime, "SIGNAL_REVERSAL", 10.0, net_pnl, net_pnl - cost, 0.01 if win else -0.01,
                           3600.0, cost / 2, cost / 2)
    analysis = PostTradeAnalysis("WIN" if win else "LOSS", 0.01 if win else -0.01, None, None, None, None, None, None)
    return TradeLearningRecord(f"LEARN-sim-{i}", f"possim{i}:candsim{i}", f"SES-2024{1 + i % 9:02d}{1 + i % 27:02d}", asset, "ETF", "cfg-1", entry, outcome, analysis)


def test_a_continuous_multi_session_simulation_remains_stable_and_never_floods_the_queue(tmp_path):
    """~150 trades arriving in batches of 10 (simulating 15 successive sessions), run through the full
    diagnose -> detect -> generate loop each time on the cumulative history. Nothing here may raise, and the
    number of hypotheses actually GENERATED must stay small relative to the number of trades and patterns
    considered -- the cooldown and family-throttle mechanisms are what keep the queue from flooding."""
    memory, cooldown = ResearchMemory(tmp_path / "mem.jsonl"), HypothesisCooldownLedger(tmp_path / "cd.jsonl")
    generator = AdaptiveHypothesisGenerator(memory, cooldown, min_new_observations=15)
    detector = PatternDetector(LearningWindowConfig(min_pattern_observations=5, min_unique_sessions=3, min_unique_trades=5, min_unique_assets=2))
    analyzer = TradeErrorAnalyzer()

    from apex.quant.adaptive_hypothesis import OUTCOMES

    all_records: list[TradeLearningRecord] = []
    total_generated = 0
    total_considered = 0
    for batch in range(15):
        all_records.extend(_varied_record(batch * 10 + j) for j in range(10))
        all_diagnoses = [analyzer.diagnose(r) for r in all_records]  # cumulative history re-diagnosed fresh each batch, exactly like real usage
        patterns = detector.detect(all_records, all_diagnoses)
        results = generator.generate_batch(patterns)
        assert all(r.outcome in OUTCOMES for r in results)  # every outcome is one this system defines -- nothing raised, nothing unrecognized
        total_considered += len(results)
        total_generated += sum(1 for r in results if r.outcome == "GENERATED")

    assert total_considered > 0
    assert total_generated < total_considered  # the throttles actually engaged at least once across 15 batches
    assert len(memory.hypotheses()) == total_generated  # ResearchMemory's own count agrees with what was reported -- no silent double-recording
