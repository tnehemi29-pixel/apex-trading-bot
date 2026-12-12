"""Phase 18 -- turning an actionable pattern into research without flooding the queue (sections 23, 37-42). Uses
Phase 14's OWN StructuredHypothesis and classify_hypothesis -- no second schema, no second duplicate detector."""

import pandas as pd
import pytest

from apex.quant.adaptive_hypothesis import (AdaptiveHypothesisError, AdaptiveHypothesisGenerator, HypothesisCooldownLedger, HypothesisResult,
                                            rank_patterns_for_research)
from apex.quant.research_factory import ResearchMemory
from apex.quant.trade_diagnosis import TradeErrorAnalyzer
from apex.quant.trade_patterns import LearningWindowConfig, PatternDetector, TradePattern
from tests.p11_fixtures import make_deploy_env, prospective_system, run_days


class Sink:
    def send(self, p):
        return type("R", (), {"status": "SYNCED", "attempts": 1, "error": None})()


def _pattern(pattern_id, factor="EXECUTION_COST", dim=(), n_obs=8, n_sessions=6, n_assets=3, actionable=True, win_rate=0.5, avg_pnl=-10.0) -> TradePattern:
    condition = (("explanatory_category", factor),) + dim
    return TradePattern(pattern_id, f"category={factor}" + "".join(f"+{k}={v}" for k, v in dim), condition, (), (), (), n_obs, n_sessions, n_obs, n_assets,
                        win_rate, avg_pnl, actionable, "INSUFFICIENT_DATA")


# ================================================================== schema
def test_a_generated_result_must_carry_its_hypothesis():
    with pytest.raises(AdaptiveHypothesisError):
        HypothesisResult("PAT-1", None, "GENERATED")


def test_an_unknown_outcome_is_rejected():
    with pytest.raises(AdaptiveHypothesisError):
        HypothesisResult("PAT-1", None, "MAYBE")


# ================================================================== ranking is never by P&L
def test_ranking_never_uses_pnl_or_win_rate():
    a = _pattern("PAT-a", n_obs=20, n_sessions=10, n_assets=5, avg_pnl=-9999.0, win_rate=0.0)  # huge loss, terrible win rate
    b = _pattern("PAT-b", n_obs=6, n_sessions=3, n_assets=2, avg_pnl=1.0, win_rate=1.0)  # tiny win, perfect win rate
    ranked = rank_patterns_for_research([b, a])
    assert ranked[0].pattern_id == "PAT-a"  # wins purely on evidence breadth, despite the worse P&L and win rate


def test_a_non_actionable_pattern_is_never_ranked_above_an_actionable_one():
    actionable = _pattern("PAT-a", n_obs=5, n_sessions=2, n_assets=1, actionable=True)
    not_actionable = _pattern("PAT-b", n_obs=100, n_sessions=50, n_assets=20, actionable=False)
    ranked = rank_patterns_for_research([not_actionable, actionable])
    assert ranked[0].pattern_id == "PAT-a"


# ================================================================== generation gating
def test_a_non_actionable_pattern_never_generates_a_hypothesis(tmp_path):
    gen = AdaptiveHypothesisGenerator(ResearchMemory(tmp_path / "mem.jsonl"), HypothesisCooldownLedger(tmp_path / "cd.jsonl"))
    r = gen.generate(_pattern("PAT-1", actionable=False))
    assert r.outcome == "NOT_ACTIONABLE" and r.hypothesis is None


def test_unexplained_has_no_mapped_category_and_never_generates_a_hypothesis(tmp_path):
    gen = AdaptiveHypothesisGenerator(ResearchMemory(tmp_path / "mem.jsonl"), HypothesisCooldownLedger(tmp_path / "cd.jsonl"))
    r = gen.generate(_pattern("PAT-1", factor="UNEXPLAINED"))
    assert r.outcome == "NO_MAPPED_FACTOR" and r.hypothesis is None


def test_a_generated_hypothesis_is_phase_14s_own_structuredhypothesis_type(tmp_path):
    gen = AdaptiveHypothesisGenerator(ResearchMemory(tmp_path / "mem.jsonl"), HypothesisCooldownLedger(tmp_path / "cd.jsonl"))
    r = gen.generate(_pattern("PAT-1"))
    assert r.outcome == "GENERATED"
    from apex.quant.research_factory import StructuredHypothesis
    assert isinstance(r.hypothesis, StructuredHypothesis)


# ================================================================== per-pattern cooldown
def test_a_pattern_cannot_regenerate_until_enough_new_observations_accumulate(tmp_path):
    memory, cooldown = ResearchMemory(tmp_path / "mem.jsonl"), HypothesisCooldownLedger(tmp_path / "cd.jsonl")
    gen = AdaptiveHypothesisGenerator(memory, cooldown, min_new_observations=10)
    first = gen.generate(_pattern("PAT-1", n_obs=8))
    assert first.outcome == "GENERATED"
    still_cooling = gen.generate(_pattern("PAT-1", n_obs=10))  # only +2 new observations
    assert still_cooling.outcome == "COOLING_DOWN"


def test_once_cooldown_clears_an_unchanged_idea_is_still_recognized_as_duplicate_not_reminted(tmp_path):
    """Cooldown and duplicate detection are complementary, not redundant: cooldown limits how OFTEN a pattern may
    attempt to generate; duplicate detection independently limits what gets minted as a NEW idea even once an
    attempt is allowed through. More observations for the same pattern/factor produce near-identical wording, so
    the correct outcome past cooldown is still SUPPRESSED_DUPLICATE -- the idea is already known, only its support
    grew, and growing support for an existing hypothesis is recorded as an outcome on it, not a second hypothesis."""
    memory, cooldown = ResearchMemory(tmp_path / "mem.jsonl"), HypothesisCooldownLedger(tmp_path / "cd.jsonl")
    gen = AdaptiveHypothesisGenerator(memory, cooldown, min_new_observations=10)
    first = gen.generate(_pattern("PAT-1", n_obs=8))
    assert first.outcome == "GENERATED"
    past_cooldown = gen.generate(_pattern("PAT-1", n_obs=20))  # +12 new observations, past the threshold
    assert past_cooldown.outcome == "SUPPRESSED_DUPLICATE"
    assert len(memory.hypotheses()) == 1


# ================================================================== duplicate detection (reuses Phase 14.5 verbatim)
def test_a_near_identical_hypothesis_is_suppressed_as_duplicate_not_redrafted(tmp_path):
    memory, cooldown = ResearchMemory(tmp_path / "mem.jsonl"), HypothesisCooldownLedger(tmp_path / "cd.jsonl")
    gen = AdaptiveHypothesisGenerator(memory, cooldown, min_new_observations=1)
    a = gen.generate(_pattern("PAT-1", factor="EXECUTION_COST", n_obs=8, n_sessions=6, n_assets=3))
    assert a.outcome == "GENERATED"
    # a different pattern_id, but same factor/dimension/evidence shape -> near-identical wording -> DUPLICATE
    b = gen.generate(_pattern("PAT-2", factor="EXECUTION_COST", n_obs=8, n_sessions=6, n_assets=3))
    assert b.outcome == "SUPPRESSED_DUPLICATE" and b.classification == "DUPLICATE"
    assert len(memory.hypotheses()) == 1  # the duplicate was never recorded


# ================================================================== family throttling
def test_only_one_pattern_per_family_is_drafted_per_batch_the_rest_are_throttled(tmp_path):
    memory, cooldown = ResearchMemory(tmp_path / "mem.jsonl"), HypothesisCooldownLedger(tmp_path / "cd.jsonl")
    gen = AdaptiveHypothesisGenerator(memory, cooldown, min_new_observations=1)
    broad = _pattern("PAT-broad", factor="REGIME_MISMATCH", n_obs=20, n_sessions=10, n_assets=5)
    narrow = _pattern("PAT-narrow", factor="REGIME_MISMATCH", dim=(("entry_regime", "Bull / Low Vol"),), n_obs=5, n_sessions=3, n_assets=2)
    other_family = _pattern("PAT-other", factor="EXECUTION_COST", n_obs=8, n_sessions=4, n_assets=2)
    results = {r.pattern_id: r for r in gen.generate_batch([narrow, broad, other_family])}
    assert results["PAT-broad"].outcome == "GENERATED"  # higher evidence breadth wins the family slot
    assert results["PAT-narrow"].outcome == "FAMILY_THROTTLED"
    assert results["PAT-other"].outcome == "GENERATED"  # a different family is unaffected


# ================================================================== on real data
def test_generate_batch_runs_end_to_end_on_real_actionable_patterns(tmp_path):
    import apex.quant.trade_learning as tl
    ops, market, dep, svc = make_deploy_env(tmp_path, 6)
    system = prospective_system(ops, market, svc, sinks=Sink())
    run_days(system, market, 6)
    closed = pd.read_csv(ops.paper_dir / "stores" / "closed_trades.csv")
    records = [tl.build_trade_learning_record(ops, row["prov_session_id"], row["position_id"]) for _, row in closed.iterrows()]
    diagnoses = [TradeErrorAnalyzer().diagnose(r) for r in records]
    patterns = PatternDetector(LearningWindowConfig(1, 1, 1, 1)).detect(records, diagnoses)
    memory, cooldown = ResearchMemory(tmp_path / "mem.jsonl"), HypothesisCooldownLedger(tmp_path / "cd.jsonl")
    gen = AdaptiveHypothesisGenerator(memory, cooldown)
    results = gen.generate_batch(patterns)
    assert len(results) == len(patterns)
    generated = [r for r in results if r.outcome == "GENERATED"]
    assert len(generated) > 0
    families = [r.hypothesis.parent_experiment for r in generated]  # sanity: no crash reading hypothesis fields
    assert len(families) == len(generated)
    # at most one GENERATED per distinct leading explanatory-category family
    by_id = {p.pattern_id: p for p in patterns}
    seen = [by_id[r.pattern_id].condition[0][1] for r in generated]
    assert len(seen) == len(set(seen))
