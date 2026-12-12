"""Phase 18 -- a proposed strategy change as one atomic diff (sections 24-27). RETRAINING vs STRATEGY_CHANGE is
enforced structurally; this module has no path to model activation, only to ModelState.RESEARCH."""

import inspect

import pytest

from apex.quant.strategy_candidate import (CandidateDiff, StrategyCandidate, StrategyCandidateError, StrategyCandidateStore, materialize_research_version)
from apex.research_lab.lifecycle import ModelState, ModelVersionRegistry


def _diff(**kw):
    base = dict(kind="THRESHOLD_CHANGE", target="momentum.entry_threshold", previous_value=0.02, new_value=0.03)
    base.update(kw)
    return CandidateDiff(**base)


# ================================================================== CandidateDiff schema
def test_a_diff_must_actually_change_something():
    with pytest.raises(StrategyCandidateError):
        _diff(new_value=0.02)  # same as previous_value


def test_a_diff_needs_a_real_target_and_kind():
    with pytest.raises(StrategyCandidateError):
        _diff(target="  ")
    with pytest.raises(StrategyCandidateError):
        _diff(kind="NOT_A_REAL_KIND")


# ================================================================== RETRAINING vs STRATEGY_CHANGE, structurally enforced
def test_a_retraining_candidate_must_carry_a_retrain_only_diff():
    with pytest.raises(StrategyCandidateError):
        StrategyCandidate("C1", "HYP-1", "APEX-V1-base", "RETRAINING", _diff(kind="THRESHOLD_CHANGE"), "x", ("model",), "LOW")
    ok = StrategyCandidate("C1", "HYP-1", "APEX-V1-base", "RETRAINING", _diff(kind="RETRAIN_ONLY", target="fit_window", previous_value="90d", new_value="120d"),
                           "more recent data may improve calibration", ("model",), "LOW")
    assert ok.kind == "RETRAINING"


def test_a_strategy_change_candidate_cannot_carry_a_retrain_only_diff():
    with pytest.raises(StrategyCandidateError):
        StrategyCandidate("C1", "HYP-1", "APEX-V1-base", "STRATEGY_CHANGE", _diff(kind="RETRAIN_ONLY", target="fit_window", previous_value="90d", new_value="120d"),
                          "x", ("model",), "LOW")


def test_an_unknown_candidate_kind_or_risk_level_is_rejected():
    with pytest.raises(StrategyCandidateError):
        StrategyCandidate("C1", "HYP-1", "APEX-V1-base", "NOT_A_REAL_KIND", _diff(), "x", ("model",), "LOW")
    with pytest.raises(StrategyCandidateError):
        StrategyCandidate("C1", "HYP-1", "APEX-V1-base", "STRATEGY_CHANGE", _diff(), "x", ("model",), "EXTREME")


def test_a_candidate_must_name_its_hypothesis_parent_version_and_affected_components():
    with pytest.raises(StrategyCandidateError):
        StrategyCandidate("C1", "", "APEX-V1-base", "STRATEGY_CHANGE", _diff(), "x", ("model",), "LOW")
    with pytest.raises(StrategyCandidateError):
        StrategyCandidate("C1", "HYP-1", "", "STRATEGY_CHANGE", _diff(), "x", ("model",), "LOW")
    with pytest.raises(StrategyCandidateError):
        StrategyCandidate("C1", "HYP-1", "APEX-V1-base", "STRATEGY_CHANGE", _diff(), "x", (), "LOW")


# ================================================================== store
def test_opening_the_identical_proposal_twice_is_idempotent(tmp_path):
    store = StrategyCandidateStore(tmp_path / "candidates.jsonl")
    a = store.open_candidate("HYP-1", "APEX-V1-base", "STRATEGY_CHANGE", _diff(), "x", ["model"], "LOW")
    b = store.open_candidate("HYP-1", "APEX-V1-base", "STRATEGY_CHANGE", _diff(), "x", ["model"], "LOW")
    assert a.candidate_id == b.candidate_id and len(store.all()) == 1


def test_a_different_diff_produces_a_different_candidate(tmp_path):
    store = StrategyCandidateStore(tmp_path / "candidates.jsonl")
    a = store.open_candidate("HYP-1", "APEX-V1-base", "STRATEGY_CHANGE", _diff(new_value=0.03), "x", ["model"], "LOW")
    b = store.open_candidate("HYP-1", "APEX-V1-base", "STRATEGY_CHANGE", _diff(new_value=0.05), "x", ["model"], "LOW")
    assert a.candidate_id != b.candidate_id


def test_linking_a_model_version_is_immutable_once_set(tmp_path):
    store = StrategyCandidateStore(tmp_path / "candidates.jsonl")
    a = store.open_candidate("HYP-1", "APEX-V1-base", "STRATEGY_CHANGE", _diff(), "x", ["model"], "LOW")
    linked = store.link_model_version(a.candidate_id, "APEX-V1-cand1")
    assert linked.model_version == "APEX-V1-cand1"
    with pytest.raises(StrategyCandidateError):
        store.link_model_version(a.candidate_id, "APEX-V1-cand2")


def test_linking_an_unknown_candidate_is_refused(tmp_path):
    store = StrategyCandidateStore(tmp_path / "candidates.jsonl")
    with pytest.raises(StrategyCandidateError):
        store.link_model_version("CAND-does-not-exist", "APEX-V1-cand1")


# ================================================================== materialization plugs into the REAL, untouched lifecycle registry
def test_materialize_research_version_lands_in_research_never_further(tmp_path):
    registry = ModelVersionRegistry(tmp_path / "versions.jsonl")
    registry.create("APEX-V1-base", "APEX-V1", "ensemble", "fs-1", "hash-1", "cfg-1")
    store = StrategyCandidateStore(tmp_path / "candidates.jsonl")
    cand = store.open_candidate("HYP-1", "APEX-V1-base", "STRATEGY_CHANGE", _diff(), "x", ["model"], "MODERATE")
    mv = materialize_research_version(registry, cand, "APEX-V1", "APEX-V1-cand1", "ensemble", "fs-1", "hash-2", "cfg-1")
    assert mv.state == ModelState.RESEARCH
    assert mv.parent_version == "APEX-V1-base"
    assert mv.derived_from == cand.candidate_id
    # nothing here advances it further -- that is a different module's job (apex.research_lab.promotion), untouched
    assert registry.get("APEX-V1-cand1").state == ModelState.RESEARCH


def test_strategy_id_is_never_guessed_from_the_parent_version_string(tmp_path):
    """A model_version string carries no reliable, parseable relationship to its strategy_id (every real caller of
    ModelVersionRegistry.create in this codebase passes strategy_id explicitly) -- this asserts the same discipline
    by using a parent_strategy_version that would parse to nonsense under any naive split."""
    registry = ModelVersionRegistry(tmp_path / "versions.jsonl")
    registry.create("weirdly-named-v1", "APEX-V1", "ensemble", "fs-1", "hash-1", "cfg-1")
    store = StrategyCandidateStore(tmp_path / "candidates.jsonl")
    cand = store.open_candidate("HYP-1", "weirdly-named-v1", "STRATEGY_CHANGE", _diff(), "x", ["model"], "LOW")
    mv = materialize_research_version(registry, cand, "APEX-V1", "APEX-V1-cand2", "ensemble", "fs-1", "hash-2", "cfg-1")
    assert mv.strategy_id == "APEX-V1"


# ================================================================== structural safety: no path to activation
def test_this_module_never_imports_promotion_the_only_module_that_can_activate_a_model():
    import apex.quant.strategy_candidate as sc
    tree_source = inspect.getsource(sc)
    import_lines = [l for l in tree_source.splitlines() if l.strip().startswith(("import ", "from "))]
    assert not any("promotion" in l for l in import_lines)
