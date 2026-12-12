"""Phase 18 -- kill switches, the emergency learning halt, and read-only activity reporting (sections 43-53). The
halt switch has no import of, and no path to, the paper engine; it can only ever stop new hypotheses from being
minted, never a running paper session."""

import inspect

import pytest

from apex.quant.adaptive_hypothesis import AdaptiveHypothesisGenerator, HypothesisCooldownLedger
from apex.quant.learning_safety import LearningConfig, LearningHaltSwitch, LearningSafetyError, learning_activity_report
from apex.quant.research_factory import ResearchMemory
from apex.quant.trade_patterns import TradePattern


def _pattern(pattern_id="PAT-1", factor="EXECUTION_COST"):
    return TradePattern(pattern_id, f"category={factor}", (("explanatory_category", factor),), (), (), (), 8, 6, 8, 3, 0.5, -10.0, True, "INSUFFICIENT_DATA")


# ================================================================== kill switches default OFF
def test_every_flag_defaults_off():
    cfg = LearningConfig()
    assert cfg.enabled() == ()
    assert set(cfg.disabled()) == {"continuous_learning", "auto_hypothesis_generation", "shadow_adaptation", "adaptive_research"}


def test_config_version_is_deterministic_and_changes_with_flags():
    a, b = LearningConfig(), LearningConfig(enable_continuous_learning=True)
    assert a.config_version() != b.config_version()
    assert LearningConfig().config_version() == a.config_version()


# ================================================================== halt switch: schema and replay
def test_a_halt_or_resume_needs_a_named_actor_and_a_reason(tmp_path):
    switch = LearningHaltSwitch(tmp_path / "halt.jsonl")
    with pytest.raises(LearningSafetyError):
        switch.halt("", "no actor")
    with pytest.raises(LearningSafetyError):
        switch.halt("nehemiah", "  ")


def test_the_switch_is_not_halted_until_explicitly_halted(tmp_path):
    switch = LearningHaltSwitch(tmp_path / "halt.jsonl")
    assert switch.is_halted() is False
    switch.halt("nehemiah", "investigating a runaway hypothesis batch")
    assert switch.is_halted() is True
    switch.resume("nehemiah", "investigation complete")
    assert switch.is_halted() is False


def test_only_the_most_recent_record_determines_state(tmp_path):
    switch = LearningHaltSwitch(tmp_path / "halt.jsonl")
    switch.halt("a", "x")
    switch.halt("b", "y")  # halting twice is allowed, still halted
    switch.resume("c", "z")
    assert switch.is_halted() is False
    assert len(switch.history()) == 3


# ================================================================== structural safety: no path to the paper engine
def test_learning_safety_never_imports_the_paper_engine_or_order_submission_code():
    import apex.quant.learning_safety as ls
    import_lines = [l for l in inspect.getsource(ls).splitlines() if l.strip().startswith(("import ", "from "))]
    assert not any("ops.system" in l or "ops.execution" in l or "broker" in l.lower() for l in import_lines)


# ================================================================== wired into the generator: halts hypothesis minting only
def test_halting_stops_new_hypotheses_but_the_switch_itself_has_no_other_effect(tmp_path):
    memory, cooldown = ResearchMemory(tmp_path / "mem.jsonl"), HypothesisCooldownLedger(tmp_path / "cd.jsonl")
    switch = LearningHaltSwitch(tmp_path / "halt.jsonl")
    gen = AdaptiveHypothesisGenerator(memory, cooldown, halt=switch)
    before = gen.generate(_pattern("PAT-1"))
    assert before.outcome == "GENERATED"
    switch.halt("nehemiah", "emergency halt drill")
    during = gen.generate(_pattern("PAT-2", "REGIME_MISMATCH"))
    assert during.outcome == "HALTED" and during.hypothesis is None
    switch.resume("nehemiah", "drill complete")
    after = gen.generate(_pattern("PAT-2", "REGIME_MISMATCH"))  # a genuinely different factor/pattern -- not a duplicate of PAT-1's idea
    assert after.outcome == "GENERATED"  # resumes normal operation once explicitly cleared


def test_a_generator_without_a_halt_switch_is_unaffected(tmp_path):
    """Existing callers that never pass `halt=` see zero behavior change -- the parameter is opt-in."""
    gen = AdaptiveHypothesisGenerator(ResearchMemory(tmp_path / "mem.jsonl"), HypothesisCooldownLedger(tmp_path / "cd.jsonl"))
    assert gen.halt is None
    assert gen.generate(_pattern()).outcome == "GENERATED"


# ================================================================== activity report: counts only, never a decision
def test_activity_report_counts_every_outcome_and_makes_no_adjustment(tmp_path):
    memory, cooldown = ResearchMemory(tmp_path / "mem.jsonl"), HypothesisCooldownLedger(tmp_path / "cd.jsonl")
    gen = AdaptiveHypothesisGenerator(memory, cooldown)
    results = [gen.generate(_pattern("PAT-1", "EXECUTION_COST")), gen.generate(_pattern("PAT-2", "UNEXPLAINED")),
              gen.generate(_pattern("PAT-1", "EXECUTION_COST"))]  # third call: same pattern, immediately cooling down
    report = learning_activity_report(results)
    assert report["total"] == 3
    assert report["by_outcome"]["GENERATED"] == 1
    assert report["by_outcome"]["NO_MAPPED_FACTOR"] == 1
    assert report["by_outcome"]["COOLING_DOWN"] == 1
    assert report["generated_pattern_ids"] == ["PAT-1"]
    assert set(report.keys()) == {"total", "by_outcome", "generated_pattern_ids"}  # counts only -- no field that looks like a decision
