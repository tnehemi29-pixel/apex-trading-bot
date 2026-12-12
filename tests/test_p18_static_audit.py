"""Phase 18 -- static-audit isolation for every new continuous-learning module (mirrors the exact pattern
tests/test_p16_research_case.py already uses for research_case_cannot_activate_models)."""

from pathlib import Path

from apex.ops import static_audit as SA

ROOT = Path(__file__).resolve().parents[1]


def test_phase18_offline_modules_cannot_reach_model_activation_or_order_submission():
    assert SA.phase18_offline_modules_cannot_activate_models(ROOT) == []
    assert "phase18_offline_modules_cannot_activate_models" in SA.full_audit(ROOT)


def test_phase18_lifecycle_modules_can_reach_lifecycle_but_never_promotion_or_order_submission():
    """strategy_candidate.py and shadow_adaptive.py legitimately import apex.research_lab.lifecycle (to create a
    RESEARCH-state ModelVersion, and to check a candidate's shadow state) -- that is expected, not a violation."""
    assert "apex.research_lab.lifecycle" in SA.closure("apex.quant.strategy_candidate", ROOT)
    assert "apex.research_lab.lifecycle" in SA.closure("apex.quant.shadow_adaptive", ROOT)
    assert SA.phase18_lifecycle_modules_cannot_submit_orders_or_promote(ROOT) == []
    assert "phase18_lifecycle_modules_cannot_submit_orders_or_promote" in SA.full_audit(ROOT)


def test_every_phase18_module_is_covered_by_exactly_one_of_the_two_tiers():
    offline = set(SA.PHASE18_OFFLINE_MODULES)
    lifecycle = set(SA.PHASE18_LIFECYCLE_MODULES)
    assert offline.isdisjoint(lifecycle)
    all_phase18 = {"apex.quant.trade_learning", "apex.quant.trade_diagnosis", "apex.quant.counterfactuals", "apex.quant.trade_patterns",
                  "apex.quant.learning_memory", "apex.quant.adaptive_hypothesis", "apex.quant.strategy_candidate", "apex.quant.shadow_adaptive",
                  "apex.quant.learning_safety"}
    assert offline | lifecycle == all_phase18


def test_the_full_audit_is_clean_and_live_order_submission_is_still_impossible():
    audit = SA.full_audit(ROOT)
    violations = {k: v for k, v in audit.items() if v}
    assert violations == {}
    assert SA.live_order_submission_possible(ROOT) is False
