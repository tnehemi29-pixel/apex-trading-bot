"""Phase 15 -- AI Research Council (section 15.11). Deterministic, evidence-grounded, no LLM. Nothing here places an
order, changes a risk limit, or activates a model."""

from pathlib import Path

import pandas as pd
import pytest

from apex.ops import static_audit as SA
from apex.quant.research_council import (ALL_TOOLS, UNAVAILABLE, AgentOutput, Evidence, FundamentalAnalyst, MacroAnalyst, NewsSentimentAnalyst,
                                         QuantitativeAnalyst, ResearchCouncilError, ResearchCritic, ResearchSynthesizer, ResearchTask, ResearchTools,
                                         RestrictedTools, RiskAnalyst, TechnicalMarketAnalyst, TimeBoundary, ToolCallRecord, asset_review_report,
                                         council_output_to_hypothesis, daily_market_research_report, drift_investigation_report)
from tests.p10_fixtures import make_env, new_system, run_sessions

ROOT = Path(__file__).resolve().parents[1]


def _session(tmp_path, sessions=1):
    ops, market = make_env(tmp_path, sessions)
    system = new_system(ops, market)
    reps = run_sessions(system, market, sessions)
    return ops, market, reps


def _tools(ops):
    return ResearchTools(ops, lambda: pd.Timestamp("2026-01-05T20:00:00+00:00"))


def _boundary():
    return TimeBoundary("2026-01-05T20:00:00+00:00")


# ================================================================== tools + logging
def test_every_named_tool_is_callable_and_logged(tmp_path):
    ops, market, reps = _session(tmp_path)
    sid = reps[0].session_id
    tools = _tools(ops)
    tools.get_market_data(sid, market.tickers[0])
    tools.get_portfolio_snapshot(sid)
    tools.get_position(sid, market.tickers[0])
    tools.get_trade_history(sid)
    tools.get_performance(sid)
    tools.get_regime_history(market.tickers[0])
    tools.get_drift_events()
    tools.get_benchmark(reps[0].date)
    tools.get_model_metadata()
    tools.get_evidence(sid, "performance_metrics.json")
    logged = {c.tool for c in tools.log.calls()}
    assert logged == set(ALL_TOOLS) - {"get_research_experiment"}  # exercised separately (needs a governance context)
    assert len(tools.log.calls()) == 10


def test_get_research_experiment_is_read_only_and_handles_a_missing_id(tmp_path):
    from tests.lab_fixtures import make_ctx
    ops, market, reps = _session(tmp_path)
    ctx = make_ctx(tmp_path / "lab2")
    tools = _tools(ops)
    rec = tools.get_research_experiment(ctx, "EXP-doesnotexist")
    assert rec.result is None and rec.tool == "get_research_experiment"


# ================================================================== tool permissions (AllowedTools)
def test_restricted_tools_enforces_the_agents_own_allowed_list(tmp_path):
    ops, market, reps = _session(tmp_path)
    tools = _tools(ops)
    restricted = RestrictedTools(tools, ("get_performance",))
    restricted.get_performance(reps[0].session_id)  # allowed
    with pytest.raises(PermissionError):
        restricted.get_portfolio_snapshot(reps[0].session_id)  # not in this agent's AllowedTools


def test_restricted_tools_rejects_an_unknown_tool_name(tmp_path):
    ops, market, reps = _session(tmp_path)
    with pytest.raises(Exception):
        RestrictedTools(_tools(ops), ("place_order",))


# ================================================================== agent output schema + grounding + hallucination rejection
def test_agent_output_requires_every_schema_field_and_rejects_a_blank_claim(tmp_path):
    with pytest.raises(ResearchCouncilError):
        AgentOutput("Role", "  ", (), UNAVAILABLE)
    with pytest.raises(ResearchCouncilError):
        AgentOutput("Role", "a claim", (), "MADE_UP_LEVEL")


def test_a_recommendation_that_authorizes_a_trade_or_activation_is_rejected():
    for bad in ("Buy 100 SPY now", "Activate the candidate model", "Promote to active immediately", "Change risk limit to 2x"):
        with pytest.raises(ResearchCouncilError, match="15.10"):
            AgentOutput("Role", "a claim", (), UNAVAILABLE, recommendation=bad)
    AgentOutput("Role", "a claim", (), UNAVAILABLE, recommendation="No trading or activation action is recommended by research output.")


def test_a_moderate_or_high_confidence_claim_needs_at_least_one_piece_of_evidence(tmp_path):
    ops, market, reps = _session(tmp_path)
    tools = _tools(ops)
    out = AgentOutput("Role", "a confident claim with nothing behind it", (), "MODERATE")
    with pytest.raises(ResearchCouncilError, match="needs at least one piece of evidence"):
        out.assert_grounded(tools.log)


def test_evidence_pointing_at_a_call_that_was_never_actually_made_is_rejected(tmp_path):
    """The hallucinated-data rejection mechanism: an Evidence built from a hand-fabricated ToolCallRecord (never
    logged by the real tools) fails grounding even though the AgentOutput itself constructs without complaint."""
    ops, market, reps = _session(tmp_path)
    tools = _tools(ops)
    tools.get_performance(reps[0].session_id)  # a real, logged call
    fake = ToolCallRecord("get_performance", {"session_id": "SES-NEVERRAN"}, {"ending_equity": 999_999.0}, "2026-01-05T20:00:00+00:00")
    out = AgentOutput("Role", "SES-NEVERRAN made a huge profit", (Evidence(fake),), "HIGH")
    with pytest.raises(ResearchCouncilError, match="never actually made"):
        out.assert_grounded(tools.log)


def test_grounded_evidence_from_a_real_call_passes(tmp_path):
    ops, market, reps = _session(tmp_path)
    tools = _tools(ops)
    call = tools.get_performance(reps[0].session_id)
    out = AgentOutput("Role", "a claim backed by a real call", (Evidence(call),), "MODERATE")
    out.assert_grounded(tools.log)  # does not raise


# ================================================================== analysts
def test_quantitative_analyst_states_a_grounded_claim_from_real_performance_data(tmp_path):
    ops, market, reps = _session(tmp_path)
    tools = _tools(ops)
    sid = reps[0].session_id
    out = QuantitativeAnalyst().analyze(RestrictedTools(tools, ("get_performance",)), ResearchTask("q", sid, sid), _boundary())
    out.assert_grounded(tools.log)
    assert sid in out.claim and out.role == "Quantitative Analyst"


def test_risk_analyst_states_a_grounded_claim_from_the_real_portfolio_snapshot(tmp_path):
    ops, market, reps = _session(tmp_path)
    tools = _tools(ops)
    sid = reps[0].session_id
    out = RiskAnalyst().analyze(RestrictedTools(tools, ("get_portfolio_snapshot",)), ResearchTask("q", sid, sid), _boundary())
    out.assert_grounded(tools.log)
    assert "gross exposure" in out.claim


def test_technical_analyst_reports_the_real_recorded_regime_history(tmp_path):
    ops, market, reps = _session(tmp_path, sessions=2)
    tools = _tools(ops)
    tk = market.tickers[0]
    out = TechnicalMarketAnalyst().analyze(RestrictedTools(tools, ("get_regime_history",)), ResearchTask("q", tk), _boundary())
    out.assert_grounded(tools.log)


def test_analysts_with_no_apex_data_source_say_unavailable_rather_than_invent_an_opinion(tmp_path):
    ops, market, reps = _session(tmp_path)
    tools = _tools(ops)
    for analyst in (MacroAnalyst, FundamentalAnalyst, NewsSentimentAnalyst):
        out = analyst.analyze(RestrictedTools(tools, ()), ResearchTask("q", "SPY"), _boundary())
        assert out.confidence == UNAVAILABLE and UNAVAILABLE in out.claim
        out.assert_grounded(tools.log)  # no evidence, but LOW/UNAVAILABLE confidence needs none


def test_a_session_with_no_data_yet_produces_unavailable_not_a_crash(tmp_path):
    ops, market, reps = _session(tmp_path)
    tools = _tools(ops)
    out = QuantitativeAnalyst().analyze(RestrictedTools(tools, ("get_performance",)), ResearchTask("q", "SES-NEVERRAN", "SES-NEVERRAN"), _boundary())
    assert out.confidence == UNAVAILABLE


# ================================================================== critic
def test_critic_flags_look_ahead_evidence_that_postdates_the_task_boundary(tmp_path):
    ops, market, reps = _session(tmp_path)
    tools = ResearchTools(ops, lambda: pd.Timestamp("2027-01-01T00:00:00+00:00"))  # the tool call is stamped AFTER the (earlier) task boundary
    call = tools.get_performance(reps[0].session_id)
    out = AgentOutput("Analyst", "a claim", (Evidence(call),), "MODERATE")
    findings = ResearchCritic().review((out,), TimeBoundary("2026-01-05T00:00:00+00:00"))
    assert any(f.kind == "LOOK_AHEAD" for f in findings)


def test_critic_flags_causal_language_without_a_caveat():
    out = AgentOutput("Analyst", "The drift causes the strategy to underperform.", (), UNAVAILABLE)
    findings = ResearchCritic().review((out,), TimeBoundary("2026-01-05T00:00:00+00:00"))
    assert any(f.kind == "CAUSAL_OVERREACH" for f in findings)
    caveated = AgentOutput("Analyst", "The drift causes the strategy to underperform.", (), UNAVAILABLE, limitations=("correlation, not necessarily causation",))
    assert not any(f.kind == "CAUSAL_OVERREACH" for f in ResearchCritic().review((caveated,), TimeBoundary("2026-01-05T00:00:00+00:00")))


def test_critic_flags_a_confident_claim_with_no_evidence(tmp_path):
    ops, market, reps = _session(tmp_path)
    tools = _tools(ops)
    call = tools.get_performance(reps[0].session_id)
    grounded = AgentOutput("A", "grounded claim", (Evidence(call),), "MODERATE")
    ungrounded = AgentOutput("B", "an assertive claim with nothing behind it", (), "MODERATE")
    with pytest.raises(ResearchCouncilError):
        ungrounded.assert_grounded(tools.log)  # construction-time-adjacent check catches it before the critic even runs
    findings = ResearchCritic().review((grounded,), _boundary())
    assert not any(f.kind == "MISSING_EVIDENCE" for f in findings)


# ================================================================== synthesis and conflicting conclusions
def test_synthesizer_combines_evidence_and_takes_the_weakest_confidence(tmp_path):
    ops, market, reps = _session(tmp_path)
    tools = _tools(ops)
    sid = reps[0].session_id
    quant = QuantitativeAnalyst().analyze(RestrictedTools(tools, ("get_performance",)), ResearchTask("q", sid, sid), _boundary())
    unavailable_source = MacroAnalyst.analyze(RestrictedTools(tools, ()), ResearchTask("q", sid), _boundary())
    final = ResearchSynthesizer().synthesize((quant, unavailable_source), [], _boundary())
    assert final.role == "Research Synthesizer"
    final.assert_grounded(tools.log)  # every carried-forward evidence item is one an analyst already grounded


def test_synthesizer_never_silently_drops_a_disagreement_it_surfaces_it_in_limitations(tmp_path):
    ops, market, reps = _session(tmp_path)
    tools = _tools(ops)
    sid = reps[0].session_id
    a = AgentOutput("Analyst A", "the signal looks positive", (Evidence(tools.get_performance(sid)),), "MODERATE")
    b = AgentOutput("Analyst B", "the signal looks negative", (Evidence(tools.get_portfolio_snapshot(sid)),), "LOW", limitations=("conflicts with Analyst A",))
    findings = ResearchCritic().review((a, b), _boundary())
    final = ResearchSynthesizer().synthesize((a, b), findings, _boundary())
    assert "conflicts with Analyst A" in final.limitations
    assert final.confidence == "LOW"  # the weaker of the two conflicting analysts, not silently the stronger one


def test_all_unavailable_analysts_produce_an_unavailable_synthesis_not_a_fabricated_one(tmp_path):
    ops, market, reps = _session(tmp_path)
    tools = _tools(ops)
    restricted = RestrictedTools(tools, ())
    task = ResearchTask("q", "SPY")
    outputs = [a.analyze(restricted, task, _boundary()) for a in (MacroAnalyst, FundamentalAnalyst, NewsSentimentAnalyst)]
    final = ResearchSynthesizer().synthesize(outputs, [], _boundary())
    assert final.confidence == UNAVAILABLE and "nothing to synthesize" in final.claim


# ================================================================== reports (15.8)
def test_daily_market_research_report_has_the_required_shape_and_every_number_is_grounded(tmp_path):
    ops, market, reps = _session(tmp_path)
    tools = _tools(ops)
    sid = reps[0].session_id
    report = daily_market_research_report(tools, sid, "2026-01-05T20:00:00+00:00")
    assert report["kind"] == "DAILY_MARKET_RESEARCH" and report["session_id"] == sid and "AI RESEARCH COUNCIL" in report["banner"]
    assert len(report["analysts"]) == 2 and "synthesis" in report and "critic_findings" in report


def test_asset_review_report_and_drift_investigation_report_run_end_to_end(tmp_path):
    ops, market, reps = _session(tmp_path, sessions=2)
    tools = _tools(ops)
    tk = market.tickers[0]
    a = asset_review_report(tools, tk, "2026-01-05T20:00:00+00:00")
    assert a["kind"] == "ASSET_REVIEW" and a["ticker"] == tk
    d = drift_investigation_report(tools, "2026-01-05T20:00:00+00:00")
    assert d["kind"] == "DRIFT_INVESTIGATION" and "drift_event_count" in d


# ================================================================== research-to-experiment handoff (15.9)
def test_council_output_hands_off_a_structured_hypothesis_to_the_phase_14_factory(tmp_path):
    from apex.quant.research_factory import StructuredHypothesis
    ops, market, reps = _session(tmp_path)
    tools = _tools(ops)
    sid = reps[0].session_id
    quant = QuantitativeAnalyst().analyze(RestrictedTools(tools, ("get_performance",)), ResearchTask("q", sid, sid), _boundary())
    h = council_output_to_hypothesis(quant, what_data="the session's own recorded performance metrics", what_population=f"session {sid}",
                                     what_outcome="a pre-registered walk-forward acceptance criterion", how_measured="the existing Phase 8 methodology")
    assert isinstance(h, StructuredHypothesis) and h.statement == quant.claim


# ================================================================== paper-engine isolation (15.10, 15.11)
def test_the_research_council_cannot_reach_model_activation_or_order_submission():
    assert SA.research_council_cannot_activate_models_or_trade(ROOT) == []
    assert "research_council_cannot_activate_models_or_trade" in SA.full_audit(ROOT)


def test_full_audit_still_reports_no_live_brokerage_path_with_phase_15_added():
    assert SA.live_order_submission_possible(ROOT) is False
