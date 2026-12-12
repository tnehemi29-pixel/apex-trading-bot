"""Phase 18 -- the shadow ADAPTIVE portfolio, ACTIVE vs CANDIDATE on identical timestamps/costs/market data
(sections 28-33). Reuses Phase 8's own ShadowPortfolio/ShadowRecord/ShadowStore/shadow_performance verbatim for
both sides; the note field on every metrics dict is still Phase 8's own "hypothetical; never combined" wording,
proving no second implementation was written."""

import pytest

from apex.quant.shadow_adaptive import ActiveShadowMirror, ShadowAdaptiveError, build_scorecard, step_pair
from apex.regime.labeling import threshold_regime
from apex.research_lab import run_store as rs
from apex.research_lab.features import build_feature_matrix
from apex.research_lab.shadow import ShadowPortfolio, ShadowRunner
from tests.lab_flow import start_shadow, supported_run


def _setup(tmp_path, n=4, active_model="v1-model"):
    ctx, exp, runner, out, source = supported_run(tmp_path)
    start_shadow(ctx, exp)
    spec = exp.spec
    ff = rs.ExperimentRunStore(ctx.runs_dir, exp.experiment_id).read_stage(rs.STAGE_FINAL_FIT)
    adapters = ctx.artifacts.load_bundle(ff["challenger_bundle_hash"])
    sr = ShadowRunner(spec.candidate_model_version, adapters, spec.challenger, ctx.versions, ctx.shadow, active_model_version=active_model, clock=ctx.clock)
    mirror = ActiveShadowMirror(active_model, ctx.shadow)
    t = spec.asset_universe[0]
    f = source.frames[t]
    feats = build_feature_matrix(spec.challenger.feature_set, f)
    start = int(f.index.searchsorted(spec.oos_period.end_ts)) - n
    bars = []
    for k in range(start, start + n):
        hist_close = f["close"].iloc[: k + 1]
        regime = threshold_regime(hist_close, 20, 20).iloc[-1]
        bars.append((t, hist_close, feats.iloc[: k + 1], regime))
    return ctx, exp, spec, sr, mirror, bars


# ================================================================== accounting reuse -- no second implementation
def test_the_active_mirror_uses_phase_8s_own_shadowportfolio_step_formula(tmp_path):
    mirror = ActiveShadowMirror("v1-model", __import__("apex.research_lab.shadow", fromlist=["ShadowStore"]).ShadowStore(tmp_path))
    assert isinstance(mirror.portfolio, ShadowPortfolio)
    ledger = mirror.step("SPY", "2024-03-01T14:30:00+00:00", 100.0, 0.1, 5.0)
    assert ledger["period_return"] == pytest.approx(-0.1 * 5.0 / 10_000)  # first bar: no prior close so no asset return, only turnover cost applies
    ledger2 = mirror.step("SPY", "2024-03-01T14:35:00+00:00", 101.0, 0.2, 5.0)
    direct = ShadowPortfolio("check"); direct.step("SPY", 100.0, 0.1, 5.0)
    expected = direct.step("SPY", 101.0, 0.2, 5.0)
    assert ledger2["period_return"] == pytest.approx(expected["period_return"])


# ================================================================== identical-costs enforcement
def test_step_pair_refuses_mismatched_cost_assumptions(tmp_path):
    ctx, exp, spec, sr, mirror, bars = _setup(tmp_path, n=1)
    t, hist_close, feats, regime = bars[0]
    with pytest.raises(ShadowAdaptiveError):
        step_pair(mirror, sr, t, hist_close, spec.challenger.cost_bps + 100, active_target_position=0.1, features=feats, regime=regime)


def test_step_pair_uses_the_same_close_series_for_both_sides(tmp_path):
    ctx, exp, spec, sr, mirror, bars = _setup(tmp_path, n=2)
    for t, hist_close, feats, regime in bars:
        result = step_pair(mirror, sr, t, hist_close, spec.challenger.cost_bps, active_target_position=0.1, features=feats, regime=regime)
        assert result["active"]["new_position"] == 0.1
        assert result["candidate"]["asset"] == t
    active_rows = ctx.shadow.load_ledger("v1-model")
    candidate_rows = ctx.shadow.load_ledger(spec.candidate_model_version)
    assert len(active_rows) == len(candidate_rows) == 2


# ================================================================== the candidate side still requires real SHADOW state
def test_the_candidate_side_still_refuses_to_run_outside_shadow_state(tmp_path):
    ctx, exp, spec, sr, mirror, bars = _setup(tmp_path, n=1)
    from apex.research_lab.common import GovernanceError, ModelState
    ctx.versions.transition(spec.candidate_model_version, ModelState.PROMOTION_PENDING, "gate-bot", "advance")
    t, hist_close, feats, regime = bars[0]
    with pytest.raises(GovernanceError):
        step_pair(mirror, sr, t, hist_close, spec.challenger.cost_bps, active_target_position=0.1, features=feats, regime=regime)


# ================================================================== scorecard: side by side, never blended
def test_scorecard_reports_both_sides_by_the_same_shadow_performance_function_never_a_blended_score(tmp_path):
    ctx, exp, spec, sr, mirror, bars = _setup(tmp_path, n=4)
    for t, hist_close, feats, regime in bars:
        step_pair(mirror, sr, t, hist_close, spec.challenger.cost_bps, active_target_position=0.1, features=feats, regime=regime)
    card = build_scorecard(ctx.shadow, "v1-model", spec.candidate_model_version)
    assert card.active["model_version"] == "v1-model" and card.candidate["model_version"] == spec.candidate_model_version
    assert card.active["note"] == "hypothetical; never combined with ACTIVE_PAPER P&L"  # Phase 8's own wording, unmodified
    assert card.candidate["note"] == card.active["note"]
    d = card.as_dict()
    assert set(d.keys()) == {"active", "candidate"}  # exactly two sides, nothing computed between them


def test_scorecard_with_no_observations_reports_that_honestly(tmp_path):
    ctx, exp, spec, sr, mirror, bars = _setup(tmp_path, n=0)
    card = build_scorecard(ctx.shadow, "v1-model", spec.candidate_model_version)
    assert card.active["observations"] == 0 and "no shadow observations yet" in card.active["note"]
