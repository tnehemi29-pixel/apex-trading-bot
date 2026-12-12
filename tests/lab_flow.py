"""Shared flow helpers: run a SUPPORTED experiment, verify reproducibility, put the candidate in
SHADOW with recorded shadow observations, and walk it to PROMOTION_PENDING."""


from apex.regime.labeling import threshold_regime
from apex.research_lab import promotion as pm
from apex.research_lab import run_store as rs
from apex.research_lab.common import ModelState
from apex.research_lab.features import build_feature_matrix
from apex.research_lab.reproducibility import check_reproducibility
from apex.research_lab.shadow import ShadowRunner
from tests.lab_fixtures import bootstrap_v1, run_experiment, setup_lab, supported_spec, trending_source


def supported_run(tmp_path, spec=None, with_v1=True, clock=None):
    ctx = setup_lab(tmp_path, clock)
    if with_v1:
        bootstrap_v1(ctx)
    source = trending_source()
    spec = spec or supported_spec()
    exp, runner, out = run_experiment(ctx, spec, source)
    return ctx, exp, runner, out, source


def start_shadow(ctx, exp, actor="nehemiah"):
    v = exp.spec.candidate_model_version
    return ctx.versions.transition(v, ModelState.SHADOW, actor, "begin shadow observation")


def feed_shadow(ctx, exp, runner, source, n=4, active_model="v1-model"):
    """Feed `n` consecutive bars (per asset) to the shadow runner using the SAME history an active strategy would see."""
    spec = exp.spec
    ff = rs.ExperimentRunStore(ctx.runs_dir, exp.experiment_id).read_stage(rs.STAGE_FINAL_FIT)
    adapters = ctx.artifacts.load_bundle(ff["challenger_bundle_hash"])
    sr = ShadowRunner(spec.candidate_model_version, adapters, spec.challenger, ctx.versions, ctx.shadow, active_model_version=active_model, clock=ctx.clock)
    for t in spec.asset_universe:
        f = source.frames[t]
        feats = build_feature_matrix(spec.challenger.feature_set, f)
        start = int(f.index.searchsorted(spec.oos_period.end_ts)) - n
        for k in range(start, start + n):
            hist_close = f["close"].iloc[: k + 1]
            regime = threshold_regime(hist_close, 20, 20).iloc[-1]
            sr.record_bar(t, feats.iloc[: k + 1], hist_close, regime, active_signal=0.0, active_prediction=0.0)
    return sr


def to_pending(tmp_path):
    ctx, exp, runner, out, source = supported_run(tmp_path)
    assert check_reproducibility(runner, exp.experiment_id, deep=True).verdict == "REPRODUCIBLE"
    start_shadow(ctx, exp)
    feed_shadow(ctx, exp, runner, source, n=4)
    pm.request_promotion(ctx, exp.experiment_id, exp.spec.candidate_model_version, "gate-bot")
    return ctx, exp, runner, out, source
