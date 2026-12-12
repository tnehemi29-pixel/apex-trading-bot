"""Statistical battery, multiple-testing control, comparison and decision logic
(spec sections 13-15, 29, 37)."""

import numpy as np
import pandas as pd
import pytest

from apex.research import metrics as rm
from apex.research.validation import block_bootstrap_metric, permutation_test
from apex.research_lab import multiple_testing as mt
from apex.research_lab import stats_tests as st
from apex.research_lab.common import DecisionState, ExperimentStatus
from apex.research_lab.spec import StatisticalPlan
from tests.lab_fixtures import (
    make_source, make_spec, run_experiment, setup_lab, supported_spec, trending_source,
)

PLAN = StatisticalPlan(bootstrap_n=200, permutation_n=200, placebo_n=100)


# ------------------------------------------------------------------ multiple testing
def test_bonferroni_matches_the_existing_project_method():
    # scripts/multi_ticker_bonferroni_retest.py: threshold = 0.05 / 36
    assert mt.bonferroni_threshold(0.05, 36) == pytest.approx(0.05 / 36) == pytest.approx(0.00139, abs=1e-5)
    c = mt.bonferroni(0.001, 0.05, 36)
    assert c.adjusted_p == pytest.approx(0.036) and c.significant is True and c.threshold == pytest.approx(0.05 / 36)
    assert mt.bonferroni(0.002, 0.05, 36).significant is False
    assert mt.bonferroni(0.9, 0.05, 36).adjusted_p == 1.0  # capped at 1


def test_holm_step_down_hand_values():
    # sorted p: .01, .02, .04 with m=3 -> adjusted .03, .04, .04 (monotone step-down)
    assert mt.holm_adjust([0.04, 0.01, 0.02]) == pytest.approx([0.04, 0.03, 0.04])
    assert mt.holm_adjust([0.5, 0.5]) == pytest.approx([1.0, 1.0])
    c = mt.holm(0.01, [0.02, 0.04], 0.05, 3)
    assert c.adjusted_p == pytest.approx(0.03) and c.significant is True and c.m == 3


def test_holm_pads_untested_hypotheses_with_p_equal_one():
    c = mt.holm(0.01, [], 0.05, 5)  # 4 outstanding hypotheses count as p=1
    assert c.adjusted_p == pytest.approx(0.05) and c.m == 5


def test_correction_method_dispatch_and_missing_p():
    assert mt.correct("BONFERRONI", 0.01, 0.05, 4).adjusted_p == pytest.approx(0.04)
    assert mt.correct("NONE", 0.03, 0.05, 4).adjusted_p == 0.03 and "no correction" in mt.correct("NONE", 0.03, 0.05, 4).note
    assert mt.correct("HOLM", None, 0.05, 2).significant is None
    with pytest.raises(ValueError):
        mt.correct("FDR", 0.01, 0.05, 2)


def test_family_size_only_grows_and_ignores_outcomes(tmp_path):
    ctx = setup_lab(tmp_path)
    e1 = ctx.experiments.preregister(make_spec(), "x")
    m1 = ctx.experiments.family_hypothesis_count("FAM-TEST", up_to=e1.created_at)
    ctx.experiments.preregister(make_spec(random_seed=2), "x")
    ctx.experiments.preregister(make_spec(random_seed=3), "x")
    assert m1 == 1 and ctx.experiments.family_hypothesis_count("FAM-TEST") == 3
    assert ctx.experiments.family_hypothesis_count("FAM-TEST", up_to=e1.created_at) == 1  # a later registration never changes an earlier experiment's m


def test_the_correction_used_is_the_preregistered_one_and_m_is_recorded(tmp_path):
    ctx = setup_lab(tmp_path)
    for i in range(3):  # two earlier hypotheses in the family + this one
        ctx.experiments.preregister(make_spec(random_seed=100 + i), "x")
    exp, runner, out = run_experiment(ctx, make_spec(), make_source())
    from apex.research_lab import run_store as rs
    stats = rs.ExperimentRunStore(ctx.runs_dir, exp.experiment_id).read_stage(rs.STAGE_STATISTICS)
    assert stats["preregistered_method"] == "BONFERRONI" and stats["family_size_at_preregistration"] == 4 and stats["correction"]["m"] == 4
    p = stats["permutation"]["values"]["p_value"]
    assert stats["correction"]["adjusted_p"] == pytest.approx(min(1.0, p * 4))


def test_holm_family_uses_only_results_recorded_before_the_run_started(tmp_path):
    ctx = setup_lab(tmp_path)
    spec = make_spec(statistics=StatisticalPlan(bootstrap_n=50, permutation_n=50, placebo_n=30, multiple_testing_method="HOLM", experiment_family_id="FAM-H"))
    exp, runner, out = run_experiment(ctx, spec, make_source())
    assert out.status == ExperimentStatus.COMPLETED
    from apex.research_lab import run_store as rs
    c = rs.ExperimentRunStore(ctx.runs_dir, exp.experiment_id).read_stage(rs.STAGE_STATISTICS)["correction"]
    assert c["method"] == "HOLM" and c["m"] == 1


# ------------------------------------------------------------------ bootstrap / permutation / placebo
def _series(seed=0, n=300, mu=0.0008, sd=0.01):
    return pd.Series(np.random.default_rng(seed).normal(mu, sd, n), index=pd.bdate_range("2021-01-01", periods=n))


def test_bootstrap_reuses_the_existing_block_bootstrap_and_is_deterministic():
    r = _series()
    a = st.bootstrap_test(r, PLAN, seed=5)
    ref = block_bootstrap_metric(r, rm.sharpe_ratio, PLAN.bootstrap_n, PLAN.bootstrap_block_size, PLAN.bootstrap_ci, 5)
    assert a.status == "OK" and (a.values["lower"], a.values["upper"], a.values["point_estimate"]) == (ref.lower, ref.upper, ref.point_estimate)
    assert st.bootstrap_test(r, PLAN, seed=5).values == a.values and st.bootstrap_test(r, PLAN, seed=6).values != a.values


def test_bootstrap_is_insufficient_on_short_series():
    assert st.bootstrap_test(_series(n=30), PLAN, 1).status == "INSUFFICIENT_DATA"


def _pos_ret(seed=1, n=300):
    rng = np.random.default_rng(seed)
    ret = pd.Series(rng.normal(0.0003, 0.01, n), index=pd.bdate_range("2021-01-01", periods=n))
    pos = np.sign(ret.shift(-1).fillna(0)) * 0.5  # perfect foresight -> clear timing skill
    return pos, ret


def test_permutation_matches_the_existing_single_asset_test_exactly():
    pos, ret = _pos_ret()
    mine = st.permutation_test_portfolio({"AAA": pos}, {"AAA": ret}, 5.0, PLAN, seed=11)
    ref = permutation_test(pos, ret, 5.0, rm.sharpe_ratio, n_permutations=PLAN.permutation_n, random_state=11, min_shift=PLAN.permutation_min_shift)
    assert mine.values["p_value"] == pytest.approx(ref.p_value) and mine.values["observed"] == pytest.approx(ref.observed_metric)
    assert mine.values["null_mean"] == pytest.approx(ref.null_mean)


def test_permutation_detects_real_timing_and_not_random_timing():
    pos, ret = _pos_ret()
    assert st.permutation_test_portfolio({"A": pos}, {"A": ret}, 0.0, PLAN, 3).values["p_value"] < 0.02
    rng = np.random.default_rng(9)
    noise = pd.Series(rng.choice([-0.5, 0.5], size=len(ret)), index=ret.index)
    assert st.permutation_test_portfolio({"A": noise}, {"A": ret}, 0.0, PLAN, 3).values["p_value"] > 0.05


def test_permutation_and_placebo_are_insufficient_on_tiny_inputs():
    pos, ret = _pos_ret(n=40)
    assert st.permutation_test_portfolio({"A": pos}, {"A": ret}, 5.0, PLAN, 1).status == "INSUFFICIENT_DATA"
    assert st.placebo_test({}, {}, 5.0, PLAN, 1).status == "INSUFFICIENT_DATA"


def test_placebo_keeps_exposure_but_randomizes_direction():
    pos, ret = _pos_ret()
    good = st.placebo_test({"A": pos}, {"A": ret}, 0.0, PLAN, 4)
    assert good.status == "OK" and good.values["p_value"] < 0.05 and good.values["null_mean"] < good.values["observed"]


def test_cost_sensitivity_is_exactly_linear_in_turnover_and_finds_breakeven():
    idx = pd.bdate_range("2021-01-01", periods=4)
    gross = pd.Series([0.01, 0.0, 0.02, 0.0], index=idx)
    turnover = pd.Series([0.5, 0.0, 0.5, 0.0], index=idx)
    res = st.cost_sensitivity(gross, turnover, (0.0, 10.0, 60.0))
    g = {x["cost_bps"]: x["net_return"] for x in res.values["grid"]}
    assert g[0.0] == pytest.approx(1.01 * 1.02 - 1)
    assert g[10.0] == pytest.approx((1 + 0.01 - 0.0005) * (1 + 0.02 - 0.0005) - 1)
    assert res.values["breakeven_cost_bps"] == pytest.approx(0.03 / 1.0 * 10_000)  # sum(gross)/sum(turnover)*1e4 = 300 bps
    assert g[60.0] > 0  # still positive at 60 bps (< breakeven)
    assert st.cost_sensitivity(pd.Series(dtype=float), pd.Series(dtype=float), (5.0,)).status == "INSUFFICIENT_DATA"


def test_concentration_and_distribution_checks():
    idx = pd.bdate_range("2021-01-01", periods=250)
    net = pd.Series(0.0, index=idx)
    net.iloc[5:10] = 0.02  # everything in Q1
    net.iloc[130:135] = 0.005
    c = st.concentration_checks(net).values
    assert c["top_quarter_share"] == pytest.approx(0.10 / 0.125) and c["top_quarter"] == "2021Q1" and c["top5_day_share"] == pytest.approx(0.10 / 0.125)
    assert st.concentration_checks(net.iloc[:10]).status == "INSUFFICIENT_DATA"
    d = st.distribution_checks(_series()).values
    assert {"skew", "excess_kurtosis", "jarque_bera_p", "zero_day_share"} <= set(d)


# ------------------------------------------------------------------ decision logic on real runs
def _decision(ctx, exp):
    from apex.research_lab import run_store as rs
    return rs.ExperimentRunStore(ctx.runs_dir, exp.experiment_id).read_stage(rs.STAGE_DECISION)


def test_supported_when_every_preregistered_criterion_passes(tmp_path):
    ctx = setup_lab(tmp_path)
    exp, runner, out = run_experiment(ctx, supported_spec(), trending_source())
    d = _decision(ctx, exp)
    assert out.decision == DecisionState.SUPPORTED and all(c["passed"] for c in d["criteria"]) and d["sufficiency"]["ok"]
    assert ctx.experiments.get(exp.experiment_id).decision == DecisionState.SUPPORTED


def test_rejected_when_primary_criteria_fail_and_candidate_is_automatically_rejected(tmp_path):
    from apex.research_lab.common import ModelState
    ctx = setup_lab(tmp_path)
    exp, runner, out = run_experiment(ctx, make_spec(), make_source())
    assert out.decision == DecisionState.REJECTED and "primary criteria failed" in _decision(ctx, exp)["reason"]
    assert ctx.versions.get("cand-momentum-1").state == ModelState.FAILED_VALIDATION  # weak candidates are rejected automatically


def test_inconclusive_when_sufficiency_is_not_met(tmp_path):
    from apex.research_lab.spec import AcceptanceCriteria
    ctx = setup_lab(tmp_path)
    spec = supported_spec(acceptance=AcceptanceCriteria(min_folds=99, min_test_observations=200, min_trades=5, min_oos_observations=50, max_top_quarter_share=0.9))
    exp, runner, out = run_experiment(ctx, spec, trending_source())
    d = _decision(ctx, exp)
    assert out.decision == DecisionState.INCONCLUSIVE and "folds" in d["reason"] and d["sufficiency"]["folds"]["ok"] is False
    from apex.research_lab.common import ModelState
    assert ctx.versions.get("cand-supported-1").state == ModelState.CANDIDATE  # inconclusive: stays a candidate, nothing else happens


def test_partially_supported_when_only_secondary_criteria_fail(tmp_path):
    from apex.research_lab.spec import AcceptanceCriteria
    ctx = setup_lab(tmp_path)
    spec = supported_spec(acceptance=AcceptanceCriteria(min_test_observations=200, min_trades=5, min_oos_observations=50, max_top_quarter_share=0.01))  # impossible concentration limit
    exp, runner, out = run_experiment(ctx, spec, trending_source())
    d = _decision(ctx, exp)
    assert out.decision == DecisionState.PARTIALLY_SUPPORTED and "quarter_concentration" in d["reason"]


def test_unknown_criteria_fail_closed(tmp_path):
    from apex.research_lab.spec import AcceptanceCriteria
    ctx = setup_lab(tmp_path)
    spec = supported_spec(acceptance=AcceptanceCriteria(min_test_observations=200, min_trades=5, min_oos_observations=50, max_top_quarter_share=0.9,
                                                        primary=("sharpe_improvement", "vibes")))
    exp, runner, out = run_experiment(ctx, spec, trending_source())
    d = _decision(ctx, exp)
    assert out.decision == DecisionState.REJECTED and any(c["name"] == "vibes" and not c["passed"] and "fails closed" in c["note"] for c in d["criteria"])


def test_comparison_is_descriptive_and_covers_every_requested_dimension(tmp_path):
    ctx = setup_lab(tmp_path)
    exp, runner, out = run_experiment(ctx, make_spec(), make_source())
    from apex.research_lab import run_store as rs
    comp = rs.ExperimentRunStore(ctx.runs_dir, exp.experiment_id).read_stage(rs.STAGE_COMPARISON)
    for side in ("baseline", "challenger"):
        s = comp[side]
        for k in ("net_return", "sharpe", "max_drawdown", "trade_count", "gross_return", "total_costs", "positive_fold_share", "fold_sharpe_std", "concentration",
                  "asset_distribution", "regime_distribution"):
            assert k in s, (side, k)
    assert set(comp["baseline"]["asset_distribution"]) == {"AAA", "BBB"} and "Descriptive" in comp["note"] and "recommend" in comp["note"]
    assert "net_return" in comp["differences"] and "trade_count_difference" in comp
    assert "active_day_share" in comp["challenger"]["regime_distribution"]
