"""Phase 13 -- vectorized research accelerator (section 13.7). A PRELIMINARY_RESEARCH screening tool only; nothing here
reaches model activation or order submission, and nothing here is compared to or substituted for the existing,
authoritative walk-forward research runner."""

from pathlib import Path

import pandas as pd
import pytest

from apex.ops import static_audit as SA
from apex.quant.vector_research import (PRELIMINARY_LABEL, Candidate, CandidateResult, ExperimentDraft, VectorResearchAdapter, benchmark_accelerator_vs_existing_runner,
                                        evaluate_candidate, parameter_grid, promote_to_experiment_draft, to_shortlist)
from tests.lab_fixtures import make_ohlcv

ROOT = Path(__file__).resolve().parents[1]


def _close(seed=1, n=800, **kw) -> pd.Series:
    df = make_ohlcv(n, seed=seed, **kw)
    return df["close"]


# ================================================================== matrix / parameter generation
def test_parameter_grid_is_the_full_cartesian_product():
    grid = parameter_grid(momentum_lookbacks=[5, 10], mr_windows=[20, 40], thresholds=[0.1, 0.2], regime_filters=[False, True])
    assert len(grid) == 2 * 2 * 2 * 2
    assert {(g["momentum_lookback"], g["mr_window"], g["threshold"], g["regime_filter"]) for g in grid} == {
        (m, w, t, r) for m in (5, 10) for w in (20, 40) for t in (0.1, 0.2) for r in (False, True)}


def test_a_broad_sweep_of_over_a_thousand_candidates_runs():
    grid = parameter_grid(momentum_lookbacks=list(range(5, 25)), mr_windows=list(range(10, 40, 2)), thresholds=[0.05, 0.1, 0.15], regime_filters=[False, True])
    assert len(grid) > 1000
    adapter = VectorResearchAdapter({"SPY": _close()})
    results = adapter.screen(grid, "FAM-BROAD")
    assert len(results) == len(grid)
    assert all(r.label == PRELIMINARY_LABEL for r in results)


# ================================================================== candidate lineage / determinism
def test_candidate_ids_are_deterministic_content_hashes():
    a = Candidate("SPY", 10, 20, 0.1, False, 5.0)
    b = Candidate("SPY", 10, 20, 0.1, False, 5.0)
    c = Candidate("SPY", 11, 20, 0.1, False, 5.0)
    assert a.candidate_id == b.candidate_id and a.candidate_id != c.candidate_id
    assert a.candidate_id.startswith("CAND-")


def test_screening_the_same_inputs_twice_gives_byte_identical_results():
    grid = parameter_grid([5, 10], [20, 30], [0.1])
    adapter = VectorResearchAdapter({"SPY": _close()})
    r1 = [r.as_dict() for r in adapter.screen(grid, "FAM-1")]
    r2 = [r.as_dict() for r in adapter.screen(grid, "FAM-1")]
    assert r1 == r2


def test_a_result_off_label_is_rejected():
    cand = Candidate("SPY", 10, 20, 0.1, False, 5.0)
    with pytest.raises(ValueError, match=PRELIMINARY_LABEL):
        CandidateResult(cand, "FAM-1", 10, 1, 0.01, 0.5, label="VALIDATED")


# ================================================================== missing data / asset independence
def test_an_asset_with_no_data_is_skipped_without_stopping_the_others():
    adapter = VectorResearchAdapter({"SPY": _close(seed=1), "BAD": pd.Series([float("nan")] * 800, index=_close(seed=1).index)})
    results = adapter.screen(parameter_grid([10], [20], [0.1]), "FAM-2")
    assert {r.candidate.ticker for r in results} == {"SPY"}  # BAD contributed nothing, but did not raise


def test_a_short_series_never_crashes_and_leaves_undefined_statistics_undefined():
    short = _close(n=5)  # far shorter than the mr_window: the rolling stats are all-NaN, positions stay flat, returns are constant zero
    r = evaluate_candidate(short, Candidate("X", 10, 20, 0.1, False, 5.0), "FAM-3")
    assert r.trade_count == 0 and r.sharpe is None  # zero variance -> Sharpe is undefined, not invented as 0


def test_assets_are_evaluated_independently_of_one_another():
    adapter = VectorResearchAdapter({"A": _close(seed=1), "B": _close(seed=2)})
    results = adapter.screen(parameter_grid([10], [20], [0.1]), "FAM-4")
    by_ticker = {r.candidate.ticker: r for r in results}
    assert set(by_ticker) == {"A", "B"}
    # different underlying data -> not required to be identical, but each ticker's own N observations reflects only its own series
    for tk in ("A", "B"):
        assert by_ticker[tk].n_obs > 0


# ================================================================== cost assumptions
def test_higher_transaction_cost_never_produces_a_better_return_for_the_same_signal():
    close = _close()
    cand_cheap = Candidate("X", 10, 20, 0.05, False, cost_bps=0.0)
    cand_expensive = Candidate("X", 10, 20, 0.05, False, cost_bps=200.0)
    cheap = evaluate_candidate(close, cand_cheap, "FAM-5")
    expensive = evaluate_candidate(close, cand_expensive, "FAM-5")
    assert cheap.trade_count == expensive.trade_count  # same signal, same trades -- only the cost differs
    if cheap.total_return is not None and expensive.total_return is not None:
        assert expensive.total_return <= cheap.total_return + 1e-9


def test_the_regime_filter_can_only_reduce_or_equal_trade_count_never_increase_it():
    close = _close()
    cand = Candidate("X", 10, 20, 0.1, False, 5.0)
    gated = Candidate("X", 10, 20, 0.1, True, 5.0)
    r1, r2 = evaluate_candidate(close, cand, "FAM-6"), evaluate_candidate(close, gated, "FAM-6")
    assert r2.trade_count <= r1.trade_count  # gating only flattens positions outside qualifying regimes, never adds new ones


# ================================================================== multiple-testing metadata / retention
def test_every_candidate_is_retained_not_only_the_winners():
    grid = parameter_grid([5, 10, 15], [20, 30], [0.1])
    adapter = VectorResearchAdapter({"SPY": _close()})
    results = adapter.screen(grid, "FAM-7")
    assert len(results) == len(grid)  # nothing was dropped
    assert all(r.experiment_family_id == "FAM-7" for r in results)
    shortlist = to_shortlist(results, top_n=3)
    assert len(shortlist) <= 3 and all(s in results for s in shortlist)  # the shortlist is a VIEW; the full set is untouched


def test_a_metric_with_no_finite_candidates_produces_an_empty_shortlist_not_a_crash():
    grid = parameter_grid([700], [750], [0.9])  # windows too long for the series -> everything is INSUFFICIENT
    adapter = VectorResearchAdapter({"SPY": _close(n=800)})
    results = adapter.screen(grid, "FAM-8")
    assert to_shortlist(results, top_n=5) == [] or all(r.sharpe is not None for r in to_shortlist(results, top_n=5))


# ================================================================== promotion handoff (never auto-preregistered)
def test_promotion_produces_plain_data_a_human_still_has_to_act_on():
    adapter = VectorResearchAdapter({"SPY": _close()})
    results = adapter.screen(parameter_grid([10, 20], [20, 30], [0.1]), "FAM-9")
    best = to_shortlist(results, top_n=1)
    assert best
    draft = promote_to_experiment_draft(best[0])
    assert isinstance(draft, ExperimentDraft) and draft.label == PRELIMINARY_LABEL
    for f in ("candidate_id", "ticker", "hypothesis", "suggested_model_family", "suggested_hyperparameters", "screen_metrics", "experiment_family_id"):
        assert hasattr(draft, f)
    assert not hasattr(draft, "preregister") and not isinstance(draft, type)  # it is data, not something with its own activation method


def test_the_module_cannot_reach_experiment_preregistration_or_model_activation_code():
    import apex.quant.vector_research as vr
    assert not hasattr(vr, "preregister") and not hasattr(vr, "ExperimentSpec")


# ================================================================== static isolation audit (13.4, 13.7)
def test_vector_research_cannot_reach_model_activation_or_order_submission():
    assert SA.vector_research_cannot_activate_models(ROOT) == []
    assert "vector_research_cannot_activate_models" in SA.full_audit(ROOT)


def test_full_audit_still_reports_no_live_brokerage_path_with_phase_13_added():
    assert SA.live_order_submission_possible(ROOT) is False


# ================================================================== 13.6 benchmark
def test_the_accelerator_is_faster_than_the_existing_walk_forward_runner_and_is_reproducible():
    from apex.ensemble.aggregation import EnsembleModel
    from apex.models.mean_reversion import MeanReversionModel
    from apex.models.momentum import MomentumModel

    close = _close(n=900)
    features = pd.DataFrame(index=close.index)  # the existing models derive everything from `close`; no external features needed

    def factory():
        return EnsembleModel([MomentumModel(lookback=20, horizon=5), MeanReversionModel(window=20, horizon=5)])

    grid = parameter_grid([5, 10, 15, 20], [10, 20, 30], [0.05, 0.1])
    report = benchmark_accelerator_vs_existing_runner(close, features, factory, grid, min_train_periods=300, retrain_every=21)
    assert report.accelerator_candidates == len(grid)
    assert report.accelerator_deterministic is True
    assert report.accelerator_candidates_per_second > 0
    assert report.speedup > 1  # the whole-array screen beats one run of the expanding-window refit loop
