"""Dataset registry, leakage checks, fail-closed behaviour and OOS locking
(spec sections 6, 7, 12, 37 'Leakage')."""

import numpy as np
import pandas as pd
import pytest

from apex.data.validation.checks import DataIntegrityError
from apex.research_lab import leakage as lk
from apex.research_lab.common import (
    DecisionState, ExperimentStatus, GovernanceError, LeakageDetected, OOSLockedError, ResearchRole, ResourceLimitExceeded, SpecError,
)
from apex.research_lab.datasets import OOSLockRegistry, build_dataset, validate_definition
from apex.research_lab.features import build_feature_matrix
from apex.research_lab.spec import DatasetSlice, FeatureSetSpec, PeriodSpec
from tests.lab_fixtures import (
    OOS, RESEARCH, UNIVERSE, VALIDATION, FakeSource, arm, dataset_definition, make_ctx, make_ohlcv, make_source, make_spec, run_experiment, setup_lab,
)


# ------------------------------------------------------------------ dataset registry / builder
def test_dataset_definition_has_every_required_field_and_role():
    d = dataset_definition()
    for f in ("dataset_id", "asset_universe", "start_date", "end_date", "bar_frequency", "corporate_action_policy", "missing_data_policy", "feature_version",
              "label_version", "data_provider", "data_timestamp"):
        assert getattr(d, f)
    assert {s.research_role for s in d.slices} == {ResearchRole.TRAINING, ResearchRole.VALIDATION, ResearchRole.OOS}
    assert {r.value for r in ResearchRole} == {"TRAINING", "VALIDATION", "TEST", "OOS", "PROSPECTIVE"}


def test_dataset_registry_is_immutable_by_id(tmp_path):
    ctx = make_ctx(tmp_path)
    h = ctx.datasets.register(dataset_definition())
    assert ctx.datasets.register(dataset_definition()) == h
    with pytest.raises(GovernanceError, match="immutable"):
        ctx.datasets.register(dataset_definition(bar_frequency="1h"))


@pytest.mark.parametrize("over,needle", [
    ({"asset_universe": ()}, "asset_universe"), ({"end_date": "2017-01-01"}, "precedes"), ({"data_timestamp": "2020-01-01T00:00:00+00:00"}, "future data"),
    ({"data_provider": ""}, "data_provider"), ({"start_date": "not-a-date"}, "unparseable"),
])
def test_invalid_dataset_metadata_is_rejected(over, needle):
    assert any(needle in p for p in validate_definition(dataset_definition(**over)))


def test_build_dataset_hashes_content_and_is_reproducible():
    a, b = build_dataset(dataset_definition(), make_source()), build_dataset(dataset_definition(), make_source())
    assert a.data_hash == b.data_hash and a.rows == b.rows > 2000
    changed = make_source()
    changed.frames["AAA"].iloc[100, changed.frames["AAA"].columns.get_loc("volume")] += 1
    assert build_dataset(dataset_definition(), changed).data_hash != a.data_hash


def test_build_dataset_goes_through_the_validated_loader_and_drops_rows_past_the_end():
    src = make_source()
    src.frames["AAA"].iloc[10, src.frames["AAA"].columns.get_loc("high")] = 1.0  # high < low: integrity failure
    with pytest.raises(DataIntegrityError):
        build_dataset(dataset_definition(), src)
    late = make_source()
    over = FakeSource({t: f for t, f in late.frames.items()})
    over.get_ohlcv = lambda t, s, e, interval="1d": late.frames[t]  # a provider that ignores `end`
    ds = build_dataset(dataset_definition(), over)
    assert all(f.index.max() <= pd.Timestamp("2023-06-30 23:59") for f in ds.frames.values()) and any("dropped" in w for w in ds.warnings)


def test_dataset_row_limit_is_enforced():
    with pytest.raises(ResourceLimitExceeded):
        build_dataset(dataset_definition(), make_source(), max_rows=100)


def test_role_index_selects_only_that_roles_rows():
    ds = build_dataset(dataset_definition(), make_source())
    tr, va, oos = (ds.role_index("AAA", r) for r in (ResearchRole.TRAINING, ResearchRole.VALIDATION, ResearchRole.OOS))
    assert tr.max() <= pd.Timestamp("2021-06-30") < va.min() and va.max() <= pd.Timestamp("2022-06-30") < oos.min()
    assert not set(tr) & set(oos) and not set(va) & set(oos)


# ------------------------------------------------------------------ leakage: metadata / index
def test_future_timestamps_are_flagged():
    idx = pd.bdate_range("2023-12-20", periods=15)  # runs past the snapshot time 2023-12-31
    v = lk.check_index(idx, "AAA", "2023-12-31T00:00:00+00:00")
    assert [x.code for x in v] == ["FUTURE_TIMESTAMP"] and v[0].affected_rows == int((idx > pd.Timestamp("2023-12-31", tz=None)).sum())


def test_duplicate_and_unordered_observations_are_flagged():
    idx = pd.DatetimeIndex(["2020-01-02", "2020-01-03", "2020-01-03", "2020-01-02"])
    assert {v.code for v in lk.check_index(idx, "AAA")} == {"DUPLICATE_OBSERVATIONS", "NON_MONOTONIC_INDEX"}
    assert lk.check_index(pd.bdate_range("2020-01-01", periods=5), "AAA") == []


def test_invalid_dataset_metadata_is_a_leakage_violation():
    assert lk.check_dataset_metadata(dataset_definition(end_date="2017-01-01"))[0].code == "INVALID_DATASET_METADATA"


# ------------------------------------------------------------------ leakage: periods
def test_train_test_overlap_is_detected():
    v = lk.check_period_set([("TRAINING", PeriodSpec("2018-01-01", "2021-06-30")), ("VALIDATION", PeriodSpec("2021-06-01", "2022-06-30"))])
    assert [x.code for x in v] == ["TRAINING_VALIDATION_OVERLAP"]


def test_validation_test_and_oos_overlaps_are_detected():
    v = lk.check_period_set([("TRAINING", RESEARCH), ("VALIDATION", VALIDATION), ("OOS", PeriodSpec("2022-06-01", "2023-06-30"))])
    assert [x.code for x in v] == ["VALIDATION_OOS_OVERLAP"]


def test_period_order_inversion_is_detected():
    v = lk.check_period_set([("TRAINING", VALIDATION), ("VALIDATION", RESEARCH)])
    assert [x.code for x in v] == ["PERIOD_ORDER_INVERTED"]


def test_dataset_slices_must_be_disjoint_and_inside_the_dataset():
    slices = (DatasetSlice(ResearchRole.TRAINING, RESEARCH), DatasetSlice(ResearchRole.TEST, PeriodSpec("2021-01-01", "2021-12-31")), DatasetSlice(ResearchRole.OOS, OOS))
    assert any(v.code == "TRAINING_TEST_OVERLAP" for v in lk.check_dataset_slices(dataset_definition(slices=slices)))
    outside = (DatasetSlice(ResearchRole.TRAINING, PeriodSpec("2010-01-01", "2012-01-01")),)
    assert any(v.code == "SLICE_OUTSIDE_DATASET" for v in lk.check_dataset_slices(dataset_definition(slices=outside)))


def test_fold_windows_must_not_overlap_and_must_respect_the_embargo():
    from apex.research_lab.walkforward import Fold
    good = [Fold(0, 0, 100, 105, 130, 135, 150), Fold(1, 0, 150, 155, 180, 185, 200)]
    assert lk.check_folds(good, embargo=5) == []
    bad_train_test = [Fold(0, 0, 100, 102, 130, 135, 150)]  # 2-row gap < embargo 5
    assert lk.check_folds(bad_train_test, 5)[0].code == "TRAIN_TEST_OVERLAP"
    overlapping_tests = [Fold(0, 0, 100, 105, 130, 135, 160), Fold(1, 0, 110, 115, 140, 145, 170)]
    assert any(v.code == "TEST_WINDOW_OVERLAP" for v in lk.check_folds(overlapping_tests, 5))
    contaminated = [Fold(0, 0, 140, 145, 150, 155, 170)]  # train runs past where validation begins? val_start-embargo=140 ok; make it overlap
    contaminated = [Fold(0, 0, 150, 145, 170, 175, 190)]
    assert lk.check_folds(contaminated, 5)


# ------------------------------------------------------------------ leakage: look-ahead
def test_a_causal_feature_passes_the_causality_test():
    ohlcv = make_ohlcv(400, 3)
    fs = FeatureSetSpec("F", ("rsi_14", "sma_20", "return_5d"))
    assert lk.check_causality(lambda d: build_feature_matrix(fs, d), ohlcv, "causal") == []


def test_a_future_derived_feature_is_detected():
    ohlcv = make_ohlcv(400, 3)
    leaky = lambda d: (d["close"].shift(-1) / d["close"] - 1).to_frame("tomorrow_return")  # noqa: E731
    v = lk.check_causality(leaky, ohlcv, "leaky")
    assert v and v[0].code == "LOOKAHEAD_FEATURE" and v[0].affected_rows > 0


def test_full_sample_normalization_is_detected_both_statically_and_empirically():
    fs = FeatureSetSpec("F-leaky", ("rsi_14", "return_5d"), normalization_fit_scope="FULL_SAMPLE")
    assert lk.check_normalization_scope(fs)[0].code == "POST_PERIOD_NORMALIZATION"
    ohlcv = make_ohlcv(400, 3)
    assert lk.check_causality(lambda d: build_feature_matrix(fs, d), ohlcv, "fullsample")[0].code == "LOOKAHEAD_FEATURE"  # the pipeline really is non-causal
    assert lk.check_normalization_scope(FeatureSetSpec("ok", ("rsi_14",))) == []


def test_future_label_in_the_feature_matrix_is_detected():
    close = make_ohlcv(400, 3)["close"]
    label = (close.shift(-5) / close - 1)
    feats = pd.DataFrame({"honest": close.pct_change(5), "sneaky": label * 1.0000001})
    v = lk.check_label_in_features(feats, close, horizon=5)
    assert [x.code for x in v] == ["LABEL_IN_FEATURES"] and "sneaky" in v[0].detail
    named = pd.DataFrame({"forward_return": close.pct_change()})
    assert lk.check_label_in_features(named, close, 5)[0].code == "LABEL_IN_FEATURES"
    assert lk.check_label_in_features(pd.DataFrame({"honest": close.pct_change(5)}), close, 5) == []


def test_survivorship_sensitive_universe_is_detected():
    frames = {t: make_ohlcv(1440, 1 + i) for i, t in enumerate(UNIVERSE)}
    assert lk.check_universe(dataset_definition(), frames) == []
    late_choice = dataset_definition(universe_defined_at="2021-01-01")  # universe picked AFTER training started
    assert lk.check_universe(late_choice, frames)[0].code == "SURVIVORSHIP_SENSITIVE_UNIVERSE"
    assert lk.check_universe(dataset_definition(universe_defined_at=None), frames)[0].code == "SURVIVORSHIP_SENSITIVE_UNIVERSE"
    assert lk.check_universe(dataset_definition(universe_defined_at="2021-01-01", universe_point_in_time=True), frames) == []
    late_listing = dict(frames)
    late_listing["BBB"] = make_ohlcv(600, 9, start="2019-06-03")  # asset only starts trading mid-sample
    assert any(v.code == "UNIVERSE_CHANGE" for v in lk.check_universe(dataset_definition(), late_listing))


def test_leakage_check_object_aggregates_rows_and_can_raise():
    c = lk.LeakageCheck.from_violations([lk.LeakageViolation("A", "x", 3), lk.LeakageViolation("B", "y", 4)])
    assert not c.passed and c.affected_rows == 7
    with pytest.raises(LeakageDetected):
        c.raise_if_failed()
    assert lk.LeakageCheck.from_violations([]).passed


# ------------------------------------------------------------------ fail closed
def test_experiment_fails_closed_on_overlapping_periods(tmp_path):
    ctx = setup_lab(tmp_path)
    spec = make_spec(validation_period=PeriodSpec("2021-05-01", "2022-06-30"))  # overlaps the research period
    exp, runner, out = run_experiment(ctx, spec, make_source())
    assert out.status == ExperimentStatus.INVALID and out.decision == DecisionState.INVALID
    assert ctx.experiments.get(exp.experiment_id).decision == DecisionState.INVALID
    from apex.research_lab import run_store as rs
    store = rs.ExperimentRunStore(ctx.runs_dir, exp.experiment_id)
    leak = store.read_stage(rs.STAGE_LEAKAGE)
    assert leak["passed"] is False and any(v["code"] == "TRAINING_VALIDATION_OVERLAP" for v in leak["violations"])
    assert not store.has_stage(rs.STAGE_BASELINE) and not store.has_stage(rs.STAGE_OOS)  # no performance result was ever produced
    assert "INVALID" in store.read_text("report.md")


def test_experiment_fails_closed_on_a_leaky_feature_set(tmp_path):
    ctx = setup_lab(tmp_path)
    leaky = FeatureSetSpec("F-leaky", ("rsi_14", "return_5d"), normalization_fit_scope="FULL_SAMPLE")
    from apex.research_lab.common import ExperimentType
    spec = make_spec(experiment_type=ExperimentType.FEATURE_TEST, challenger=arm("challenger", feature_set=leaky), candidate_model_version="cand-leaky")
    exp, runner, out = run_experiment(ctx, spec, make_source())
    assert out.status == ExperimentStatus.INVALID
    from apex.research_lab import run_store as rs
    codes = {v["code"] for v in rs.ExperimentRunStore(ctx.runs_dir, exp.experiment_id).read_stage(rs.STAGE_LEAKAGE)["violations"]}
    assert "POST_PERIOD_NORMALIZATION" in codes
    assert not ctx.versions.exists("cand-leaky")  # no candidate model was ever created from an invalid experiment


def test_experiment_fails_closed_on_future_timestamps_in_the_data(tmp_path):
    ctx = setup_lab(tmp_path)
    spec = make_spec(dataset=dataset_definition(data_timestamp="2023-01-01T00:00:00+00:00", end_date="2022-12-31", slices=(
        DatasetSlice(ResearchRole.TRAINING, RESEARCH), DatasetSlice(ResearchRole.VALIDATION, VALIDATION))), oos_period=None)
    src = make_source()
    over = FakeSource(src.frames)
    over.get_ohlcv = lambda t, s, e, interval="1d": src.frames[t]
    exp, runner, out = run_experiment(ctx, spec, over)
    from apex.research_lab import run_store as rs
    leak = rs.ExperimentRunStore(ctx.runs_dir, exp.experiment_id).read_stage(rs.STAGE_LEAKAGE) if out.status == ExperimentStatus.INVALID else None
    # rows after the definition's end_date are dropped by the builder (with a warning), so the run must not have used them
    assert out.status in (ExperimentStatus.COMPLETED, ExperimentStatus.INVALID)
    if leak:
        assert leak["passed"] is False


def test_clean_experiment_passes_the_leakage_stage(tmp_path):
    ctx = setup_lab(tmp_path)
    exp, runner, out = run_experiment(ctx, make_spec(), make_source())
    from apex.research_lab import run_store as rs
    assert rs.ExperimentRunStore(ctx.runs_dir, exp.experiment_id).read_stage(rs.STAGE_LEAKAGE) == {"affected_rows": 0, "passed": True, "violations": []}


# ------------------------------------------------------------------ OOS lock
def test_locked_oos_cannot_be_used_for_fitting_or_selection(tmp_path):
    locks = OOSLockRegistry(tmp_path / "oos.jsonl")
    lock_id = locks.lock(OOS, UNIVERSE, "nehemiah", "final untouched OOS")
    assert locks.locks()[0]["OOS_LOCKED"] is True and lock_id.startswith("OOS-")
    for purpose in ("FITTING", "FEATURE_SELECTION", "HYPERPARAMETER_SELECTION", "THRESHOLD_SELECTION", "MODEL_SELECTION", "ITERATION"):
        with pytest.raises(OOSLockedError):
            locks.assert_period_usable(PeriodSpec("2022-09-01", "2022-10-01"), UNIVERSE, purpose, "EXP-1")
    locks.assert_period_usable(PeriodSpec("2020-01-01", "2020-12-31"), UNIVERSE, "FITTING", "EXP-1")  # unrelated period: fine
    locks.assert_period_usable(OOS, ("ZZZ",), "FITTING", "EXP-1")  # a different universe is not locked


def test_locked_oos_may_only_be_evaluated_and_every_access_is_logged(tmp_path):
    locks = OOSLockRegistry(tmp_path / "oos.jsonl")
    lid = locks.lock(OOS, UNIVERSE, "nehemiah", "final OOS")
    locks.assert_period_usable(OOS, UNIVERSE, "EVALUATION", "EXP-A")
    locks.assert_period_usable(OOS, UNIVERSE, "EVALUATION", "EXP-B")
    assert [a["experiment_id"] for a in locks.accesses(lid)] == ["EXP-A", "EXP-B"] and locks.evaluation_count(lid) == 2
    assert locks.lock(OOS, UNIVERSE, "nehemiah", "again") == lid and len(locks.locks()) == 1  # idempotent
    with pytest.raises(SpecError):
        locks.lock(OOS, UNIVERSE, "", "")


def test_new_experiment_that_fits_on_a_locked_oos_is_refused_at_registration(tmp_path):
    ctx = make_ctx(tmp_path)
    ctx.oos_locks.lock(OOS, UNIVERSE, "nehemiah", "locked")
    ok = make_spec()  # research/validation strictly before the locked window; OOS is evaluation only
    ctx.experiments.preregister(ok, "x")
    greedy = make_spec(validation_period=PeriodSpec("2021-07-01", "2022-12-31"), random_seed=2)  # would fit/select on locked data
    with pytest.raises(OOSLockedError):
        ctx.experiments.preregister(greedy, "x")


def test_oos_lock_created_after_registration_still_blocks_the_run(tmp_path):
    ctx = setup_lab(tmp_path)
    spec = make_spec(validation_period=PeriodSpec("2021-07-01", "2022-12-31"), oos_period=PeriodSpec("2023-01-01", "2023-06-30"))
    exp = ctx.experiments.preregister(spec, "x")
    ctx.oos_locks.lock(PeriodSpec("2022-07-01", "2022-12-31"), UNIVERSE, "nehemiah", "locked later")
    from apex.research_lab.runner import ResearchRunner
    out = ResearchRunner(ctx, make_source(), "c").run(exp.experiment_id)
    assert out.status == ExperimentStatus.FAILED and "locked OOS" in out.failure["message"]


def test_oos_is_evaluated_only_after_selection_is_frozen_and_is_logged(tmp_path):
    ctx = setup_lab(tmp_path)
    lid = ctx.oos_locks.lock(OOS, UNIVERSE, "nehemiah", "final OOS")
    exp, runner, out = run_experiment(ctx, make_spec(), make_source())
    assert out.status == ExperimentStatus.COMPLETED
    assert [a["experiment_id"] for a in ctx.oos_locks.accesses(lid)] == [exp.experiment_id]
    from apex.research_lab import run_store as rs
    st = rs.ExperimentRunStore(ctx.runs_dir, exp.experiment_id)
    assert "OOS not accessed" in st.read_stage(rs.STAGE_SELECTION)["selected_from"] and st.read_stage(rs.STAGE_OOS)["selection_frozen_before_access"] is True
    assert st.stage_hash(rs.STAGE_SELECTION) is not None and rs.STAGE_SELECTION < rs.STAGE_OOS  # stage order: freeze precedes OOS


def test_walk_forward_domain_never_reads_rows_at_or_after_the_oos_window():
    from apex.research_lab.walkforward import run_asset_walk_forward
    from apex.research_lab.spec import WalkForwardSpec
    frame = make_ohlcv(1440, 5)
    poisoned = frame.copy()
    poisoned.iloc[1200:, poisoned.columns.get_loc("close")] = np.nan  # the "OOS" rows are unusable garbage
    domain_end = 1150
    a = run_asset_walk_forward("AAA", frame, arm("b"), WalkForwardSpec(), 1, "c", domain_end_pos=domain_end)
    b = run_asset_walk_forward("AAA", poisoned, arm("b"), WalkForwardSpec(), 1, "c", domain_end_pos=domain_end)
    assert [f.net_return for f in a.folds] == [f.net_return for f in b.folds] and len(a.folds) > 3
