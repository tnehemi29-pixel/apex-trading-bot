"""Challenger model framework, artifacts, feature-set registry and walk-forward
evaluation (spec sections 8-11, 36, 37 'Models', 'Walk-Forward')."""

import json

import numpy as np
import pandas as pd
import pytest

from apex.ensemble.aggregation import EnsembleModel
from apex.models.mean_reversion import MeanReversionModel
from apex.models.momentum import MomentumModel
from apex.portfolio.sizing import SizingContext, volatility_target_sizing
from apex.research.backtest import net_strategy_returns
from apex.research_lab.common import GovernanceError, IntegrityError, SpecError
from apex.research_lab.features import V1_FEATURE_SET, FeatureSetRegistry, build_feature_matrix
from apex.research_lab.models import KNOWN_FAMILIES, ArtifactStore, create_adapter, fit_config
from apex.research_lab.spec import FeatureSetSpec, ModelSpec, WalkForwardSpec
from apex.research_lab.walkforward import (
    count_trades, generate_folds, modal_config, run_asset_walk_forward, summarize_net, window_returns,
)
from tests.lab_fixtures import arm, make_ohlcv


@pytest.fixture(scope="module")
def frame():
    return make_ohlcv(900, 21, ar=0.3)


# ------------------------------------------------------------------ adapters
def test_the_framework_covers_the_existing_families_plus_one_numpy_ridge():
    assert KNOWN_FAMILIES == ("APEX_ENSEMBLE", "MOMENTUM", "MEAN_REVERSION", "RIDGE_FEATURES")


def test_apex_ensemble_adapter_reproduces_the_existing_frozen_v1_ensemble_exactly(frame):
    close, feats = frame["close"], frame[[]]
    ref = EnsembleModel([MomentumModel(lookback=20, horizon=5), MeanReversionModel(window=20, horizon=5)]).fit(feats, close).predict(feats, close)
    ad = create_adapter("APEX_ENSEMBLE", {"momentum_lookback": 20, "mean_reversion_window": 20, "horizon": 5}).fit(feats, close)
    out = ad.predict(feats, close)
    pd.testing.assert_series_equal(out.expected_return, ref.expected_return)
    pd.testing.assert_series_equal(out.confidence, ref.confidence)
    pd.testing.assert_series_equal(ad.predict_proba(feats, close), ref.probability_positive)


def test_metadata_carries_every_required_field(frame):
    ad = create_adapter("MOMENTUM", {"lookback": 10, "horizon": 5}, "F1", random_seed=3, code_version="abc").fit(frame[[]], frame["close"])
    m = ad.metadata()
    assert m.model_family == "MOMENTUM" and m.hyperparameters == {"horizon": 5, "lookback": 10} and m.feature_set_version == "F1" and m.random_seed == 3
    assert m.code_version == "abc" and m.training_period == {"start": str(frame.index[0].date()), "end": str(frame.index[-1].date())}
    assert m.artifact_hash == ad.artifact_hash() and len(m.artifact_hash) == 64 and m.model_id.startswith("MOMENTUM-")


def test_fitting_is_deterministic_and_artifact_hash_is_stable(frame):
    a = fit_config("APEX_ENSEMBLE", {}, frame[[]], frame["close"], "F", 5, "c")
    b = fit_config("APEX_ENSEMBLE", {}, frame[[]], frame["close"], "F", 5, "c")
    assert a.artifact_hash() == b.artifact_hash()
    other_seed = fit_config("APEX_ENSEMBLE", {}, frame[[]], frame["close"], "F", 6, "c")
    assert other_seed.artifact_hash() != a.artifact_hash()  # the seed is part of the recorded identity
    other_params = fit_config("APEX_ENSEMBLE", {"momentum_lookback": 30}, frame[[]], frame["close"], "F", 5, "c")
    assert other_params.artifact_hash() != a.artifact_hash()


def test_adapter_refits_from_scratch_no_state_carried_between_windows(frame):
    ad = create_adapter("MOMENTUM", {"lookback": 20})
    ad.fit(frame[[]].iloc[:300], frame["close"].iloc[:300])
    first = ad.get_state()
    ad.fit(frame[[]].iloc[300:700], frame["close"].iloc[300:700])
    fresh = create_adapter("MOMENTUM", {"lookback": 20}).fit(frame[[]].iloc[300:700], frame["close"].iloc[300:700])
    assert ad.get_state() == fresh.get_state() and ad.get_state() != first


def test_unfitted_model_has_no_artifact():
    with pytest.raises(RuntimeError):
        create_adapter("MOMENTUM").artifact_hash()


def test_unknown_families_are_refused_everywhere():
    with pytest.raises(SpecError):
        create_adapter("os.system")


def test_ridge_feature_model_uses_engineered_features_and_is_causal(frame):
    fs = FeatureSetSpec("F-ridge", ("rsi_14", "return_5d", "hist_vol_20"))
    feats = build_feature_matrix(fs, frame)
    ad = create_adapter("RIDGE_FEATURES", {"alpha": 5.0, "horizon": 5}, fs.feature_set_version).fit(feats.iloc[:600], frame["close"].iloc[:600])
    out = ad.predict(feats, frame["close"])
    assert out.expected_return.iloc[400:].notna().all() and (out.probability_positive.dropna().between(0, 1)).all()
    assert list(ad.get_state()["names"]) == ["rsi_14", "return_5d", "hist_vol_20"]
    from apex.research_lab.leakage import check_causality
    assert check_causality(lambda d: ad.predict(build_feature_matrix(fs, d), d["close"]).expected_return.to_frame("er"), frame, "ridge") == []


def test_ridge_needs_enough_rows(frame):
    from apex.models.linear_alpha import InsufficientTrainingDataError
    fs = FeatureSetSpec("F", ("rsi_14",))
    with pytest.raises(InsufficientTrainingDataError):
        create_adapter("RIDGE_FEATURES").fit(build_feature_matrix(fs, frame).iloc[:40], frame["close"].iloc[:40])


# ------------------------------------------------------------------ artifacts
def test_artifact_roundtrip_gives_identical_predictions_without_pickle(tmp_path, frame):
    store = ArtifactStore(tmp_path / "art")
    ad = fit_config("APEX_ENSEMBLE", {}, frame[[]], frame["close"], "F", 1, "c")
    h = store.save(ad)
    assert store.path_for(h).suffix == ".json" and json.loads(store.path_for(h).read_text())["family"] == "APEX_ENSEMBLE"  # plain JSON, not a pickle
    loaded = store.load(h)
    pd.testing.assert_series_equal(loaded.predict(frame[[]], frame["close"]).expected_return, ad.predict(frame[[]], frame["close"]).expected_return)
    assert loaded.artifact_hash() == h and loaded.metadata().model_id == ad.metadata().model_id and store.verify(h)


def test_ridge_artifact_roundtrip(tmp_path, frame):
    fs = FeatureSetSpec("F-ridge", ("rsi_14", "return_5d"))
    feats = build_feature_matrix(fs, frame)
    ad = fit_config("RIDGE_FEATURES", {"alpha": 2.0}, feats, frame["close"], fs.feature_set_version, 1, "c")
    store = ArtifactStore(tmp_path / "art")
    loaded = store.load(store.save(ad))
    np.testing.assert_allclose(loaded.predict(feats, frame["close"]).expected_return.dropna(), ad.predict(feats, frame["close"]).expected_return.dropna())


def test_corrupted_artifact_is_detected(tmp_path, frame):
    store = ArtifactStore(tmp_path / "art")
    h = store.save(fit_config("MOMENTUM", {}, frame[[]], frame["close"], "F", 1, "c"))
    p = store.path_for(h)
    p.write_text(p.read_text().replace('"family"', '"famil1"'))
    assert not store.verify(h)
    with pytest.raises(IntegrityError, match="corrupt"):
        store.load(h)
    with pytest.raises(IntegrityError, match="not found"):
        store.load("0" * 64)


def test_a_tampered_artifact_naming_an_unknown_family_cannot_execute_anything(tmp_path):
    from apex.research_lab.common import canonical_json, sha256_hex
    store = ArtifactStore(tmp_path / "art")
    payload = canonical_json({"family": "os.system", "hyperparameters": {}, "state": {}, "feature_set_version": "F", "training_period": None, "random_seed": 0, "code_version": "c"})
    h = sha256_hex(payload)  # even with a self-consistent hash, only whitelisted families load
    store.dir.mkdir(parents=True)
    store.path_for(h).write_text(payload)
    with pytest.raises(SpecError):
        store.load(h)


def test_bundles_verify_members(tmp_path, frame):
    store = ArtifactStore(tmp_path / "art")
    m1 = store.save(fit_config("MOMENTUM", {}, frame[[]], frame["close"], "F", 1, "c"))
    m2 = store.save(fit_config("MEAN_REVERSION", {}, frame[[]], frame["close"], "F", 1, "c"))
    b = store.save_bundle({"AAA": m1, "BBB": m2})
    assert store.verify_bundle(b) and set(store.load_bundle(b)) == {"AAA", "BBB"} and store.save_bundle({"BBB": m2, "AAA": m1}) == b
    store.path_for(m2).write_text("{}")
    assert not store.verify_bundle(b)  # a corrupt member invalidates the bundle


# ------------------------------------------------------------------ feature-set registry
def test_new_feature_sets_are_research_only_until_promoted(tmp_path):
    reg = FeatureSetRegistry(tmp_path / "f.jsonl")
    reg.register(V1_FEATURE_SET, active_baseline=True)
    new = FeatureSetSpec("F-new", ("rsi_14",))
    reg.register(new)
    assert reg.status("V1-CLOSE-ONLY") == "ACTIVE" and reg.status("F-new") == "RESEARCH_ONLY" and reg.is_research_only("F-new") and reg.status("nope") is None
    reg.mark_active("F-new", "ACT-1")
    assert reg.status("F-new") == "ACTIVE"


def test_feature_sets_are_immutable_by_version(tmp_path):
    reg = FeatureSetRegistry(tmp_path / "f.jsonl")
    reg.register(FeatureSetSpec("F", ("rsi_14",)))
    assert reg.register(FeatureSetSpec("F", ("rsi_14",))) == reg.get("F")["hash"]
    with pytest.raises(GovernanceError, match="immutable"):
        reg.register(FeatureSetSpec("F", ("rsi_14", "sma_20")))


def test_feature_snapshot_records_all_required_metadata():
    fs = FeatureSetSpec("F", ("rsi_14",), feature_parameters={"normalization_window": 100}, normalization_method="TRAILING_ZSCORE", missing_value_method="DROP_ROWS",
                        lookback_windows=(14, 100))
    d = json.loads(__import__("apex.research_lab.common", fromlist=["canonical_json"]).canonical_json(fs))
    for k in ("feature_set_version", "feature_names", "feature_parameters", "normalization_method", "missing_value_method", "lookback_windows"):
        assert k in d


# ------------------------------------------------------------------ fold generation
def test_folds_are_chronological_non_overlapping_and_respect_the_embargo():
    wf = WalkForwardSpec(initial_train=200, validation=50, test=30, step=30, embargo=5)
    folds = generate_folds(600, wf)
    assert len(folds) == 11 and folds[0].train_end == 200 and folds[0].val_start == 205 and folds[0].test_start == 260 and folds[0].test_end == 290
    for f in folds:
        assert f.train_start < f.train_end <= f.val_start - 5 and f.val_start < f.val_end <= f.test_start - 5 and f.test_start < f.test_end <= 600
    for a, b in zip(folds, folds[1:]):
        assert b.test_start >= a.test_end and b.train_end > a.train_end and b.index == a.index + 1
    from apex.research_lab.leakage import check_folds
    assert check_folds(folds, 5) == []


def test_expanding_windows_all_start_at_zero_and_rolling_windows_slide():
    exp = generate_folds(600, WalkForwardSpec(initial_train=200, validation=50, test=30, step=30, embargo=5))
    assert {f.train_start for f in exp} == {0}
    roll = generate_folds(600, WalkForwardSpec(scheme="ROLLING", rolling_train=150, initial_train=200, validation=50, test=30, step=30, embargo=5))
    assert [f.train_end - f.train_start for f in roll] == [150] * len(roll) and roll[1].train_start == roll[0].train_start + 30


def test_no_folds_when_history_is_too_short_and_overlapping_steps_are_refused():
    assert generate_folds(100, WalkForwardSpec()) == []
    with pytest.raises(SpecError):
        generate_folds(600, WalkForwardSpec(test=63, step=10))


# ------------------------------------------------------------------ fold evaluation
def test_every_fold_is_recorded_individually_with_all_required_fields(frame):
    r = run_asset_walk_forward("AAA", frame, arm("b", (ModelSpec("MOMENTUM", {"lookback": 10}), ModelSpec("MOMENTUM", {"lookback": 20}))), WalkForwardSpec(initial_train=300, validation=60, test=40, step=40),
                               7, "c")
    assert len(r.folds) == len(generate_folds(900, WalkForwardSpec(initial_train=300, validation=60, test=40, step=40))) >= 5
    for f in r.folds:
        for field in ("train_period", "validation_period", "test_period", "trade_count", "net_return", "sharpe", "max_drawdown", "win_rate", "costs"):
            assert hasattr(f, field)
        assert f.train_period["end"] < f.validation_period["start"] < f.validation_period["end"] < f.test_period["start"]  # chronological
        assert len(f.validation_scores) == 2 and all(s["config_id"] for s in f.validation_scores)  # EVERY configuration evaluated is stored
    assert set(r.test_frames) == {f.fold_index for f in r.folds}


def test_costs_are_charged_on_entry_within_the_window():
    idx = pd.bdate_range("2024-01-01", periods=5)
    pos = pd.Series([0.5, 0.5, 0.0, 0.0, -0.5], index=idx)
    ret = pd.Series([0.01, 0.02, -0.01, 0.0, 0.03], index=idx)
    w = window_returns(pos, ret, cost_bps=10)
    assert w["turnover"].tolist() == pytest.approx([0.5, 0.0, 0.5, 0.0, 0.5])
    assert w["cost"].tolist() == pytest.approx([0.5 * 0.001, 0, 0.5 * 0.001, 0, 0.5 * 0.001])  # first day pays the entry
    assert w["gross"].tolist() == pytest.approx([0.0, 0.5 * 0.02, 0.5 * -0.01, 0.0, 0.0])  # position[t-1] earns return[t]
    assert w["net"].tolist() == pytest.approx((w["gross"] - w["cost"]).tolist())


def test_window_accounting_matches_the_existing_backtest_formula():
    idx = pd.bdate_range("2024-01-01", periods=8)
    rng = np.random.default_rng(0)
    pos = pd.Series(rng.choice([0.0, 0.3, -0.3], size=8), index=idx)
    ret = pd.Series(rng.normal(0, 0.01, 8), index=idx)
    ours = window_returns(pos, ret, 5.0)["net"]
    ref = net_strategy_returns(pd.concat([pd.Series([0.0], index=[idx[0] - pd.Timedelta(days=1)]), pos]), pd.concat([pd.Series([0.0], index=[idx[0] - pd.Timedelta(days=1)]), ret]), 5.0).iloc[1:]
    np.testing.assert_allclose(ours.to_numpy(), ref.fillna(0).to_numpy())


def test_trade_counting():
    assert count_trades(pd.Series([0, 0.5, 0.5, 0, 0.3, -0.3, -0.3])) == 3  # entry, entry, sign flip
    assert count_trades(pd.Series([0.0, 0.0])) == 0 and count_trades(pd.Series([0.4, 0.4])) == 1


def test_summarize_net_never_returns_nan(frame):
    s = summarize_net(pd.Series([0.0] * 30))
    assert s["sharpe"] is None and s["net_return"] == 0.0  # zero variance -> undefined, not NaN/inf
    assert summarize_net(pd.Series(dtype=float))["net_return"] is None


def test_hyperparameter_selection_uses_validation_only_and_ties_break_by_listed_order(frame):
    twin = (ModelSpec("MOMENTUM", {"lookback": 20}), ModelSpec("MOMENTUM", {"lookback": 20, "horizon": 5}))  # different specs, identical behaviour
    r = run_asset_walk_forward("AAA", frame, arm("b", twin), WalkForwardSpec(initial_train=300, validation=60, test=40, step=40), 7, "c")
    assert all(f.selected_config_id == twin[0].config_id() for f in r.folds)  # equal validation scores: the first listed wins, deterministically


def test_walk_forward_is_deterministic(frame):
    a = run_asset_walk_forward("AAA", frame, arm("b"), WalkForwardSpec(initial_train=300, validation=60, test=40, step=40), 7, "c")
    b = run_asset_walk_forward("AAA", frame, arm("b"), WalkForwardSpec(initial_train=300, validation=60, test=40, step=40), 7, "c")
    assert [(f.net_return, f.trade_count, f.selected_config_id) for f in a.folds] == [(f.net_return, f.trade_count, f.selected_config_id) for f in b.folds]


def test_independent_recomputation_of_one_fold_matches(frame):
    """Fold 0 of the baseline, rebuilt by hand from the existing model + sizing + accounting code."""
    from apex.regime.labeling import threshold_regime
    wf = WalkForwardSpec(initial_train=300, validation=60, test=40, step=40, embargo=5)
    r = run_asset_walk_forward("AAA", frame, arm("b"), wf, 7, "c")
    f0 = generate_folds(len(frame), wf)[0]
    close = frame["close"]
    model = EnsembleModel([MomentumModel(lookback=20, horizon=5), MeanReversionModel(window=20, horizon=5)]).fit(frame[[]].iloc[:f0.val_end], close.iloc[:f0.val_end])
    out = model.predict(frame[[]].iloc[:f0.test_end], close.iloc[:f0.test_end])
    regimes = threshold_regime(close.iloc[:len(frame)], 20, 20)
    pos = []
    for t in frame.index[f0.test_start:f0.test_end]:
        if regimes.get(t) != "Bull / Low Vol":
            pos.append(0.0)
            continue
        p = volatility_target_sizing(SizingContext(out.expected_return[t], out.confidence[t], out.expected_volatility[t]), 0.05, 0.5, 0.05)
        pos.append(0.0 if np.isnan(p) else p)
    idx = frame.index[f0.test_start:f0.test_end]
    ext_pos = pd.Series([0.0] + pos, index=[idx[0] - pd.Timedelta(days=1)] + list(idx))
    ext_ret = pd.Series([0.0] + list(close.pct_change().reindex(idx).fillna(0)), index=ext_pos.index)
    net = net_strategy_returns(ext_pos, ext_ret, 5.0).iloc[1:].fillna(0)
    assert r.folds[0].net_return == pytest.approx(float((1 + net).prod() - 1), abs=1e-12)
    assert r.folds[0].trade_count == count_trades(pd.Series(pos))


def test_modal_config_prefers_the_most_selected_then_listed_order():
    a = arm("x", (ModelSpec("MOMENTUM", {"lookback": 5}), ModelSpec("MOMENTUM", {"lookback": 10})))
    c0, c1 = (m.config_id() for m in a.models)
    assert modal_config({c0: 2, c1: 5}, a) is a.models[1] and modal_config({c0: 3, c1: 3}, a) is a.models[0] and modal_config({}, a) is a.models[0]
