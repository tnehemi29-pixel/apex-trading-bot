"""Drift detection, performance drift, triggers, research queue and scheduler
(spec sections 16-19, 33, 37 'Drift', 'Recovery')."""

import numpy as np
import pandas as pd
import pytest

from apex.research_lab import drift as dr
from apex.research_lab import performance_drift as pdrift
from apex.research_lab.common import TaskStatus, TriggerType
from apex.research_lab.scheduler import ResearchScheduleConfig, should_run_research
from apex.research_lab.triggers import (
    ResearchPlaybook, ResearchQueue, new_asset_request, trigger_from_event,
)
from tests.lab_fixtures import Clock, make_ohlcv
from tests.perf_frames import LOW_CFG, daily_states, evaluate

CFG = dr.DriftConfig()
RNG = np.random.default_rng


def _flagged(results):
    return [r for r in results if r.status == "OK" and r.drifted]


# ------------------------------------------------------------------ primitives
def test_psi_is_near_zero_for_the_same_distribution_and_large_for_a_shift():
    a, b = RNG(0).normal(0, 1, 2000), RNG(1).normal(0, 1, 2000)
    assert dr.psi_continuous(a, b) < 0.05
    assert dr.psi_continuous(a, RNG(2).normal(2.0, 1, 2000)) > 0.5


def test_psi_categorical_and_total_variation_hand_values():
    psi, tv = dr.psi_categorical(["A"] * 70 + ["B"] * 30, ["A"] * 30 + ["B"] * 70)
    assert tv == pytest.approx(0.4) and psi == pytest.approx((0.3 - 0.7) * np.log(0.3 / 0.7) + (0.7 - 0.3) * np.log(0.7 / 0.3))
    assert dr.psi_categorical(["A", "B"] * 50, ["A", "B"] * 50) == (pytest.approx(0.0), pytest.approx(0.0))


# ------------------------------------------------------------------ detectors: drift vs no drift
def test_feature_drift_is_detected_for_a_shifted_feature_only():
    ref = pd.DataFrame({"stable": RNG(0).normal(0, 1, 800), "moved": RNG(1).normal(0, 1, 800)})
    cur = pd.DataFrame({"stable": RNG(2).normal(0, 1, 200), "moved": RNG(3).normal(1.5, 1, 200)})
    res = dr.detect_feature_drift(ref, cur)
    assert {r.target for r in _flagged(res)} == {"moved"}
    moved = [r for r in res if r.target == "moved"]
    assert {r.method for r in moved} == {"PSI", "KS"} and any(r.severity == "HIGH" for r in moved)
    assert all(r.trigger_type == "FEATURE_DRIFT" and r.n_reference == 800 and r.n_current == 200 for r in res)


def test_no_change_produces_no_false_positives_across_many_seeds():
    flags = 0
    for seed in range(25):
        ref, cur = RNG(seed).normal(0, 1, 600), RNG(1000 + seed).normal(0, 1, 200)
        res = dr.continuous_drift("feature", "x", ref, cur, CFG, TriggerType.FEATURE_DRIFT)
        assert not [r for r in res if r.method == "PSI" and r.drifted]  # PSI noise stays well below the 0.10 cut-off
        flags += sum(1 for r in res if r.method == "KS" and r.drifted)
    assert flags <= 2  # KS at alpha=0.01: a rare false alarm is statistically expected, a systematic one is a bug


def test_regime_frequency_drift():
    ref = pd.Series(["Bull / Low Vol"] * 140 + ["Bear / High Vol"] * 60)
    same = pd.Series(["Bull / Low Vol"] * 70 + ["Bear / High Vol"] * 30)
    shifted = pd.Series(["Bull / Low Vol"] * 30 + ["Bear / High Vol"] * 70)
    assert not _flagged(dr.detect_regime_drift(ref, same))
    res = dr.detect_regime_drift(ref, shifted)
    assert {r.method for r in _flagged(res)} == {"PSI", "TOTAL_VARIATION"} and all(r.trigger_type == "REGIME_DRIFT" for r in res)


def test_volatility_drift_uses_rolling_mean_and_variance_changes():
    calm, wild = make_ohlcv(400, 1, vol=0.005)["close"], make_ohlcv(400, 2, vol=0.03)["close"]
    res = dr.detect_volatility_drift(calm, wild)
    assert {r.method for r in res} == {"MEAN_SHIFT_Z", "VARIANCE_RATIO"} and _flagged(res) and any(r.severity == "HIGH" for r in res)
    same = dr.detect_volatility_drift(make_ohlcv(400, 3, vol=0.01)["close"], make_ohlcv(400, 4, vol=0.01)["close"])
    assert not [r for r in same if r.method == "VARIANCE_RATIO" and r.drifted]


def test_liquidity_signal_confidence_and_prediction_drift():
    ref, moved = RNG(0).normal(3e6, 4e5, 500), RNG(1).normal(1.5e6, 4e5, 200)
    assert _flagged(dr.detect_liquidity_drift(pd.Series(ref), pd.Series(moved))) and dr.detect_liquidity_drift(pd.Series(ref), pd.Series(moved))[0].trigger_type == "LIQUIDITY_DRIFT"
    conf_ref, conf_cur = RNG(2).beta(2, 5, 500), RNG(3).beta(5, 2, 200)
    assert _flagged(dr.detect_model_confidence_drift(pd.Series(conf_ref), pd.Series(conf_cur)))
    assert _flagged(dr.detect_prediction_drift(pd.Series(RNG(4).normal(0, 0.01, 500)), pd.Series(RNG(5).normal(0.02, 0.01, 200))))
    assert _flagged(dr.detect_signal_drift(pd.Series(RNG(6).normal(0, 1, 500)), pd.Series(RNG(7).normal(2, 1, 200))))


def test_spread_drift_is_unavailable_without_quotes_and_detects_widening_with_them():
    assert dr.detect_spread_drift(None, None)[0].status == "UNAVAILABLE" and dr.detect_spread_drift(None, None)[0].drifted is None
    res = dr.detect_spread_drift(pd.Series(RNG(0).normal(0.01, 0.002, 400)), pd.Series(RNG(1).normal(0.03, 0.002, 200)))
    assert _flagged(res) and res[0].trigger_type == "COST_DRIFT"


def test_correlation_drift():
    n = 400
    base = RNG(0).normal(0, 0.01, (n, 2))
    ref = pd.DataFrame(base, columns=["A", "B"])
    x = RNG(1).normal(0, 0.01, n)
    cur = pd.DataFrame({"A": x, "B": 0.9 * x + 0.1 * RNG(2).normal(0, 0.01, n)})
    res = dr.detect_correlation_drift(ref, cur)
    assert _flagged(res) and res[0].statistic > 0.5 and res[0].severity == "HIGH"
    assert not _flagged(dr.detect_correlation_drift(ref, pd.DataFrame(RNG(3).normal(0, 0.01, (n, 2)), columns=["A", "B"])))
    assert dr.detect_correlation_drift(ref[["A"]], cur[["A"]])[0].status == "INSUFFICIENT_DATA"


def test_insufficient_data_is_reported_never_a_verdict():
    r = dr.continuous_drift("feature", "x", RNG(0).normal(0, 1, 10), RNG(1).normal(0, 1, 10), CFG, TriggerType.FEATURE_DRIFT)
    assert len(r) == 1 and r[0].status == "INSUFFICIENT_DATA" and r[0].drifted is None and r[0].statistic is None


def test_constant_reference_is_handled():
    r = dr.continuous_drift("feature", "x", np.ones(300), np.ones(100), CFG, TriggerType.FEATURE_DRIFT)
    assert all(x.status == "OK" and not x.drifted for x in r if x.method == "PSI")


def test_market_drift_bundle_runs_all_relevant_detectors():
    ref, cur = make_ohlcv(500, 1, vol=0.005), make_ohlcv(200, 2, vol=0.03, start="2020-01-01")
    res = dr.run_market_drift(ref, cur, ref_regimes=pd.Series(["Bull / Low Vol"] * 500), cur_regimes=pd.Series(["Bear / High Vol"] * 200))
    assert {r.detector for r in res} == {"volatility", "liquidity", "regime"}


# ------------------------------------------------------------------ events
def test_events_are_created_only_for_drifted_ok_results_and_never_touch_the_active_strategy(tmp_path):
    res = dr.detect_feature_drift(pd.DataFrame({"m": RNG(1).normal(0, 1, 800)}), pd.DataFrame({"m": RNG(3).normal(2, 1, 200)}))
    events = [dr.event_from_drift(r, "2024-01-02T00:00:00+00:00") for r in res]
    made = [e for e in events if e]
    assert made and all(e.active_strategy_modified is False and e.kind == "DRIFT" for e in made)
    assert dr.event_from_drift(dr.continuous_drift("f", "x", np.ones(5), np.ones(5), CFG, TriggerType.FEATURE_DRIFT)[0], "t") is None
    store = dr.ResearchEventStore(tmp_path / "ev.jsonl")
    assert [store.record(e) for e in made] == [True] * len(made) and [store.record(e) for e in made] == [False] * len(made)  # idempotent
    assert len(store.all()) == len(made)


# ------------------------------------------------------------------ performance drift (Phase 7 engine)
def _perf_result(mean_before=0.001, mean_after=-0.004, n_before=45, n_after=21, sd=0.004, seed=0):
    rng = RNG(seed)
    r = np.concatenate([rng.normal(mean_before, sd, n_before), rng.normal(mean_after, sd, n_after)])
    eq = list(100_000 * np.cumprod(1 + r))
    frames = {"portfolio_states": daily_states(eq), "position_snapshots": pd.DataFrame(), "trade_ledger": pd.DataFrame(), "closed_trades": pd.DataFrame()}
    return evaluate(frames, LOW_CFG, benchmark=False)


def test_adverse_performance_drift_is_reported_with_methodology_not_a_failure_verdict():
    res = _perf_result()
    base = pdrift.baseline_from_returns("OOS 2022-07..2023-06", pd.Series(RNG(9).normal(0.001, 0.004, 250)))
    events = pdrift.detect_performance_drift(res, base)
    ret = next(e for e in events if e.metric == "rolling_return")
    assert ret.status == "OK" and ret.severity == "HIGH" and ret.direction == "ADVERSE" and ret.z_score < -3
    assert ret.baseline_period == "OOS 2022-07..2023-06" and "last 21 observed days" in ret.current_period and "z = " in ret.methodology
    assert ret.observed_value < 0 < ret.baseline_value
    assert not hasattr(ret, "verdict") and "fail" not in ret.methodology.lower()


def test_no_performance_change_is_not_flagged():
    res = _perf_result(mean_after=0.001)
    base = pdrift.baseline_from_returns("OOS", pd.Series(RNG(9).normal(0.001, 0.004, 250)))
    ret = next(e for e in pdrift.detect_performance_drift(res, base) if e.metric == "rolling_return")
    assert ret.severity == "NONE" and abs(ret.z_score) < 2


def test_favorable_deviation_is_labeled_favorable():
    res = _perf_result(mean_after=0.008)
    base = pdrift.baseline_from_returns("OOS", pd.Series(RNG(9).normal(0.001, 0.004, 250)))
    ret = next(e for e in pdrift.detect_performance_drift(res, base) if e.metric == "rolling_return")
    assert ret.direction == "FAVORABLE" and ret.severity == "HIGH"


def test_performance_drift_needs_enough_days_and_other_metrics_report_insufficient_data():
    short = _perf_result(n_before=5, n_after=5)
    base = pdrift.baseline_from_returns("OOS", pd.Series(RNG(9).normal(0.001, 0.004, 250)))
    events = pdrift.detect_performance_drift(short, base)
    assert all(e.status == "INSUFFICIENT_DATA" and e.observed_value is None and e.severity == "NONE" for e in events if e.metric in ("rolling_return", "rolling_sharpe", "rolling_drawdown"))
    assert {e.metric for e in events} == {"rolling_return", "rolling_sharpe", "rolling_win_rate", "rolling_drawdown", "rolling_trade_frequency", "rolling_cost_drag"}


def test_performance_drift_drawdown_metric_and_event_conversion():
    res = _perf_result()
    base = pdrift.baseline_from_returns("OOS", pd.Series(RNG(9).normal(0.001, 0.004, 250)))
    events = pdrift.detect_performance_drift(res, base)
    dd = next(e for e in events if e.metric == "rolling_drawdown")
    assert dd.status == "OK" and dd.observed_value < 0
    re = pdrift.performance_event_to_research_event(next(e for e in events if e.metric == "rolling_return"), "2024-01-02T00:00:00+00:00")
    assert re.kind == "PERFORMANCE_DRIFT" and re.trigger_type == "PERFORMANCE_DRIFT" and re.active_strategy_modified is False and re.event_id.startswith("EVT-")
    assert pdrift.performance_event_to_research_event(events[-1] if events[-1].status != "OK" else events[0].__class__(**{**events[0].__dict__, "severity": "NONE"}), "t") is None


# ------------------------------------------------------------------ triggers
def _event(sev="HIGH", trig="FEATURE_DRIFT", target="feature:rsi"):
    return dr.ResearchEvent("EVT-" + sev + trig, "DRIFT", trig, sev, target, {"x": 1}, "2024-01-02T00:00:00+00:00")


def test_only_events_at_or_above_the_minimum_severity_create_tasks():
    assert trigger_from_event(_event("LOW")) is None and trigger_from_event(_event("NONE")) is None
    t = trigger_from_event(_event("HIGH"))
    assert t.trigger_type == TriggerType.FEATURE_DRIFT and t.priority == 1 and "feature:rsi" in t.hypothesis
    assert trigger_from_event(_event("MODERATE")).priority == 2 and trigger_from_event(_event("LOW"), min_severity="LOW").priority == 3


def test_every_trigger_type_maps_to_a_hypothesis():
    for tt in TriggerType:
        t = trigger_from_event(_event("HIGH", tt.value))
        assert t is not None and t.trigger_type == tt and t.hypothesis
    assert {t.value for t in TriggerType} == {"FEATURE_DRIFT", "PERFORMANCE_DRIFT", "TRADE_FREQUENCY_DRIFT", "REGIME_DRIFT", "COST_DRIFT", "LIQUIDITY_DRIFT",
                                               "MODEL_CONFIDENCE_DRIFT", "NEW_ASSET_REQUEST"}


def test_new_asset_request_trigger():
    t = new_asset_request("EFA", "nehemiah", "international diversifier")
    assert t.trigger_type == TriggerType.NEW_ASSET_REQUEST and "EFA" in t.hypothesis and t.source_event["requested_by"] == "nehemiah"


# ------------------------------------------------------------------ queue
def test_queue_task_has_every_required_field_and_is_idempotent(tmp_path):
    q = ResearchQueue(tmp_path / "q.jsonl", Clock())
    task = q.enqueue(trigger_from_event(_event("HIGH")))
    for f in ("task_id", "trigger_type", "priority", "hypothesis", "source_event", "created_at", "status", "experiment_id"):
        assert hasattr(task, f)
    assert task.status == TaskStatus.QUEUED and task.experiment_id is None
    assert q.enqueue(trigger_from_event(_event("HIGH"))).task_id == task.task_id and len(q.all()) == 1


def test_open_task_for_the_same_trigger_and_target_absorbs_repeats(tmp_path):
    q = ResearchQueue(tmp_path / "q.jsonl", Clock())
    a = q.enqueue(trigger_from_event(dr.ResearchEvent("EVT-1", "DRIFT", "FEATURE_DRIFT", "HIGH", "feature:rsi", {}, "t")))
    b = q.enqueue(trigger_from_event(dr.ResearchEvent("EVT-2", "DRIFT", "FEATURE_DRIFT", "HIGH", "feature:rsi", {}, "t")))
    c = q.enqueue(trigger_from_event(dr.ResearchEvent("EVT-3", "DRIFT", "FEATURE_DRIFT", "HIGH", "feature:macd", {}, "t")))
    assert a.task_id == b.task_id and c.task_id != a.task_id and len(q.all()) == 2


def test_claim_order_is_priority_then_age_and_respects_parallel_limit(tmp_path):
    q = ResearchQueue(tmp_path / "q.jsonl", Clock())
    low = q.enqueue(trigger_from_event(dr.ResearchEvent("E1", "DRIFT", "COST_DRIFT", "MODERATE", "a", {}, "t")))
    high = q.enqueue(trigger_from_event(dr.ResearchEvent("E2", "DRIFT", "REGIME_DRIFT", "HIGH", "b", {}, "t")))
    first = q.claim_next(max_parallel=2)
    assert first.task_id == high.task_id and first.status == TaskStatus.RUNNING and first.attempts == 1
    assert q.claim_next(max_parallel=1) is None  # already at the limit
    assert q.claim_next(max_parallel=2).task_id == low.task_id and q.claim_next(max_parallel=9) is None


def test_queue_survives_restart_and_recovers_interrupted_tasks(tmp_path):
    path = tmp_path / "q.jsonl"
    q = ResearchQueue(path, Clock())
    t = q.enqueue(trigger_from_event(_event("HIGH")))
    q.claim_next()
    q.link_experiment(t.task_id, "EXP-123")
    reopened = ResearchQueue(path, Clock())  # process restarted while the task was RUNNING
    assert reopened.get(t.task_id).status == TaskStatus.RUNNING and reopened.get(t.task_id).experiment_id == "EXP-123"
    assert reopened.recover_interrupted() == [t.task_id]
    rec = reopened.get(t.task_id)
    assert rec.status == TaskStatus.QUEUED and rec.experiment_id == "EXP-123" and rec.hypothesis == t.hypothesis  # same task, same experiment link


def test_tasks_interrupted_too_often_fail_instead_of_looping_forever(tmp_path):
    q = ResearchQueue(tmp_path / "q.jsonl", Clock())
    t = q.enqueue(trigger_from_event(_event("HIGH")))
    for _ in range(3):
        q.claim_next()
        q.recover_interrupted(max_attempts=3)
    q.claim_next()
    q.recover_interrupted(max_attempts=3)
    assert q.get(t.task_id).status == TaskStatus.FAILED and "interrupted" in q.get(t.task_id).last_error


def test_task_lifecycle_statuses(tmp_path):
    q = ResearchQueue(tmp_path / "q.jsonl", Clock())
    a, b, c = (q.enqueue(trigger_from_event(dr.ResearchEvent(f"E{i}", "DRIFT", tt, "HIGH", f"t{i}", {}, "t"))) for i, tt in enumerate(("FEATURE_DRIFT", "COST_DRIFT", "REGIME_DRIFT")))
    q.claim_next(9)
    q.complete(a.task_id, "done")
    q.claim_next(9)
    q.fail(b.task_id, "boom")
    q.reject(c.task_id, "no playbook")
    assert {t.task_id: t.status for t in q.all()} == {a.task_id: TaskStatus.COMPLETED, b.task_id: TaskStatus.FAILED, c.task_id: TaskStatus.REJECTED}
    assert {s.value for s in TaskStatus} == {"QUEUED", "RUNNING", "COMPLETED", "FAILED", "REJECTED"}


def test_playbook_only_runs_what_a_human_registered():
    pb = ResearchPlaybook()
    task = type("T", (), {"trigger_type": "COST_DRIFT"})()
    assert pb.spec_for(task) is None
    pb.register(TriggerType.COST_DRIFT, lambda t: "SPEC")
    assert pb.spec_for(task) == "SPEC"


# ------------------------------------------------------------------ scheduling
NOW = lambda h, m=0, day=3: pd.Timestamp(f"2024-01-0{day} {h:02d}:{m:02d}:00", tz="America/New_York").tz_convert("UTC")  # 2024-01-03 is a Wednesday
SC = ResearchScheduleConfig()


def test_research_never_runs_during_market_hours():
    for h, m in ((9, 30), (11, 0), (15, 59), (16, 20)):
        d = should_run_research(NOW(h, m), SC, None, new_observations=50, pending_drift_events=3, queued_tasks=5)
        assert not d.run and "market hours" in d.reason, (h, m)


def test_research_runs_after_close_when_there_is_something_to_do():
    assert should_run_research(NOW(17), SC, None, 0, 0, 1).run
    assert should_run_research(NOW(17), SC, None, 0, 1, 0).reason.startswith("drift event pending")
    assert should_run_research(NOW(17), SC, None, 10, 0, 0).reason.startswith("sufficient new data")
    assert should_run_research(NOW(3), SC, None, 0, 0, 1).run  # overnight


def test_nothing_to_do_or_ran_too_recently_means_no_run():
    assert not should_run_research(NOW(17), SC, None, 1, 0, 0).run
    assert not should_run_research(NOW(17), SC, NOW(16, 45), 50, 0, 3).run and "too recently" in should_run_research(NOW(17), SC, NOW(16, 45), 50, 0, 3).reason


def test_weekends_are_open_for_research_and_explicit_windows_override_the_hour_rules():
    sat = pd.Timestamp("2024-01-06 11:00", tz="America/New_York").tz_convert("UTC")
    assert should_run_research(sat, SC, None, 0, 0, 1).run
    win = ResearchScheduleConfig(explicit_windows=(("2024-01-03T14:00:00", "2024-01-03T20:00:00"),))
    assert should_run_research(pd.Timestamp("2024-01-03 15:00", tz="UTC"), win, None, 0, 0, 1).reason.startswith("inside an explicitly")
    assert not should_run_research(pd.Timestamp("2024-01-03 15:00"), SC, None, 0, 0, 1).run  # naive timestamps are refused
