"""Drift monitoring, the formal sample lock, milestones, weekly / monthly reports (Phase 11 sections 24-28, 34)."""

import json

import numpy as np
import pandas as pd
import pytest

from apex.ops import drift_monitor as D
from apex.ops import prospective as P
from apex.ops import prospective_reports as PR
from apex.research_lab.common import IntegrityError, JsonlStore
from tests.p11_fixtures import make_deploy_env, plan, prospective_system, run_days


class Sink:
    def send(self, p):
        return type("R", (), {"status": "SYNCED", "attempts": 1, "error": None})()


def _definition(ops):
    m = ops.gov.manifests.load_active("APEX-V1")
    return json.loads(ops.gov.artifacts.path_for(m.artifact_hash).read_text())["config"]


def _history(seed=3, n=400):
    def h(ticker, as_of):
        rng = np.random.default_rng(abs(hash(ticker)) % 1000 + seed)
        return pd.Series(100 * np.exp(np.cumsum(rng.normal(0.0004, 0.01, n))), index=pd.bdate_range(end="2024-02-29", periods=n))
    return h


def _reference(ops, tickers=("AAA", "BBB")):
    return D.build_reference(_definition(ops), _history(), list(tickers), "2024-03-01")


def _env(tmp_path, n=6, **kw):
    ops, market, dep, svc = make_deploy_env(tmp_path, n, **kw)
    return ops, market, dep, svc, Sink()


# ================================================================== the frozen reference
def test_the_reference_is_frozen_hashed_and_never_replaced(tmp_path):
    ops, *_ = _env(tmp_path)
    ref = _reference(ops)
    assert ref["as_of_date"] == "2024-03-01" and all(a["status"] == "OK" for a in ref["assets"].values()) and _reference(ops)["reference_hash"] == ref["reference_hash"]
    assert D.load_reference(ops) is None
    p = D.save_reference(ops, ref)
    assert D.save_reference(ops, ref) == p and D.load_reference(ops)["reference_hash"] == ref["reference_hash"]
    other = D.build_reference(_definition(ops), _history(seed=99), ["AAA", "BBB"], "2024-03-01")
    with pytest.raises(IntegrityError, match="never replaced"):
        D.save_reference(ops, other)
    d = json.loads(p.read_text())
    d["assets"]["AAA"]["signal"][0] = 1.0
    p.write_text(json.dumps(d))
    with pytest.raises(IntegrityError, match="modified"):
        D.load_reference(ops)


def test_an_asset_without_enough_history_is_unavailable_not_invented(tmp_path):
    ops, *_ = _env(tmp_path)
    ref = D.build_reference(_definition(ops), lambda t, d: pd.Series([100.0] * 50, index=pd.bdate_range(end="2024-02-29", periods=50)), ["AAA"], "2024-03-01")
    assert ref["assets"]["AAA"]["status"] == "UNAVAILABLE"


# ================================================================== drift observations
def test_without_a_reference_drift_says_so(tmp_path):
    ops, *_ = _env(tmp_path)
    assert D.DriftMonitor(ops).run("2024-03-01").status == "NO_REFERENCE"


def test_a_short_sample_stays_insufficient_and_creates_no_events_and_no_tasks(tmp_path):
    ops, market, dep, svc, sink = _env(tmp_path)
    D.save_reference(ops, D.build_reference(_definition(ops), _history(), list(market.tickers), "2024-03-01"))
    before = ops.gov.manifests.load_active("APEX-V1").manifest_hash()
    run_days(prospective_system(ops, market, svc, sinks=sink), market, 3)
    rep = D.DriftMonitor(ops).run("2024-03-05")
    s = rep.summary()["by_detector"]
    assert rep.status == "OK" and rep.new_events == [] and rep.queued_tasks == []
    for det in ("signal", "model_confidence", "regime", "volatility"):
        assert s[det]["INSUFFICIENT_DATA"] == len(market.tickers) and s[det]["OK"] == 0 and s[det]["drifted"] == 0, det  # three sessions is not a distribution
    assert s["feature"]["UNAVAILABLE"] == 1 and s["performance"]["UNAVAILABLE"] == 1  # said plainly: V1 has no features, no frozen performance baseline exists
    assert ops.gov.manifests.load_active("APEX-V1").manifest_hash() == before


def test_the_session_evidence_carries_the_drift_summary(tmp_path):
    ops, market, dep, svc, sink = _env(tmp_path)
    D.save_reference(ops, D.build_reference(_definition(ops), _history(), list(market.tickers), "2024-03-01"))
    r = run_days(prospective_system(ops, market, svc, sinks=sink), market, 1)[0]
    from apex.ops.evidence import evidence_dir
    d = json.loads((evidence_dir(ops, r.session_id) / "drift.json").read_text())
    assert d["status"] == "OK" and d["active_strategy_modified"] is False
    assert len(JsonlStore(ops.root / "prospective" / "drift_observations.jsonl").read_all()) == len(market.tickers)  # ONE closing observation per asset


def test_observations_are_recorded_once_per_asset_per_day(tmp_path):
    ops, *_ = _env(tmp_path)
    m = D.DriftMonitor(ops)
    rows = [{"ticker": "AAA", "signal": 0.1, "confidence": 0.5, "regime": "CALM", "close": 100.0}]
    assert m.record_observations("S1", "2024-03-01", rows) == 1 and m.record_observations("S1", "2024-03-01", rows) == 0


def test_real_drift_becomes_a_research_event_and_a_queued_task_and_never_touches_the_strategy(tmp_path):
    ops, market, dep, svc, sink = _env(tmp_path)
    D.save_reference(ops, _reference(ops))
    before = (ops.gov.manifests.load_active("APEX-V1").manifest_hash(), ops.gov.manifests.history("APEX-V1"))
    m = D.DriftMonitor(ops)
    for k, d in enumerate(pd.bdate_range("2024-03-01", periods=45)):  # 45 observations: a genuinely shifted distribution
        m.record_observations(f"S{k}", str(d.date()), [{"ticker": "AAA", "signal": 5.0 + k * 0.01, "confidence": 0.99, "regime": "CRISIS", "close": 400.0 + k * 9, "volume": 1.0}])
    rep = m.run("2024-04-30")
    drifted = [r for r in rep.results if r.get("drifted")]
    assert drifted and rep.new_events and rep.active_strategy_modified is False
    assert all(r["status"] in ("OK", "INSUFFICIENT_DATA", "UNAVAILABLE") for r in rep.results)
    assert len(JsonlStore(ops.gov.root / "research_events.jsonl").read_all()) == len(rep.new_events)
    tasks = JsonlStore(ops.gov.root / "research_queue.jsonl").read_all()
    assert len(tasks) == len(set(rep.queued_tasks)) and {t["event"] for t in tasks} == {"ENQUEUED"}  # QUEUED only (identical triggers coalesce): nothing was run
    assert (ops.gov.manifests.load_active("APEX-V1").manifest_hash(), ops.gov.manifests.history("APEX-V1")) == before  # drift is a research observation ONLY
    again = m.run("2024-04-30")
    assert again.new_events == []  # events are deduplicated: re-running does not re-announce


def test_a_frozen_performance_baseline_can_only_be_registered_once(tmp_path):
    ops, *_ = _env(tmp_path)
    m = D.DriftMonitor(ops)
    m.register_performance_baseline({"metrics": {}})
    with pytest.raises(IntegrityError):
        m.register_performance_baseline({"metrics": {"x": 1}})


# ================================================================== lock, milestones, reports
def test_the_sample_lock_is_formal_and_happens_at_the_fifth_finalized_session(tmp_path):
    ops, market, dep, svc, sink = _env(tmp_path, 6)
    system = prospective_system(ops, market, svc, sinks=sink)
    assert P.prospective_locked(ops)  # the boundary lock exists from deployment
    lock = lambda: [r for r in JsonlStore(ops.gov.root / "prospective_lock.jsonl").read_all() if r.get("event") == "PROSPECTIVE_SAMPLE_LOCKED"]  # noqa: E731
    reps = run_days(system, market, 4)
    assert lock() == []
    reps += run_days(system, market, 1, start=4)
    (rec,) = lock()
    assert rec["PROSPECTIVE_LOCKED"] is True and rec["sessions"] == sorted(r.session_id for r in reps) and rec["through_date"] == market.dates[4] and rec["evidence_root_hash"]
    assert "must not be used for active-model optimization" in rec["rule"]
    run_days(system, market, 1, start=5)
    assert len(lock()) == 1 and lock()[0]["evidence_root_hash"] == rec["evidence_root_hash"]  # the lock covers its sample; later sessions do not rewrite it


def test_milestone_reports_are_checkpoints_that_never_stop_collection(tmp_path):
    ops, market, dep, svc, sink = _env(tmp_path, 6)
    system = prospective_system(ops, market, svc, sinks=sink)
    reps = run_days(system, market, 1)
    mdir = ops.root / "prospective" / "reports" / "milestones"
    assert [p.name for p in sorted(mdir.glob("*.json"))] == ["milestone_001.json"]
    doc = json.loads((mdir / "milestone_001.json").read_text())
    assert doc["milestone_sessions"] == 1 and doc["sessions"] == [reps[0].session_id] and doc["banner"].startswith("PROSPECTIVE PAPER") and doc["continuity"]["ok"]
    assert "collection continues regardless" in doc["policy"] and doc["limitations"]
    run_days(system, market, 4, start=1)
    assert [p.name for p in sorted(mdir.glob("*.json"))] == ["milestone_001.json", "milestone_005.json"]
    assert json.loads((mdir / "milestone_005.json").read_text())["session_count"] == 5
    assert (mdir / "milestone_005.md").read_text().startswith("# APEX prospective milestone")


def test_short_samples_never_report_a_statistic_that_fails_the_sample_size_rules(tmp_path):
    ops, market, dep, svc, sink = _env(tmp_path, 6)
    run_days(prospective_system(ops, market, svc, sinks=sink), market, 2)
    stats = json.loads((ops.root / "prospective" / "reports" / "milestones" / "milestone_001.json").read_text())["statistics"]
    assert stats and set(stats.values()) & {"INSUFFICIENT_DATA"}
    for name in ("sharpe_ratio", "sortino_ratio", "calmar_ratio", "annualized_return", "annualized_volatility", "volatility"):
        assert stats[name] == "INSUFFICIENT_DATA", name  # one session is not a Sharpe ratio; the Phase 7 sample rules decide, the report never overrides them
    assert stats["trade_count"] <= 5  # per-trade figures are shown beside the count that supports them
    assert all(v == "INSUFFICIENT_DATA" or isinstance(v, (int, float)) for v in stats.values())


def test_the_weekly_report_has_every_required_field_and_is_immutable(tmp_path):
    ops, market, dep, svc, sink = _env(tmp_path, 6)
    system = prospective_system(ops, market, svc, sinks=sink)
    run_days(system, market, 6)
    wk = sorted((ops.root / "prospective" / "reports" / "weekly").glob("*.json"))
    assert [p.stem for p in wk] == ["2024-W09", "2024-W10"] or len(wk) >= 1  # the report of a week is written when the week ends
    w = json.loads(wk[0].read_text())
    for f in ("label", "banner", "sessions", "session_count", "trading_days", "trades", "open_positions", "return", "pnl", "drawdown_min", "risk_events", "data_issues", "system_recoveries", "errors",
              "benchmark", "excess_return", "attribution", "cost_drag", "system_availability", "base44_failures", "alerts", "incidents_opened", "generated_at", "report_hash", "kind", "iso_week"):
        assert f in w, f
    assert w["kind"] == "WEEKLY" and w["banner"].startswith("PROSPECTIVE PAPER") and set(w["attribution"]) == {"strategy", "asset", "regime", "direction", "exit_reason"}
    assert w["benchmark"]["ticker"] == "SPY"
    before = wk[0].read_bytes()
    again = PR.weekly_report(ops, w["iso_week"])
    assert again["created"] is False and wk[0].read_bytes() == before  # a published report is never regenerated over


def test_the_monthly_report_labels_prospective_paper_and_lists_its_limits(tmp_path):
    ops, market, dep, svc, sink = _env(tmp_path, 6)
    run_days(prospective_system(ops, market, svc, sinks=sink), market, 5)
    r = PR.monthly_report(ops, "2024-03")
    doc = r["doc"]
    assert r["created"] and doc["kind"] == "MONTHLY" and doc["session_count"] == 5 and doc["banner"].startswith("PROSPECTIVE PAPER")
    assert set(doc["trade_distribution"]) == {"by_asset", "by_direction", "by_exit_reason"} and doc["research_events"]["drift_events_total"] >= 0 and doc["limitations"]
    md = r["path"].with_suffix(".md").read_text()
    assert "PROSPECTIVE PAPER" in md and "## Limitations" in md and "Statistics (only where the sample is sufficient)" in md
    assert PR.monthly_report(ops, "2024-03")["created"] is False
    empty = PR.monthly_report(ops, "2024-04")["doc"]  # a month without sessions is an empty report, not an invented one
    assert empty["session_count"] == 0 and empty["return"] is None and empty["statistics"] == {}


def test_the_reports_are_identical_in_content_to_the_ledgers_they_summarize(tmp_path):
    ops, market, dep, svc, sink = _env(tmp_path, 6)
    reps = run_days(prospective_system(ops, market, svc, sinks=sink), market, 5)
    doc = PR.monthly_report(ops, "2024-03")["doc"]
    perf = JsonlStore(ops.root / "prospective" / "daily_performance.jsonl").read_all()
    assert doc["trades"]["entries"] == sum(r["entries"] for r in perf) and doc["trades"]["exits"] == sum(r["exits"] for r in perf)
    assert doc["starting_equity"] == perf[0]["starting_equity"] and doc["ending_equity"] == perf[-1]["ending_equity"]
    assert abs(doc["pnl"] - sum(r["daily_pnl"] for r in perf)) < 0.01 and doc["sessions"] == sorted(r.session_id for r in reps) or doc["sessions"] == [r.session_id for r in reps]
    _ = plan
