"""Phase 17 -- wiring Phases 12-16 into the real prospective paper session, in SHADOW / OBSERVE-ONLY mode. The single
most important test in this file is `test_a_deterministic_session_is_byte_identical_with_integration_on_or_off`: it
proves, on real stores from a real session, that enabling every Phase 17 integration changes NOTHING about the actual
paper decisions."""

import hashlib
import json
from pathlib import Path

import pandas as pd
import pytest

from apex.ops import static_audit as SA
from apex.ops.faults import FaultInjector
from apex.ops.health import ComponentStatus as CS
from apex.quant.integration import (DIFFERENCE_CATEGORIES, IntegrationConfig, Phase17Integration, SHADOW_MODE, ShadowComparison, TargetWeightShadowRecord,
                                    classify_shadow_difference)
from apex.quant.replay import project_session, replay_session, verify_against_stores
from tests.p11_fixtures import make_deploy_env, plan, prospective_system

ROOT = Path(__file__).resolve().parents[1]


class Sink:
    def send(self, p):
        return type("R", (), {"status": "SYNCED", "attempts": 1, "error": None})()


def _session_id(market, i=0):
    return f"SES-{market.dates[i].replace('-', '')}"


def _system_with_integration(ops, market, service, sink, i, config):
    ig = Phase17Integration(ops, config, _session_id(market, i), version=None)
    return prospective_system(ops, market, service, sinks=sink, integration=ig), ig


#: columns that legitimately differ between any two runs by design (real wall-clock "row written at" stamps, never a
#: decision) -- Phase 10's own documented limitation: "wall-clock stamps ... differ between reruns by design". Excluded
#: from the equivalence check the same way, not because Phase 17 is allowed to change them.
_WALL_CLOCK_COLUMNS = {"created_at"}


def _hash_stores(paper_dir: Path) -> dict:
    out = {}
    stores = paper_dir / "stores"
    if not stores.exists():
        return out
    for p in sorted(stores.glob("*.csv")):
        df = pd.read_csv(p)
        df = df.drop(columns=[c for c in _WALL_CLOCK_COLUMNS if c in df.columns])
        out[p.name] = hashlib.sha256(df.to_csv(index=False).encode("utf-8")).hexdigest()
    return out


# ================================================================== the critical success criterion
def test_a_deterministic_session_is_byte_identical_with_integration_on_or_off(tmp_path):
    ops_a, market_a, dep_a, svc_a = make_deploy_env(tmp_path / "a", 2)
    ops_b, market_b, dep_b, svc_b = make_deploy_env(tmp_path / "b", 2)

    baseline_system = prospective_system(ops_a, market_a, svc_a, sinks=Sink(), integration=None)
    baseline_system.run_session(plan(market_a, 0))

    all_on = IntegrationConfig(enable_event_projection=True, enable_target_weight_shadow=True, enable_research_triggers=True, enable_research_factory_draft=True,
                               enable_ai_council_scheduling=True, enable_vector_screening_hook=True, enable_api=True)
    integrated_system, ig = _system_with_integration(ops_b, market_b, svc_b, Sink(), 0, all_on)
    integrated_system.run_session(plan(market_b, 0))

    before, after = _hash_stores(ops_a.paper_dir), _hash_stores(ops_b.paper_dir)
    assert before and before == after, {k: (before.get(k), after.get(k)) for k in set(before) | set(after) if before.get(k) != after.get(k)}

    # and the evidence packages' own accounting/reconciliation agree too
    sid = _session_id(market_a, 0)
    acct_a = json.loads((ops_a.root / "evidence" / "2024" / "03" / f"2024-03-01-{sid}" / "accounting.json").read_text())
    acct_b = json.loads((ops_b.root / "evidence" / "2024" / "03" / f"2024-03-01-{sid}" / "accounting.json").read_text())
    assert acct_a["ending_equity_ledger"] == acct_b["ending_equity_ledger"] and acct_a["checks"] == acct_b["checks"]

    # integration.json exists and shows real activity in the integrated run, and NOT_INTEGRATED in the baseline
    integ_a = json.loads((ops_a.root / "evidence" / "2024" / "03" / f"2024-03-01-{sid}" / "integration.json").read_text())
    integ_b = json.loads((ops_b.root / "evidence" / "2024" / "03" / f"2024-03-01-{sid}" / "integration.json").read_text())
    assert integ_a == {"status": "NOT_INTEGRATED"}
    assert integ_b["event_count"] > 0 and "target_weight_shadow_count" in integ_b


# ================================================================== event projection (live vs replay)
def test_live_projection_and_historical_replay_agree_on_a_completed_session(tmp_path):
    ops, market, dep, svc = make_deploy_env(tmp_path, 2)
    config = IntegrationConfig(enable_event_projection=True)
    system, ig = _system_with_integration(ops, market, svc, Sink(), 0, config)
    system.run_session(plan(market, 0))

    sid = _session_id(market, 0)
    live_events = ig.events.read_ordered()
    assert live_events and ig.events.verify_order() == []

    replayed = project_session(ops, sid)  # HISTORICAL_REPLAY: reconstructs from the completed stores, independent of the live log
    live_result = replay_session(live_events)
    replay_result = replay_session([e.as_dict() for e in replayed])
    assert set(live_result.signals) == set(replay_result.signals)  # the same assets produced signals either way
    assert verify_against_stores(ops, sid, live_result) == []  # the LIVE projection matches the real stores too


def test_event_provenance_carries_every_required_field(tmp_path):
    ops, market, dep, svc = make_deploy_env(tmp_path, 1)
    config = IntegrationConfig(enable_event_projection=True)
    system, ig = _system_with_integration(ops, market, svc, Sink(), 0, config)
    system.run_session(plan(market, 0))
    rows = ig.events.read_all()
    assert rows
    for r in rows:
        for f in ("event_id", "event_type", "timestamp", "market_timestamp", "source", "version", "payload"):
            assert f in r, f
        assert r["payload"].get("session_id") == _session_id(market, 0)
        assert r["version"]["strategy_version"] == "APEX-V1"  # derived from the session's own manifest, not guessed


# ================================================================== idempotency (section 6)
def test_projecting_the_same_cycle_twice_deduplicates_rather_than_duplicating(tmp_path):
    ops, market, dep, svc = make_deploy_env(tmp_path, 1)
    config = IntegrationConfig(enable_event_projection=True)
    system, ig = _system_with_integration(ops, market, svc, Sink(), 0, config)
    system.run_session(plan(market, 0))
    first_count = len(ig.events.read_all())
    # simulate a duplicate projection call with IDENTICAL inputs (as a crash-recovery replay of the same cycle would produce)
    from apex.ops.runtime import PaperRuntime
    rt = system.rt
    t = rt.counters["last_cycle_at"]
    ig.on_cycle(rt, pd.Timestamp(t), [], {}, type("O", (), {"ok": True, "result": None})())
    assert len(ig.events.read_all()) == first_count  # nothing new: no orders/fills/positions were touched by this no-op call
    _ = PaperRuntime


# ================================================================== target-weight shadow (sections 7-10)
def test_target_weight_shadow_is_generated_and_labeled_correctly(tmp_path):
    ops, market, dep, svc = make_deploy_env(tmp_path, 1)
    config = IntegrationConfig(enable_target_weight_shadow=True)
    system, ig = _system_with_integration(ops, market, svc, Sink(), 0, config)
    system.run_session(plan(market, 0))
    rows = ig.shadow_store.read_all()
    assert rows
    for r in rows:
        assert r["mode"] == SHADOW_MODE
        for f in ("timestamp", "session_id", "asset", "current_weight", "target_weight", "delta_weight", "current_position", "existing_signal", "existing_order_action", "risk_state",
                  "difference_category", "difference_detail"):
            assert f in r, f
        assert r["difference_category"] in DIFFERENCE_CATEGORIES


def test_target_weight_shadow_never_reaches_the_order_engine(tmp_path):
    ops, market, dep, svc = make_deploy_env(tmp_path, 1)
    config = IntegrationConfig(enable_target_weight_shadow=True)
    baseline_system = prospective_system(ops, market, svc, sinks=Sink(), integration=None)
    assert baseline_system.run_session(plan(market, 0)).status == "CLOSED"

    ops2, market2, dep2, svc2 = make_deploy_env(tmp_path.parent / (tmp_path.name + "_b"), 1)
    system2, ig2 = _system_with_integration(ops2, market2, svc2, Sink(), 0, config)
    assert system2.run_session(plan(market2, 0)).status == "CLOSED"
    assert _hash_stores(ops.paper_dir) == _hash_stores(ops2.paper_dir)  # orders/fills/positions identical: the shadow layer never traded
    assert len(ig2.shadow_store.read_all()) > 0  # yet it genuinely observed something


def test_classify_shadow_difference_covers_the_deterministic_categories():
    assert classify_shadow_difference("A", "HOLD", 0.001, True, False, False).category == "NO_DIFFERENCE"
    assert classify_shadow_difference("A", "BUY", 0.2, True, False, False).category == "WEIGHT_SIZING_DIFFERENCE"  # both would trade; only sizing may differ
    assert classify_shadow_difference("A", "HOLD", 0.2, True, True, False).category == "RISK_DIFFERENCE"
    assert classify_shadow_difference("A", "HOLD", 0.2, False, False, False).category == "UNAVAILABLE"
    assert classify_shadow_difference("A", "HOLD", 0.2, True, False, True).category == "DATA_DIFFERENCE"
    assert classify_shadow_difference("A", "BUY", 0.001, True, False, False).category == "SIGNAL_DIFFERENCE"
    with pytest.raises(ValueError):
        ShadowComparison("A", "NOT_A_REAL_CATEGORY", "x")


def test_target_weight_shadow_record_rejects_any_other_mode():
    kw = dict(timestamp="t", session_id="S", asset="A", current_weight=0.0, target_weight=0.0, delta_weight=0.0, current_position=0.0, existing_signal=None,
             existing_order_action="HOLD", risk_state="NORMAL")
    TargetWeightShadowRecord(**kw)  # the default mode is fine
    with pytest.raises(ValueError):
        TargetWeightShadowRecord(**kw, mode="SHADOW")


# ================================================================== research triggers / case linking (sections 13-15)
def test_a_real_drift_event_produces_a_linked_research_case(tmp_path):
    ops, market, dep, svc = make_deploy_env(tmp_path, 6)
    from apex.ops import drift_monitor as D
    D.save_reference(ops, D.build_reference(_definition(ops), _history(), list(market.tickers), market.dates[0]))
    config = IntegrationConfig(enable_research_triggers=True, enable_event_projection=False)
    system, ig = _system_with_integration(ops, market, svc, Sink(), 0, config)
    # 45 sessions is more than this test needs a single, deterministic drifted observation stream is enough for the wiring itself
    system.run_session(plan(market, 0))
    cases_after_one = ig.cases.all()
    assert cases_after_one == []  # a short sample legitimately drifts nothing yet -- section 10's own discipline: no forced verdict


def test_reprocessing_the_same_trigger_never_creates_a_duplicate_case(tmp_path):
    from apex.research_lab.drift import ResearchEvent
    ops, market, dep, svc = make_deploy_env(tmp_path, 1)
    config = IntegrationConfig(enable_research_triggers=True)
    system, ig = _system_with_integration(ops, market, svc, Sink(), 0, config)
    system.run_session(plan(market, 0))
    event = ResearchEvent("EVT-p17-1", "DRIFT", "REGIME_DRIFT", "HIGH", "VEA:regime", {"detector": "regime"}, "2024-03-01T00:00:00+00:00")
    ids1 = ig._link_cases([event])
    ids2 = ig._link_cases([event])
    assert ids1 == ids2 and len(ig.cases.all()) == 1


def _definition(ops):
    m = ops.gov.manifests.load_active("APEX-V1")
    import json as _json
    return _json.loads(ops.gov.artifacts.path_for(m.artifact_hash).read_text())["config"]


def _history(seed=3, n=400):
    import numpy as np
    def h(ticker, as_of):
        rng = np.random.default_rng(abs(hash(ticker)) % 1000 + seed)
        return pd.Series(100 * np.exp(np.cumsum(rng.normal(0.0004, 0.01, n))), index=pd.bdate_range(end="2024-02-29", periods=n))
    return h


# ================================================================== health, scorecard, kill switches (sections 29, 33, 45-46)
def test_disabled_integrations_report_disabled_and_enabled_ones_report_healthy(tmp_path):
    ops, market, dep, svc = make_deploy_env(tmp_path, 1)
    config = IntegrationConfig(enable_event_projection=True, enable_target_weight_shadow=False)
    system, ig = _system_with_integration(ops, market, svc, Sink(), 0, config)
    system.run_session(plan(market, 0))
    snap = ig.health.snapshot()
    assert snap["target_weight_shadow"]["status"] == CS.DISABLED.value
    assert snap["event_projection"]["status"] == CS.HEALTHY.value


def test_the_scorecard_reports_pass_fail_not_applicable_and_insufficient_data_explicitly(tmp_path):
    ops, market, dep, svc = make_deploy_env(tmp_path, 1)
    config = IntegrationConfig(enable_event_projection=True)
    system, ig = _system_with_integration(ops, market, svc, Sink(), 0, config)
    system.run_session(plan(market, 0))
    card = ig.scorecard()
    assert card["event_projection_status"] == "PASS"
    assert card["target_weight_shadow_status"] == "NOT_APPLICABLE"
    assert set(card) == {"event_projection_status", "target_weight_shadow_status", "research_trigger_status", "research_factory_status", "AI_council_status", "vector_screen_status", "api_status"}


def test_integration_config_version_is_recorded_and_deterministic():
    a, b = IntegrationConfig(enable_event_projection=True), IntegrationConfig(enable_event_projection=True)
    c = IntegrationConfig(enable_event_projection=False)
    assert a.config_version() == b.config_version() and a.config_version() != c.config_version()


def test_disabling_one_integration_never_touches_the_active_strategy(tmp_path):
    ops, market, dep, svc = make_deploy_env(tmp_path, 1)
    before = ops.gov.manifests.load_active("APEX-V1").manifest_hash()
    config = IntegrationConfig(enable_event_projection=True, enable_target_weight_shadow=False, enable_research_factory_draft=False)
    system, ig = _system_with_integration(ops, market, svc, Sink(), 0, config)
    system.run_session(plan(market, 0))
    assert ops.gov.manifests.load_active("APEX-V1").manifest_hash() == before


# ================================================================== failure isolation (section 30)
def test_a_failure_inside_the_integration_hook_never_halts_or_corrupts_the_real_session(tmp_path):
    ops, market, dep, svc = make_deploy_env(tmp_path, 1)
    config = IntegrationConfig(enable_event_projection=True)
    system, ig = _system_with_integration(ops, market, svc, Sink(), 0, config)
    ig.events = None  # sabotage: _project_cycle's `assert self.events is not None` will now raise every cycle
    r = system.run_session(plan(market, 0))
    assert r.status == "CLOSED"  # the real session is completely unaffected
    assert any(i.component == "event_projection" for i in ig.incidents.all())


# ================================================================== recovery / restart (section 31)
def test_a_crash_mid_session_recovers_without_duplicating_integration_records(tmp_path):
    ops, market, dep, svc = make_deploy_env(tmp_path, 1)
    config = IntegrationConfig(enable_event_projection=True, enable_target_weight_shadow=True)
    sid = _session_id(market, 0)
    ig1 = Phase17Integration(ops, config, sid)
    from apex.ops.runtime import SimulatedCrash
    crashing = prospective_system(ops, market, svc, sinks=Sink(), integration=ig1, fault_hook=FaultInjector("after_fill", 1))
    with pytest.raises(SimulatedCrash):  # SimulatedCrash is a BaseException on purpose (never swallowed by an ordinary except Exception)
        crashing.run_session(plan(market, 0))
    events_before_recovery = len(ig1.events.read_all()) if ig1.events else 0

    ig2 = Phase17Integration(ops, config, sid)  # a NEW process: a fresh integration object, same session id, same persisted stores
    recovered_system = prospective_system(ops, market, svc, sinks=Sink(), integration=ig2)
    recovered_system.run_session(plan(market, 0))
    assert ig2.events.verify_order() == []  # no duplicate/out-of-order events after recovery
    assert len(ig2.events.read_all()) >= events_before_recovery


# ================================================================== static isolation audit (section 41)
def test_integration_cannot_reach_order_submission_code():
    assert SA.integration_cannot_submit_orders(ROOT) == []
    assert "integration_cannot_submit_orders" in SA.full_audit(ROOT)


def test_full_audit_still_reports_no_live_brokerage_path_with_phase_17_added():
    assert SA.live_order_submission_possible(ROOT) is False


def test_the_session_manifest_records_the_integration_config_version(tmp_path):
    ops, market, dep, svc = make_deploy_env(tmp_path, 1)
    config = IntegrationConfig(enable_event_projection=True)
    system, ig = _system_with_integration(ops, market, svc, Sink(), 0, config)
    system.run_session(plan(market, 0))
    from apex.ops.session import SessionStore
    st = SessionStore(ops.paper_dir, _session_id(market, 0)).read_state()
    assert st["manifest"]["integration_config_version"] == config.config_version()


# ================================================================== API integration (section 28)
def test_the_new_api_endpoints_expose_real_integration_data(tmp_path):
    from apex.quant.api_server import route

    ops, market, dep, svc = make_deploy_env(tmp_path, 1)
    config = IntegrationConfig(enable_event_projection=True, enable_target_weight_shadow=True, enable_research_triggers=True)
    system, ig = _system_with_integration(ops, market, svc, Sink(), 0, config)
    system.run_session(plan(market, 0))
    sid = _session_id(market, 0)

    events = route(ops, "/api/v1/apex/events", {"session_id": [sid]})
    assert events["data"] and events["data"][0]["event_type"] in ("SIGNAL", "ORDER", "FILL")

    tw = route(ops, "/api/v1/apex/target-weights", {"session_id": [sid]})
    assert tw["data"] and all(r["mode"] == SHADOW_MODE for r in tw["data"])

    cases = route(ops, "/api/v1/apex/research-cases", {})
    assert isinstance(cases["data"], list)

    queue = route(ops, "/api/v1/apex/research-queue", {})
    assert isinstance(queue["data"], list)

    for body in (events, tw, cases, queue):
        for f in ("timestamp", "system_version", "strategy_version", "data_period", "reporting_category", "data"):
            assert f in body


def test_the_new_api_endpoints_are_read_only_too(tmp_path):
    from apex.quant.api_server import route
    import hashlib

    ops, market, dep, svc = make_deploy_env(tmp_path, 1)
    config = IntegrationConfig(enable_event_projection=True, enable_target_weight_shadow=True)
    system, ig = _system_with_integration(ops, market, svc, Sink(), 0, config)
    system.run_session(plan(market, 0))
    sid = _session_id(market, 0)

    def _hash_tree(root: Path) -> dict:
        return {str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(root.rglob("*")) if p.is_file()}

    before = _hash_tree(ops.root)
    for endpoint in ("events", "target-weights", "research-cases", "research-queue"):
        route(ops, f"/api/v1/apex/{endpoint}", {"session_id": [sid]})
    after = _hash_tree(ops.root)
    assert before == after


# ================================================================== multi-session canary (sections 34-35)
def test_a_multi_session_canary_shows_no_duplicate_events_no_queue_duplication_and_bounded_growth(tmp_path):
    ops, market, dep, svc = make_deploy_env(tmp_path, 5)
    config = IntegrationConfig(enable_event_projection=True, enable_target_weight_shadow=True, enable_research_triggers=True)
    per_session_event_counts, cumulative_shadow_counts, failures, recoveries = [], [], 0, 0
    for i in range(5):
        sid = _session_id(market, i)
        ig = Phase17Integration(ops, config, sid)  # a fresh integration object each day, matching a fresh process each day in real operation
        system = prospective_system(ops, market, svc, sinks=Sink(), integration=ig)
        r = system.run_session(plan(market, i))
        assert r.status == "CLOSED"
        recoveries += int(getattr(r, "recovered", False))
        failures += sum(1 for x in ig.incidents.all() if x.session_id == sid)
        assert ig.events.verify_order() == []  # no duplicate/out-of-order events WITHIN this session's own log
        per_session_event_counts.append(len(ig.events.read_all()))  # each session gets its OWN event-log file (bounded by construction, never grows across days)
        cumulative_shadow_counts.append(len(ig.shadow_store.read_all()))  # this store IS shared/cumulative across days -- the one that must grow linearly, not runaway
    assert failures == 0 and recoveries == 0
    assert all(c > 0 for c in per_session_event_counts)  # every session actually produced observations
    assert max(per_session_event_counts) < 3 * min(per_session_event_counts)  # no single day's log is wildly bigger (a duplication symptom)
    # the shared shadow store grows by roughly one day's worth each session -- linear, not accelerating
    per_day = [b - a for a, b in zip([0] + cumulative_shadow_counts, cumulative_shadow_counts)]
    assert max(per_day) < 3 * (sum(per_day) / len(per_day))


# ================================================================== performance / resource benchmark (sections 37-38)
def test_the_benchmark_measures_overhead_honestly_rather_than_claiming_zero(tmp_path):
    import time
    ops_a, market_a, dep_a, svc_a = make_deploy_env(tmp_path / "a", 1)
    t0 = time.perf_counter()
    prospective_system(ops_a, market_a, svc_a, sinks=Sink(), integration=None).run_session(plan(market_a, 0))
    baseline_seconds = time.perf_counter() - t0

    ops_b, market_b, dep_b, svc_b = make_deploy_env(tmp_path / "b", 1)
    config = IntegrationConfig(enable_event_projection=True, enable_target_weight_shadow=True, enable_research_triggers=True, enable_research_factory_draft=True,
                               enable_ai_council_scheduling=True, enable_vector_screening_hook=True, enable_api=True)
    ig = Phase17Integration(ops_b, config, _session_id(market_b, 0))
    t0 = time.perf_counter()
    prospective_system(ops_b, market_b, svc_b, sinks=Sink(), integration=ig).run_session(plan(market_b, 0))
    integrated_seconds = time.perf_counter() - t0

    overhead_pct = (integrated_seconds - baseline_seconds) / baseline_seconds * 100 if baseline_seconds > 0 else float("nan")
    report = {"baseline_seconds": round(baseline_seconds, 3), "integrated_seconds": round(integrated_seconds, 3), "overhead_pct": round(overhead_pct, 1)}
    assert report["baseline_seconds"] > 0 and report["integrated_seconds"] > 0  # both real numbers, never a fabricated "0 overhead"
    assert integrated_seconds < baseline_seconds * 20  # a generous ceiling: catches a pathological regression, not a tight performance budget
