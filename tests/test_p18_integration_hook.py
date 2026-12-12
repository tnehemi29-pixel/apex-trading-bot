"""Phase 18 -- wiring continuous learning's OBSERVATION step into the real Phase17Integration close hook. The single
most important test here mirrors Phase 17's own critical test: enabling continuous_learning changes NOTHING about
the actual paper decisions -- it only records TradeLearningRecords for trades that closed this session."""

import hashlib
from pathlib import Path

import pandas as pd

from apex.ops.health import ComponentStatus as CS
from apex.quant.integration import IntegrationConfig, Phase17Integration
from apex.quant.learning_safety import LearningConfig
from tests.p11_fixtures import make_deploy_env, plan, prospective_system

ROOT = Path(__file__).resolve().parents[1]


class Sink:
    def send(self, p):
        return type("R", (), {"status": "SYNCED", "attempts": 1, "error": None})()


def _session_id(market, i=0):
    return f"SES-{market.dates[i].replace('-', '')}"


def _system_with_learning(ops, market, service, sink, i, config, learning_config):
    ig = Phase17Integration(ops, config, _session_id(market, i), learning_config=learning_config)
    return prospective_system(ops, market, service, sinks=sink, integration=ig), ig


def _run_days(ops, market, svc, config, learning_config, n):
    """A fresh Phase17Integration each day, matching a fresh process each day in real operation -- exactly
    Phase 17's own established multi-session pattern (test_a_multi_session_canary_...)."""
    last_ig = None
    for i in range(n):
        ig = Phase17Integration(ops, config, _session_id(market, i), learning_config=learning_config)
        system = prospective_system(ops, market, svc, sinks=Sink(), integration=ig)
        r = system.run_session(plan(market, i))
        assert r.status == "CLOSED"
        last_ig = ig
    return last_ig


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
def test_continuous_learning_never_changes_a_real_paper_decision(tmp_path):
    ops_a, market_a, dep_a, svc_a = make_deploy_env(tmp_path / "a", 6)
    ops_b, market_b, dep_b, svc_b = make_deploy_env(tmp_path / "b", 6)

    for i in range(6):
        prospective_system(ops_a, market_a, svc_a, sinks=Sink(), integration=None).run_session(plan(market_a, i))

    learning_config = LearningConfig(enable_continuous_learning=True)
    _run_days(ops_b, market_b, svc_b, IntegrationConfig(), learning_config, 6)

    before, after = _hash_stores(ops_a.paper_dir), _hash_stores(ops_b.paper_dir)
    assert before and before == after, {k: (before.get(k), after.get(k)) for k in set(before) | set(after) if before.get(k) != after.get(k)}


# ================================================================== off by default
def test_no_learning_config_means_no_learning_store_and_no_new_scorecard_key(tmp_path):
    ops, market, dep, svc = make_deploy_env(tmp_path, 1)
    system, ig = _system_with_learning(ops, market, svc, Sink(), 0, IntegrationConfig(enable_event_projection=True), None)
    system.run_session(plan(market, 0))
    assert ig.learning_store is None and ig.learning_health is None
    assert "continuous_learning_status" not in ig.scorecard()


def test_a_learning_config_with_every_flag_off_still_records_nothing(tmp_path):
    ops, market, dep, svc = make_deploy_env(tmp_path, 1)
    system, ig = _system_with_learning(ops, market, svc, Sink(), 0, IntegrationConfig(), LearningConfig(enable_continuous_learning=False))
    system.run_session(plan(market, 0))
    assert ig.learning_store is None
    assert ig.scorecard()["continuous_learning_status"] == "NOT_APPLICABLE"


# ================================================================== recording behavior
def test_continuous_learning_records_every_trade_closed_across_the_run(tmp_path):
    ops, market, dep, svc = make_deploy_env(tmp_path, 6)
    learning_config = LearningConfig(enable_continuous_learning=True)
    last_ig = _run_days(ops, market, svc, IntegrationConfig(), learning_config, 6)

    closed = pd.read_csv(ops.paper_dir / "stores" / "closed_trades.csv")
    all_records = last_ig.learning_store.all()
    assert len(all_records) == len(closed) > 0  # every real closed trade over the 6 sessions got a learning record
    assert {r["trade_id"].split(":")[0] for r in all_records} == set(closed["position_id"])


def test_recording_is_idempotent_across_a_fresh_process_on_the_same_session(tmp_path):
    ops, market, dep, svc = make_deploy_env(tmp_path, 6)
    learning_config = LearningConfig(enable_continuous_learning=True)
    last_ig = _run_days(ops, market, svc, IntegrationConfig(), learning_config, 6)
    n_first = len(last_ig.learning_store.all())

    ig2 = Phase17Integration(ops, IntegrationConfig(), _session_id(market, 5), learning_config=learning_config)
    ig2._learning_cycle()  # re-processing the last session's already-recorded trades again, as a fresh process would on restart
    assert len(ig2.learning_store.all()) == n_first


# ================================================================== failure isolation (mirrors Phase 17's own pattern exactly)
def test_a_failure_inside_the_learning_hook_never_halts_or_corrupts_the_real_session(tmp_path):
    ops, market, dep, svc = make_deploy_env(tmp_path, 1)
    learning_config = LearningConfig(enable_continuous_learning=True)
    system, ig = _system_with_learning(ops, market, svc, Sink(), 0, IntegrationConfig(), learning_config)

    class _BrokenStore:
        def record(self, rec):
            raise RuntimeError("sabotaged for the failure-isolation test")
    ig.learning_store = _BrokenStore()  # sabotage: _learning_cycle's own store.record call now raises

    r = system.run_session(plan(market, 0))
    assert r.status == "CLOSED"  # the real session is completely unaffected
    assert any(i.component == "continuous_learning" for i in ig.incidents.all())
    assert ig.learning_health.snapshot()["continuous_learning"]["status"] != CS.HEALTHY.value


# ================================================================== structural safety: still no path to order submission
def test_integration_with_learning_wired_in_still_cannot_submit_orders():
    from apex.ops import static_audit as SA
    assert SA.integration_cannot_submit_orders(ROOT) == []
    assert SA.live_order_submission_possible(ROOT) is False
