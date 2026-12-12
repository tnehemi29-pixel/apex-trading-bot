"""Phase 11 fixtures: a PROSPECTIVE deployment home over the labeled synthetic market.

The market is synthetic and only STANDS IN for the real provider (the deployment names provider `yfinance`, the test feed is a `SimulatedSource`), so the machinery of
prospective operation -- guards, provenance, evidence, ledgers, incidents, alerts, drift, reports -- can be exercised offline. Real prospective evidence can only come from
the real provider on real trading days; nothing produced here is, or is ever presented as, such evidence.
"""

import json
from pathlib import Path

from apex.ops import release as REL
from apex.ops.harness import make_system
from apex.ops.prospective import ProspectiveService, init_deployment, load_deployment
from apex.ops.runtime import RuntimeConfig
from apex.ops.simulation import SCENARIO_SEGMENTS, SimulatedSource, SyntheticMarket
from apex.ops.system import regular_session_plan
from tests.ops_fixtures import COMMIT, TickClock, make_ops, register_baseline

ROOT = Path(__file__).resolve().parents[1]
RELEASE = "apex-rc-test"
GOOD_REPORT = {"command": "pytest -q tests", "git_commit": COMMIT, "working_tree_clean": True, "passed": 1700, "failed": 0, "errors": 0, "skipped": 0, "returncode": 0,
               "summary": "1700 passed", "run_at": "x", "report_hash": "rep-p11"}
OK_PROBE = lambda: (True, "provider answered (test double)")  # noqa: E731


def stage_release(home_ops, tmp_path, report=GOOD_REPORT, version=RELEASE):
    """The candidate is built in a REFERENCE home (as `release-check` does) and copied into the deployment home along with its test report."""
    ref = make_ops(tmp_path / "ref_release")
    register_baseline(ref)
    rm = REL.build_release_manifest(ref, version, report)
    REL.save_release(home_ops.root, rm)
    (home_ops.root / "releases").mkdir(parents=True, exist_ok=True)
    (home_ops.root / "releases" / "test_report.json").write_text(json.dumps(report))
    return rm


def make_deploy_env(tmp_path, sessions=6, segments=SCENARIO_SEGMENTS, seed=1, deploy=True, clean=True, env=None, realtime=False, report=GOOD_REPORT):
    """(ops, market, dep, service): a deployed home whose first eligible session is the market's first date."""
    market = SyntheticMarket(seed=seed, sessions=sessions, segments=segments)
    ops = make_ops(tmp_path / "home", clock=TickClock("2024-02-29 22:00:00"), clean=clean, env=env)
    stage_release(ops, tmp_path, report)
    dep = None
    service = None
    if deploy:
        dep = init_deployment(ops, "nehemiah", "Phase 11 test deployment authorization", RELEASE, ROOT, OK_PROBE, None, None, bar_frequency=market.interval.value, realtime_guard=realtime)
        service = ProspectiveService(ops, dep, realtime=realtime, root=ROOT)
    return ops, market, dep, service


def prospective_system(ops, market, service, source=None, sinks=None, fault_hook=None, integration=None):
    dep = load_deployment(ops)
    rc = RuntimeConfig(snapshot_every_n_cycles=4, data_provider=dep.data_provider, bar_frequency=market.interval.value,
                       max_data_age_seconds=float(market.interval.timedelta.total_seconds()) * 1.5, **service.runtime_overrides_for_config())
    return make_system(ops, market, source or SimulatedSource(market), sinks=sinks, fault_hook=fault_hook, runtime=rc, prospective=service, integration=integration)


def plan(market, i=0):
    return regular_session_plan(market.dates[i], market.interval)


def run_days(system, market, n, start=0):
    return [system.run_session(plan(market, i)) for i in range(start, start + n)]
