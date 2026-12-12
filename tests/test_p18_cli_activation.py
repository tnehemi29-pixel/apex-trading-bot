"""Phase 18 (+12-17) -- activating Phase17Integration in the real, live CLI path (`apex.ops.cli_run._live_integration`).
This is the ONE place Phases 12-18 actually start running against a real deployed session; every kill switch it
turns on was already proven zero-behavior-change in isolation (test_p17_integration.py, test_p18_integration_hook.py)
-- what this file proves is that the WIRING itself is correct, scoped only to a real deployed, non-simulated run, and
that a construction failure can never block the real paper session."""

import types

from apex.ops import cli_run
from apex.quant.integration import Phase17Integration
from tests.p11_fixtures import make_deploy_env


def _args(simulated=False):
    return types.SimpleNamespace(simulated=simulated)


# ================================================================== scoping: only the real, deployed, non-simulated path
def test_no_deployment_means_no_integration_attached(tmp_path):
    ops, market, dep, svc = make_deploy_env(tmp_path, 1, deploy=False)
    assert dep is None
    assert cli_run._live_integration(ops, dep, _args()) is None


def test_a_simulated_run_never_gets_integration_attached_even_with_a_real_deployment(tmp_path):
    ops, market, dep, svc = make_deploy_env(tmp_path, 1, deploy=True)
    assert cli_run._live_integration(ops, dep, _args(simulated=True)) is None


def test_a_real_deployed_non_simulated_run_gets_a_real_integration_attached(tmp_path):
    ops, market, dep, svc = make_deploy_env(tmp_path, 1, deploy=True)
    ig = cli_run._live_integration(ops, dep, _args())
    assert isinstance(ig, Phase17Integration)
    assert ig.session_id.startswith("SES-")
    assert set(ig.config.enabled()) == {"event_projection", "target_weight_shadow", "research_triggering", "research_factory", "research_council", "vector_accelerator"}
    assert "api_server" not in ig.config.enabled()  # starting a network-facing API server is a separate, explicit action, never turned on here
    assert ig.learning_store is not None  # Phase 18's continuous_learning is on too


def test_the_session_id_matches_paper_systems_own_internal_derivation_for_today(tmp_path):
    ops, market, dep, svc = make_deploy_env(tmp_path, 1, deploy=True)
    import pandas as pd
    today = pd.Timestamp(ops.clock()).tz_convert("America/New_York").strftime("%Y-%m-%d")
    ig = cli_run._live_integration(ops, dep, _args())
    assert ig.session_id == f"SES-{today.replace('-', '')}"


# ================================================================== fail-safe: construction can never block the real session
def test_a_construction_failure_returns_none_and_records_an_incident_instead_of_raising(tmp_path, monkeypatch):
    ops, market, dep, svc = make_deploy_env(tmp_path, 1, deploy=True)

    def _boom(*a, **kw):
        raise RuntimeError("sabotaged for the fail-safe test")
    monkeypatch.setattr(Phase17Integration, "__init__", _boom)
    ig = cli_run._live_integration(ops, dep, _args())
    assert ig is None
    from apex.ops.incidents import IncidentLog
    assert any(i.component == "integration_construction" for i in IncidentLog(ops).all())


# ================================================================== end to end: attached to a real system, real session still closes
def test_a_system_built_through_live_integration_still_runs_and_closes_normally(tmp_path):
    """Not through the CLI's own real-provider plumbing (that needs a live/network data source) -- instead attaches
    the SAME object `_live_integration` would produce to the SAME kind of deployed system the test harness already
    proves is zero-behavior-change (test_p18_integration_hook.py), confirming the object this function builds is a
    fully working, not just importable, Phase17Integration."""
    ops, market, dep, svc = make_deploy_env(tmp_path, 1, deploy=True)
    ig = cli_run._live_integration(ops, dep, _args())
    from tests.p11_fixtures import plan, prospective_system

    class Sink:
        def send(self, p):
            return type("R", (), {"status": "SYNCED", "attempts": 1, "error": None})()
    system = prospective_system(ops, market, svc, sinks=Sink(), integration=ig)
    r = system.run_session(plan(market, 0))
    assert r.status == "CLOSED"
    assert ig.learning_store is not None and ig.scorecard()["continuous_learning_status"] in ("PASS", "FAIL")
