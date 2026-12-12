"""Shadow mode, research/paper isolation and the reporting boundary
(spec sections 21, 22, 32, 35, 37 'Shadow Mode', 'Research Isolation')."""

import ast
import json
from pathlib import Path

import pandas as pd
import pytest

from apex.research_lab import promotion as pm
from apex.research_lab.common import GovernanceError, PortfolioType
from apex.research_lab.reporting import assert_no_mixing, build_research_payload, make_research_syncer, RESEARCH_WEBHOOK_URL_ENV
from apex.research_lab.shadow import ShadowPortfolio, ShadowRecord, shadow_performance
from tests.lab_flow import feed_shadow, start_shadow, supported_run, to_pending
from tests.perf_sim import START, Sim

LAB = Path("apex/research_lab")


# ------------------------------------------------------------------ shadow records
def test_shadow_record_carries_every_required_field_and_portfolio_type_shadow(tmp_path):
    ctx, exp, runner, out, src = supported_run(tmp_path)
    start_shadow(ctx, exp)
    feed_shadow(ctx, exp, runner, src, n=3)
    recs = ctx.shadow.load_records(exp.spec.candidate_model_version)
    assert len(recs) == 3 * len(exp.spec.asset_universe)
    for r in recs:
        for f in ("timestamp", "asset", "active_signal", "shadow_signal", "active_prediction", "shadow_prediction", "regime", "hypothetical_trade", "portfolio_type"):
            assert f in r, f
        assert r["portfolio_type"] == "SHADOW" and r["hypothetical_trade"]["hypothetical"] is True and r["hypothetical_trade"]["orders_placed"] == 0
        assert r["hypothetical_trade"]["action"] in ("BUY", "SELL", "HOLD") and r["active_model_version"] == "v1-model"
    assert {r["portfolio_type"] for r in ctx.shadow.load_ledger()} == {"SHADOW"}


def test_a_record_with_any_other_portfolio_type_cannot_exist():
    for bad in ("ACTIVE_PAPER", "HISTORICAL_RESEARCH", "shadow"):
        with pytest.raises(GovernanceError, match="SHADOW"):
            ShadowRecord("t", "A", "m", None, 0, 0, 0, 0, None, {}, portfolio_type=bad)
    with pytest.raises(GovernanceError):
        ShadowPortfolio("m", portfolio_type="ACTIVE_PAPER")


def test_only_shadow_state_models_may_record_shadow_decisions(tmp_path):
    ctx, exp, runner, out, src = supported_run(tmp_path)  # candidate is VALIDATED, not SHADOW
    with pytest.raises(GovernanceError, match="not in SHADOW"):
        feed_shadow(ctx, exp, runner, src, n=1)
    assert ctx.shadow.observation_count(exp.spec.candidate_model_version) == 0


def test_shadow_portfolio_accounting_matches_the_research_return_formula():
    p = ShadowPortfolio("m")
    steps = [("A", 100.0, 0.5), ("A", 102.0, 0.5), ("A", 101.0, 0.0), ("A", 103.0, -0.5)]
    rets = [p.step(a, c, pos, 10.0)["period_return"] for a, c, pos in steps]
    assert rets[0] == pytest.approx(-0.5 * 10 / 10_000)  # entry cost only; no position was held into bar 0
    assert rets[1] == pytest.approx(0.5 * 0.02) and rets[2] == pytest.approx(0.5 * (101 / 102 - 1) - 0.5 * 0.001)
    assert rets[3] == pytest.approx(0.0 * (103 / 101 - 1) - 0.5 * 0.001)
    expected = 1.0
    for r in rets:
        expected *= 1 + r
    assert p.equity == pytest.approx(expected)


def test_shadow_performance_is_reported_separately_with_its_type(tmp_path):
    ctx, exp, runner, out, src = supported_run(tmp_path)
    start_shadow(ctx, exp)
    feed_shadow(ctx, exp, runner, src, n=5)
    perf = shadow_performance(ctx.shadow, exp.spec.candidate_model_version)
    assert perf["portfolio_type"] == "SHADOW" and perf["observations"] == 10 and "never combined" in perf["note"] and "final_shadow_equity" in perf
    assert shadow_performance(ctx.shadow, "nobody")["observations"] == 0


# ------------------------------------------------------------------ no impact on the active paper portfolio
def _paper_state(sim):
    e = sim.engine
    return (e.ledger.cash, dict(e.ledger.positions), len(e.order_history), [(p.ticker, p.quantity) for p in e.position_registry.open_positions()],
            sim.results[-1].portfolio_state.equity)


def test_running_research_shadow_and_promotion_prep_never_touches_the_paper_portfolio(tmp_path):
    sim = Sim(tmp_path / "paper")
    for i in range(3):
        sim.cycle(START + pd.Timedelta(minutes=5 * i), {"SPY": 0.6}, {"SPY": 500.0 + i})
    before = _paper_state(sim)
    ctx, exp, runner, out, src = to_pending(tmp_path / "lab")  # full research run + reproducibility + shadow + PROMOTION_PENDING
    assert _paper_state(sim) == before
    # the paper engine keeps working on its own after all of that
    sim.cycle(START + pd.Timedelta(minutes=20), {"SPY": 0.6}, {"SPY": 505.0})
    assert sim.results[-1].reconciliation.ok  # ...and still reconciles


def test_paper_engine_ignores_shadow_and_candidate_signals_when_given_the_active_manifest(tmp_path):
    from apex.intraday.portfolio_events import PortfolioEventType
    from apex.research_lab.manifest import ActiveModelManifest
    from tests.perf_sim import market, obs
    manifest = ActiveModelManifest("APEX-V1", "APEX-V1", "m1", "V1-CLOSE-ONLY", {}, "cfg-1", "a" * 64, "2024-01-01T00:00:00+00:00")
    sim = Sim(tmp_path / "p")
    from apex.intraday.portfolio_engine import PortfolioEngine
    sim.engine = PortfolioEngine(initial_cash=100_000.0, risk_limits=sim.engine.risk_engine.limits, active_manifest=manifest)
    ts = START
    for i in range(3):  # a SHADOW/candidate model ("cand") emits strong signals every cycle; the active model ("m1") is flat
        t = ts + pd.Timedelta(minutes=5 * i)
        r = sim.engine.process_cycle([obs("SPY", 0.9, t, model="cand"), obs("IWM", 0.0, t, model="m1")], {"SPY": market("SPY", 500.0, t), "IWM": market("IWM", 200.0, t)}, t)
        assert [o.model_version for o in r.rejected_observations] == ["cand"]
        assert any(e.event_type == PortfolioEventType.SIGNAL_REJECTED_INACTIVE_MODEL and e.reason_codes == ["NOT_FROZEN_ACTIVE"] for e in r.events)
    assert sim.engine.ledger.cash == 100_000.0 and not sim.engine.position_registry.open_positions() and sim.engine.order_history == []
    assert sim.engine.signal_state_engine.current_state("SPY") is None  # the rejected signal never even entered the state machine


def test_the_frozen_active_model_still_trades_normally_under_the_guard(tmp_path):
    from apex.intraday.portfolio_engine import PortfolioEngine
    from apex.research_lab.manifest import ActiveModelManifest
    from tests.perf_sim import market, obs
    manifest = ActiveModelManifest("APEX-V1", "APEX-V1", "m1", "V1-CLOSE-ONLY", {}, "cfg-1", "a" * 64, "2024-01-01T00:00:00+00:00")
    base = Sim(tmp_path / "p")
    eng = PortfolioEngine(initial_cash=100_000.0, risk_limits=base.engine.risk_engine.limits, active_manifest=manifest)
    for i in range(2):
        t = START + pd.Timedelta(minutes=5 * i)
        r = eng.process_cycle([obs("SPY", 0.6, t, model="m1")], {"SPY": market("SPY", 500.0, t)}, t)
        assert r.rejected_observations == []
    assert eng.position_registry.open_positions() and eng.position_registry.open_positions()[0].entry_model_version == "m1"


def test_default_engine_behaviour_is_unchanged_without_a_manifest(tmp_path):
    sim = Sim(tmp_path / "p")
    for i in range(2):
        r = sim.cycle(START + pd.Timedelta(minutes=5 * i), {"SPY": 0.6}, {"SPY": 500.0})
        assert r.rejected_observations == []
    assert sim.engine.manifest_guard is None and sim.engine.position_registry.open_positions()


def test_approval_changes_the_paper_engine_only_via_a_new_manifest(tmp_path):
    ctx, exp, runner, out, src = to_pending(tmp_path)
    from apex.research_lab.manifest import ManifestGuard
    cand = exp.spec.candidate_model_version
    before = ManifestGuard(ctx.manifests.load_active("APEX-V1"))
    assert before.allows("APEX-V1", "v1-model") and not before.allows("APEX-V2", cand)
    pm.approve(ctx, cand, "nehemiah", "ok", "cfg-1", "APEX-V2", exp.experiment_id)
    after = ManifestGuard(ctx.manifests.load_active("APEX-V1"))
    assert after.allows("APEX-V2", cand) and not after.allows("APEX-V1", "v1-model") and after.manifest_hash != before.manifest_hash


# ------------------------------------------------------------------ static isolation
FORBIDDEN_PREFIXES = (
    "apex.execution.broker", "alpaca", "apex.intraday.entry_engine", "apex.intraday.exit_engine", "apex.intraday.order", "apex.intraday.capital",
    "apex.intraday.portfolio_engine", "apex.intraday.execution_model", "apex.intraday.position_registry", "apex.intraday.risk_engine",
    "apex.intraday.capital_allocator", "scripts.prospective_daily_job", "scripts.daily_trading_job",
)
FORBIDDEN_CALLS = {"submit", "submit_order", "place_order", "live_order", "broker", "cancel_order"}


def _imports(path: Path) -> list[str]:
    out = []
    for node in ast.walk(ast.parse(path.read_text())):
        if isinstance(node, ast.Import):
            out += [a.name for a in node.names]
        elif isinstance(node, ast.ImportFrom):
            out.append(node.module or "")
            out += [f"{node.module}.{a.name}" for a in node.names]
    return out


def test_no_research_module_imports_execution_order_broker_or_portfolio_engine_code():
    for path in sorted(LAB.glob("*.py")):
        for name in _imports(path):
            assert not any(name == f or name.startswith(f + ".") or name.split(".")[0] == f for f in FORBIDDEN_PREFIXES), (path.name, name)


def test_no_research_module_calls_order_submission_functions():
    for path in sorted(LAB.glob("*.py")):
        for node in ast.walk(ast.parse(path.read_text())):
            if isinstance(node, ast.Call):
                fn = node.func
                name = fn.attr if isinstance(fn, ast.Attribute) else fn.id if isinstance(fn, ast.Name) else ""
                assert name not in FORBIDDEN_CALLS, (path.name, name)


AUTOMATION_MODULES = ("runner.py", "worker.py", "triggers.py", "scheduler.py", "drift.py", "performance_drift.py", "reproducibility.py", "reporting.py", "shadow.py")
PRIVILEGED = {"approve", "rollback", "bootstrap_baseline", "reconcile_lifecycle", "_activate", "_supersede", "mark_active", "request_promotion", "append_activation"}


def test_automation_modules_never_reference_approval_activation_or_rollback():
    for name in AUTOMATION_MODULES:
        tree = ast.parse((LAB / name).read_text())
        used = {n.id for n in ast.walk(tree) if isinstance(n, ast.Name)} | {n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute)}
        imported = {a.name for n in ast.walk(tree) if isinstance(n, ast.ImportFrom) for a in n.names}
        assert not (PRIVILEGED & (used | imported)), (name, PRIVILEGED & (used | imported))
        assert "apex.research_lab.promotion" not in _imports(LAB / name), name


def test_only_the_promotion_module_can_enter_frozen_active():
    hits = []
    for path in sorted(LAB.glob("*.py")):
        if "FROZEN_ACTIVE" in path.read_text() and path.name not in ("common.py", "lifecycle.py", "promotion.py", "manifest.py", "runner.py", "reporting.py", "spec.py"):
            hits.append(path.name)
    assert hits == []


def test_paper_engine_only_depends_on_the_manifest_module_of_the_research_layer():
    imports = [n for n in _imports(Path("apex/intraday/portfolio_engine.py")) if n.startswith("apex.research_lab")]
    assert set(imports) <= {"apex.research_lab.manifest", "apex.research_lab.manifest.ActiveModelManifest", "apex.research_lab.manifest.ManifestGuard"}
    for path in Path("apex/intraday").glob("*.py"):
        if path.name != "portfolio_engine.py":
            assert not [n for n in _imports(path) if n.startswith("apex.research_lab")], path.name


# ------------------------------------------------------------------ reporting categories / Base44
def test_research_payload_never_mixes_shadow_or_research_data_with_active_paper_pnl(tmp_path):
    ctx, exp, runner, out, src = to_pending(tmp_path)
    payload = build_research_payload(ctx)
    json.dumps(payload, allow_nan=False)
    assert PortfolioType.ACTIVE_PAPER.value not in payload["reporting_categories"] and set(payload["reporting_categories"]) == {"HISTORICAL_RESEARCH", "SHADOW"}
    for key in ("experiments", "model_versions", "research_reports", "drift_events", "shadow_performance", "promotion_history"):
        assert key in payload
    assert all(r["reporting_category"] == "HISTORICAL_RESEARCH" for r in payload["experiments"] + payload["research_reports"])
    assert payload["shadow_performance"] and all(r["portfolio_type"] == "SHADOW" for r in payload["shadow_performance"])
    assert not {"portfolio_snapshot", "daily_report", "trade_attribution", "strategy_attribution"} & set(payload)
    assert all("contains no portfolio P&L" in r["note"] for r in payload["promotion_history"])
    assert payload["research_reports"][0]["report_markdown"].startswith("# Experiment Report")


def test_assert_no_mixing_catches_violations():
    ok = {"reporting_categories": ["SHADOW"], "shadow_performance": [{"portfolio_type": "SHADOW"}], "experiments": [], "research_reports": []}
    assert_no_mixing(ok)
    with pytest.raises(GovernanceError):
        assert_no_mixing({**ok, "reporting_categories": ["ACTIVE_PAPER"]})
    with pytest.raises(GovernanceError):
        assert_no_mixing({**ok, "portfolio_snapshot": {}})
    with pytest.raises(GovernanceError):
        assert_no_mixing({**ok, "shadow_performance": [{"portfolio_type": "ACTIVE_PAPER"}]})
    with pytest.raises(GovernanceError):
        assert_no_mixing({**ok, "experiments": [{"reporting_category": "SHADOW"}]})


def test_phase7_active_paper_payload_is_labeled_active_paper():
    from tests.perf_frames import evaluate, golden_frames
    from apex.performance.base44_sync import build_performance_payload
    p = build_performance_payload(evaluate(golden_frames()), "2024-06-12")
    assert p["reporting_category"] == "ACTIVE_PAPER" and p["portfolio_id"] == "golden" and "test" in p


def test_research_sync_uses_a_dedicated_endpoint_and_never_the_v1_or_performance_ones(monkeypatch):
    from apex.performance.base44_sync import PERFORMANCE_WEBHOOK_URL_ENV, RetryPolicy
    for var in (RESEARCH_WEBHOOK_URL_ENV, "BASE44_WEBHOOK_URL", PERFORMANCE_WEBHOOK_URL_ENV):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("BASE44_WEBHOOK_URL", "https://example.invalid/ingestApexPortfolio")
    monkeypatch.setenv(PERFORMANCE_WEBHOOK_URL_ENV, "https://example.invalid/performance")
    monkeypatch.setenv("BASE44_WEBHOOK_API_KEY", "k")
    import requests
    monkeypatch.setattr(requests, "post", lambda *a, **k: pytest.fail("research data must not be posted to another endpoint"))
    assert make_research_syncer(RetryPolicy(max_attempts=1)).sync({"a": 1}).status == "NOT_CONFIGURED"


def test_research_sync_failure_never_affects_research_execution(tmp_path):
    ctx, exp, runner, out, src = supported_run(tmp_path)
    from apex.performance.base44_sync import RetryPolicy

    def boom(payload):
        raise ConnectionError("dashboard down")
    res = make_research_syncer(RetryPolicy(max_attempts=2, base_delay_seconds=0), transport=boom).sync(build_research_payload(ctx))
    assert res.status == "FAILED" and ctx.experiments.get(exp.experiment_id).status.value == "COMPLETED"
