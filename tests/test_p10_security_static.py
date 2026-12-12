# audit-fixture: this file plants violations in scratch trees to prove the audits fire
"""Security audit and static architecture audit (Phase 10 sections 38, 39, 43): paper-only, no live order path, secrets only from the environment and
absent from every log, and the seven architectural guarantees -- each proven BOTH on the real tree and by planting a violation in a scratch tree."""

import json
import subprocess
import sys
import textwrap
from pathlib import Path

import pandas as pd
import pytest

from apex.ops import static_audit as SA
from apex.ops.audit import AuditEventType as A
from apex.research_lab.common import IntegrityError, OOSLockedError
from apex.research_lab.spec import PeriodSpec
from tests.lab_fixtures import UNIVERSE as LAB_UNIVERSE, supported_spec
from tests.ops_lab import run_supported
from tests.p10_fixtures import make_env, new_system, plan, run_sessions

ROOT = Path(__file__).resolve().parents[1]


# ================================================================== the real tree
def test_the_real_repository_passes_every_audit():
    audit = SA.full_audit(ROOT)
    assert {k: v for k, v in audit.items() if v} == {}, audit


def test_live_order_submission_is_false():
    LIVE_ORDER_SUBMISSION = SA.live_order_submission_possible(ROOT)
    assert LIVE_ORDER_SUBMISSION is False


def test_the_only_order_submission_sites_are_the_paper_locked_adapter_and_its_callers():
    sites = SA.order_submission_sites(ROOT)
    files = {s.split(":")[0] for s in sites}
    assert files == {"apex/execution/broker/alpaca_paper.py", "apex/execution/broker/base.py", "apex/execution/signal_to_order.py"}, sites


def test_the_paper_adapter_is_locked_to_paper_and_takes_credentials_only_from_the_environment(monkeypatch):
    import apex.execution.broker.alpaca_paper as ap
    captured = {}

    class FakeClient:
        def __init__(self, **kw):
            captured.update(kw)

        def get_account(self):
            return type("A", (), {"equity": "1", "cash": "1", "buying_power": "1", "status": "ACTIVE", "trading_blocked": False, "account_blocked": False})()
    monkeypatch.setattr(ap, "TradingClient", FakeClient)
    cls = next(v for v in vars(ap).values() if isinstance(v, type) and v.__name__.endswith("Broker") and "Paper" in v.__name__)
    monkeypatch.setenv("ALPACA_API_KEY_ID", "test-key-id-123456")
    monkeypatch.setenv("ALPACA_API_SECRET_KEY", "test-secret-value-123456")
    b = cls()
    assert captured["paper"] is True and captured["api_key"] == "test-key-id-123456"  # paper is a literal; the key came from the environment
    import inspect
    assert "paper" not in inspect.signature(cls.__init__).parameters  # there is no parameter that could turn it off
    monkeypatch.delenv("ALPACA_API_KEY_ID")
    with pytest.raises((KeyError, ValueError, RuntimeError)):
        cls()  # and without the environment it refuses to construct (no hard-coded fallback credential)
    _ = b


def test_the_paper_system_never_imports_a_brokerage_library_at_runtime():
    code = textwrap.dedent("""
        import sys, tempfile, pathlib
        sys.path.insert(0, %r)
        from tests.p10_fixtures import make_env, new_system, plan
        ops, market = make_env(pathlib.Path(tempfile.mkdtemp()), 2)
        r = new_system(ops, market).run_session(plan(market))
        loaded = [m for m in sys.modules if m.split('.')[0] in ('alpaca', 'alpaca_trade_api', 'ib_insync', 'ccxt') or m.startswith('apex.execution.broker') or m == 'requests']
        print(r.status, loaded)
    """) % str(ROOT)
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=300, cwd=ROOT).stdout.strip().splitlines()[-1]
    assert out == "CLOSED []", out  # a whole simulated session ran with no broker or network library ever loaded


def test_the_static_check_would_fail_if_a_live_adapter_were_introduced(tmp_path):
    root = tmp_path / "repo"
    (root / "apex" / "execution" / "broker").mkdir(parents=True)
    (root / "scripts").mkdir()
    (root / "tests").mkdir()
    (root / "apex" / "execution" / "broker" / "base.py").write_text("class Broker: ...\n")
    (root / "apex" / "execution" / "broker" / "live.py").write_text("from apex.execution.broker.base import Broker\nclass LiveBroker(Broker):\n    is_paper = False\n")
    assert SA.live_order_submission_possible(root) is True
    assert any("not a paper adapter" in v for v in SA.broker_adapters_are_paper_locked(root))


# ================================================================== planted violations (each guard must fire)
def _mini_repo(tmp_path, files: dict[str, str]) -> Path:
    root = tmp_path / "repo"
    for rel, src in files.items():
        p = root / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(textwrap.dedent(src))
    for d in {Path(r).parent for r in files}:
        for parent in [root / d, *(root / d).parents]:
            if parent == root.parent:
                break
            if (parent / "__init__.py").exists() is False and parent != root and "tests" not in parent.parts:
                (parent / "__init__.py").write_text("")
    (root / "scripts").mkdir(exist_ok=True)
    (root / "tests").mkdir(exist_ok=True)
    return root


def test_research_reaching_the_paper_engine_is_detected(tmp_path):
    root = _mini_repo(tmp_path, {"apex/research_lab/sneaky.py": "from apex.ops import runtime\n", "apex/ops/runtime.py": "X = 1\n", "apex/ops/session.py": "Y = 1\n", "apex/ops/research_ops.py": "Z=1\n",
                                 "apex/ops/research_invariants.py": "Z=1\n", "apex/ops/worker_view.py": "Z=1\n"})
    v = SA.research_cannot_reach_paper(root)
    assert v and "sneaky" in v[0] and "apex.ops.runtime" in v[0]


def test_shadow_reaching_the_paper_engine_is_detected(tmp_path):
    root = _mini_repo(tmp_path, {"apex/research_lab/shadow.py": "from apex.intraday import portfolio_engine\n", "apex/intraday/portfolio_engine.py": "P = 1\n", "apex/ops/runtime.py": "X=1\n",
                                 "apex/ops/session.py": "Y=1\n", "apex/ops/research_ops.py": "Z=1\n", "apex/ops/research_invariants.py": "Z=1\n", "apex/ops/worker_view.py": "Z=1\n"})
    assert any("shadow" in v for v in SA.research_cannot_reach_paper(root))


def test_the_paper_engine_depending_on_research_execution_is_detected(tmp_path):
    root = _mini_repo(tmp_path, {"apex/ops/runtime.py": "from apex.research_lab import promotion\n", "apex/research_lab/promotion.py": "A=1\n"})
    assert any("runtime" in v and "promotion" in v for v in SA.paper_cannot_reach_research(root))


def test_base44_becoming_a_source_of_truth_is_detected(tmp_path):
    root = _mini_repo(tmp_path, {"apex/ops/runtime.py": "from apex.ops import sync\n", "apex/ops/sync.py": "import requests\n"})
    v = SA.base44_not_source_of_truth(root)
    assert v and "apex.ops.sync" in v[0]


@pytest.mark.parametrize("src,frag", [
    ("import alpaca_trade_api\n", "brokerage library"),
    ("from alpaca.trading.client import TradingClient\nc = TradingClient(key, secret, paper=False)\n", "paper= is not the literal True"),
    ("from alpaca.trading.client import TradingClient\nc = TradingClient(key, secret)\n", "outside the paper-locked adapter"),
    ("URL = 'https://api.alpaca.markets/v2/orders'\n", "LIVE Alpaca"),
    ("import os\nBASE = os.environ['ALPACA_BASE_URL']\n", "configurable / live Alpaca"),
])
def test_live_order_constructs_are_detected(tmp_path, src, frag):
    root = _mini_repo(tmp_path, {"apex/execution/thing.py": src})
    assert any(frag in v for v in SA.live_order_paths(root)), SA.live_order_paths(root)


def test_a_paper_true_literal_is_accepted_only_inside_the_paper_adapter(tmp_path):
    ok = _mini_repo(tmp_path, {"apex/execution/broker/alpaca_paper.py": "from alpaca.trading.client import TradingClient\nc = TradingClient(k, s, paper=True)\n"})
    assert SA.live_order_paths(ok) == []
    elsewhere = _mini_repo(tmp_path / "b", {"apex/execution/other.py": "from alpaca.trading.client import TradingClient\nc = TradingClient(k, s, paper=True)\n"})
    assert SA.live_order_paths(elsewhere)


def test_hardcoded_secrets_and_tracked_env_files_are_detected(tmp_path):
    fake = "sk-" + "A" * 26
    root = _mini_repo(tmp_path, {"apex/x.py": f"KEY = '{fake}'\n", "scripts/y.py": "webhook_url = 'https://h.example.com/x?token=" + "b" * 20 + "'\n"})
    assert len(SA.hardcoded_secrets(root)) == 2
    (root / ".env").write_text("SECRET=1\n")
    subprocess.run(["git", "init", "-q"], cwd=root, check=True)
    subprocess.run(["git", "add", "-f", ".env"], cwd=root, check=True)
    assert SA.env_file_tracked(root) == [".env is tracked by git"]


def test_a_test_pointing_at_a_live_service_is_detected(tmp_path):
    root = _mini_repo(tmp_path, {"apex/a.py": "A=1\n"})
    (root / "tests" / "test_bad.py").write_text("URL = 'https://api.real-broker.com/v1/orders'\n")
    (root / "tests" / "test_ok.py").write_text("URL = 'https://hooks.example.com/x'\nP = 'https://paper-api.alpaca.markets/v2'\n")
    v = SA.tests_pointing_at_live_services(root)
    assert len(v) == 1 and "test_bad.py" in v[0]


# ================================================================== secrets
def test_credentials_are_read_only_from_the_environment():
    reads = SA.secret_env_reads(ROOT)
    assert set(reads) == {"BASE44_WEBHOOK_API_KEY", "BASE44_WEBHOOK_URL", "ALPACA_API_KEY_ID", "ALPACA_API_SECRET_KEY", "EMAIL_APP_PASSWORD"}, sorted(reads)
    assert SA.hardcoded_secrets(ROOT) == []


def test_secrets_never_reach_any_file_the_system_writes(tmp_path):
    secret_key, secret_url = "sk-live-VERYSECRETKEY-98765432100", "https://hooks.private.example/ingest?token=PRIVATETOKEN987654"
    env = {"BASE44_WEBHOOK_API_KEY": secret_key, "BASE44_PERFORMANCE_WEBHOOK_URL": secret_url, "BASE44_RESEARCH_WEBHOOK_URL": secret_url, "ALPACA_API_SECRET_KEY": "alpaca-secret-000111222333"}

    class Leaky:
        def send(self, payload):
            raise ConnectionError(f"cannot reach {secret_url} with key {secret_key}")  # a sink error that mentions the secrets
    ops, market = make_env(tmp_path, 3, env=env)
    system = new_system(ops, market, sinks=Leaky())
    reports = run_sessions(system, market, 2)
    assert all(r.ok for r in reports)
    blob = ""
    for p in (ops.root).rglob("*"):
        if p.is_file() and p.suffix in (".json", ".jsonl", ".csv", ".md", ".txt", ".tmp", ""):
            try:
                blob += p.read_text(errors="ignore")
            except OSError:
                pass
    for leak in (secret_key, "PRIVATETOKEN987654", "hooks.private.example", "alpaca-secret-000111222333", "VERYSECRETKEY"):
        assert leak not in blob, leak  # not in audit, health, evidence, queue, session state or stores
    from apex.ops.diagnostics import run_diagnostics
    d = json.dumps(run_diagnostics(ops))
    assert secret_key not in d and "PRIVATETOKEN" not in d and "CONFIGURED" in d


def test_the_repository_holds_no_env_file_with_real_credentials():
    tracked = subprocess.run(["git", "ls-files"], cwd=ROOT, capture_output=True, text=True).stdout.split()
    assert not [f for f in tracked if Path(f).name.startswith(".env") and Path(f).name != ".env.example"]


# ================================================================== the seven architectural guarantees at runtime
def test_research_cannot_execute_live_trading():
    for mod in SA.modules_in("apex.research_lab", ROOT) + ["apex.ops.research_ops"]:
        assert not {m for m in SA.closure(mod, ROOT) if m.startswith("apex.execution.broker") or m.split(".")[0] in SA.BROKER_LIBS}, mod


def test_active_paper_cannot_load_an_unregistered_model(tmp_path):
    ops, market = make_env(tmp_path, 2)
    from apex.research_lab.manifest import ActiveModelManifest
    m = ops.gov.manifests.load_active("APEX-V1")
    ghost = ActiveModelManifest(**{**m.__dict__, "model_version": "ghost-model-v9", "activated_at": "2030-01-01T00:00:00+00:00"})
    ops.gov.manifests.append_activation("PROMOTION", ghost, m.model_version, {"approver": "x", "approval_reason": "y"}, "ACT-GHOST")
    r = new_system(ops, market).run_session(plan(market))
    assert r.status == "STARTUP_BLOCKED" and "ACTIVE_MANIFEST_INVALID" in r.detail
    assert not (ops.paper_dir / "sessions").exists()


def test_historical_results_cannot_be_rewritten(tmp_path):
    ops, market = make_env(tmp_path, 2)
    exp, runner, out = run_supported(ops)
    from apex.research_lab import run_store as rs
    store = rs.ExperimentRunStore(ops.gov.runs_dir, exp.experiment_id)
    with pytest.raises(IntegrityError, match="immutable"):
        store.write_stage(rs.STAGE_OOS, {"tampered": True})
    from apex.ops.evidence import evidence_dir, verify_package
    run_sessions(new_system(ops, market), market, 1)
    (evidence_dir(ops, "SES-20240301") / "trades.csv").write_text("x\n")
    with pytest.raises(IntegrityError):
        verify_package(evidence_dir(ops, "SES-20240301"))


def test_locked_oos_cannot_enter_training(tmp_path):
    ops, market = make_env(tmp_path, 2)
    ops.gov.oos_locks.lock(PeriodSpec("2022-01-01", "2022-12-31"), LAB_UNIVERSE, "nehemiah", "final OOS")
    with pytest.raises(OOSLockedError):
        ops.gov.experiments.preregister(supported_spec(), "tester")


_ = (A, pd)
