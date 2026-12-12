# audit-fixture: contains regexes / snippets that the audits look for
"""Static safety checks (Phase 9 section 35): paper-only, no live-broker surface, research/paper isolation by import graph, no secret handling
mistakes, no silent 'latest model' fallback, import-time purity. These read the source tree, so a regression cannot hide behind a mocked runtime."""

import ast
import re
import subprocess
import sys
from functools import lru_cache
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
OPS = sorted((ROOT / "apex" / "ops").glob("*.py"))
NEW_SOURCES = OPS + [ROOT / "apex" / "intraday" / "ids.py"] + sorted((ROOT / "scripts").glob("apex_*.py"))
BROKER_MODULES = ("alpaca", "apex.execution.alpaca_broker", "apex.execution.broker", "apex.execution.order_router", "ib_insync", "ccxt", "robin_stocks")


def _path_of(mod: str) -> Path | None:
    p = ROOT / Path(*mod.split("."))
    if p.with_suffix(".py").exists():
        return p.with_suffix(".py")
    if (p / "__init__.py").exists():
        return p / "__init__.py"
    return None


@lru_cache(maxsize=None)
def _direct(mod: str) -> frozenset[str]:
    path = _path_of(mod)
    if path is None:
        return frozenset()
    out: set[str] = set()
    for n in ast.walk(ast.parse(path.read_text())):
        if isinstance(n, ast.Import):
            out |= {a.name for a in n.names}
        elif isinstance(n, ast.ImportFrom) and n.module and n.level == 0:
            out.add(n.module)
            out |= {f"{n.module}.{a.name}" for a in n.names}  # `from pkg import submodule`
    return frozenset(out)


def closure(mod: str) -> set[str]:
    seen: set[str] = set()
    todo = [mod]
    while todo:
        m = todo.pop()
        if m in seen or not m.startswith("apex"):
            continue
        seen.add(m)
        if _path_of(m) is None:
            continue
        for d in _direct(m):
            todo.append(d)
        parent = m.rsplit(".", 1)[0]
        if "." in m and parent not in seen:
            todo.append(parent)  # importing a.b.c imports a.b (its __init__) first
    return {m for m in seen if _path_of(m) is not None}


def _modules(pkg: str) -> list[str]:
    return sorted(f"{pkg}.{p.stem}" for p in (ROOT / Path(*pkg.split("."))).glob("*.py") if p.stem != "__init__")


#: the modules that can EXECUTE a paper cycle (the only mutating entry points). Reader modules such as `entry_store` import engine constants
#: for their schemas, so reachability of the engine *classes* through a reader is not a path to run a cycle.
PAPER_EXECUTORS = {"apex.ops.runtime", "apex.ops.session", "apex.intraday.portfolio_engine"}
RESEARCH_MUTATORS = {"apex.research_lab.runner", "apex.research_lab.triggers", "apex.research_lab.drift", "apex.research_lab.promotion", "apex.research_lab.reproducibility",
                     "apex.ops.research_ops"}
#: the ONLY parts of the governance context the paper side may read: the frozen manifest and what it references.
PAPER_MAY_READ_GOV = {"manifests", "versions", "artifacts", "features", "datasets"}


def _attrs(path: Path, base: str) -> set[str]:
    """Attribute names accessed as `<base>.X` anywhere in a module (e.g. `gov.shadow`, `ops.gov`)."""
    out = set()
    for n in ast.walk(ast.parse(path.read_text())):
        if isinstance(n, ast.Attribute):
            chain = []
            v = n
            while isinstance(v, ast.Attribute):
                chain.append(v.attr)
                v = v.value
            if isinstance(v, ast.Name):
                chain.append(v.id)
            full = ".".join(reversed(chain))
            if full.startswith(base + "."):
                out.add(full[len(base) + 1:].split(".")[0])
    return out


# ================================================================== research can never reach the paper engine (and shadow can never reach paper)
@pytest.mark.parametrize("mod", _modules("apex.research_lab") + ["apex.ops.research_ops", "apex.ops.research_invariants", "apex.ops.worker_view"])
def test_research_code_cannot_import_a_paper_executor(mod):
    reached = closure(mod) & PAPER_EXECUTORS
    assert not reached, f"{mod} can reach {sorted(reached)}: a RESEARCH->PAPER / SHADOW->PAPER path"


def test_research_lab_has_no_direct_dependency_on_the_intraday_trading_engine():
    for p in (ROOT / "apex" / "research_lab").glob("*.py"):
        direct = {d for d in _direct(f"apex.research_lab.{p.stem}") if d.startswith("apex.intraday")}
        assert not direct, f"{p.name} imports {sorted(direct)}"


def test_the_paper_runtime_reads_governance_only_through_the_manifest_verifier():
    runtime = ROOT / "apex/ops/runtime.py"
    assert "gov" not in _attrs(runtime, "self.ops") and not _attrs(runtime, "ops") & {"gov"}, "the runtime must not touch the governance context directly"
    used = _attrs(ROOT / "apex/ops/manifest_check.py", "gov") | _attrs(ROOT / "apex/ops/manifest_check.py", "ops.gov")
    assert used and used <= PAPER_MAY_READ_GOV, f"manifest verification reaches research-only stores: {sorted(used - PAPER_MAY_READ_GOV)}"
    for mod in ("apex.ops.runtime", "apex.ops.session", "apex.ops.manifest_check"):
        direct = _direct(mod)
        assert not {d for d in direct if d in RESEARCH_MUTATORS or d.startswith("apex.research_lab.shadow")}, (mod, sorted(direct & RESEARCH_MUTATORS))


def test_the_research_side_never_touches_the_paper_directory_or_runtime():
    for name in ("research_ops.py", "worker_view.py"):
        p = ROOT / "apex/ops" / name
        assert "paper_dir" not in p.read_text() and "PaperRuntime" not in p.read_text(), name
        assert not {d for d in _direct(f"apex.ops.{p.stem}") if d in PAPER_EXECUTORS}, name


# ================================================================== paper only: no live brokerage surface
@pytest.mark.parametrize("mod", ["apex.ops.runtime", "apex.ops.session", "apex.ops.cli", "apex.ops.v1_baseline", "apex.intraday.portfolio_engine"])
def test_the_paper_stack_does_not_import_a_brokerage_client(mod):
    reached = {m for m in closure(mod) if any(m == b or m.startswith(b + ".") for b in BROKER_MODULES)}
    external = {d.split(".")[0] for m in closure(mod) for d in _direct(m)} & {"alpaca", "alpaca_trade_api", "ib_insync", "ccxt", "robin_stocks"}
    assert not reached and not external, (reached, external)


@pytest.mark.parametrize("path", [p for p in NEW_SOURCES if p.name != "static_audit.py"], ids=lambda p: p.name)  # static_audit.py DEFINES these patterns; it is audited by test_p10_security_static
def test_no_live_order_submission_or_live_endpoints_in_phase9_sources(path):
    src = path.read_text()
    for pat in (r"submit_order\s*\(", r"\bapi\.alpaca\.markets\b", r"\bpaper\s*=\s*False\b", r"\bpaper_trading\s*=\s*False\b", r"\bALPACA_(?:API_)?(?:KEY|SECRET)", r"\blive_trading\b",
                r"place_order\s*\(", r"\.orders\.create"):
        assert not re.search(pat, src), f"{path.name}: matches {pat!r}"


def test_intraday_engine_sources_have_no_broker_calls():
    for p in (ROOT / "apex" / "intraday").glob("*.py"):
        assert not re.search(r"submit_order\s*\(|api\.alpaca\.markets|place_order\s*\(", p.read_text()), p.name


# ================================================================== secrets
SECRET_LITERALS = re.compile(r"(sk-[A-Za-z0-9]{16,}|xox[abp]-[A-Za-z0-9-]{10,}|AKIA[0-9A-Z]{12,}|ghp_[A-Za-z0-9]{20,}|-----BEGIN [A-Z ]*PRIVATE KEY-----|"
                             r"https?://[^\s\"']*[?&](?:token|api[_-]?key|secret|sig)=[A-Za-z0-9]{8,}|https?://[^/\s\"']+:[^/\s\"'@]+@)")


@pytest.mark.parametrize("path", NEW_SOURCES, ids=lambda p: p.name)
def test_no_hard_coded_secrets_in_phase9_sources(path):
    assert not SECRET_LITERALS.search(path.read_text()), path.name


@pytest.mark.parametrize("path", [p for p in OPS if p.stem not in ("cli",)], ids=lambda p: p.name)
def test_library_modules_never_print(path):
    calls = [n for n in ast.walk(ast.parse(path.read_text())) if isinstance(n, ast.Call) and getattr(n.func, "id", None) == "print"]
    assert not calls, f"{path.name} prints (output must go through the CLI layer, which redacts)"


def test_environment_values_are_read_only_through_the_secret_helpers():
    """`os.environ` / `os.getenv` in apex/ops appear only in the secrets module and the context that hands `env` to it; no module formats a raw value."""
    allowed = {"secrets.py", "context.py", "cli.py", "options_research.py"}  # options_research reads one directory path (APEX_HISTORICAL_OPTIONS_DIR), never a secret
    for p in OPS:
        if p.name in allowed:
            continue
        src = p.read_text()
        assert "os.environ" not in src and "getenv(" not in src, p.name


def test_no_unsafe_deserialization_or_dynamic_execution_in_ops():
    for p in NEW_SOURCES:
        tree = ast.parse(p.read_text())
        imported = {a.name for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names} | {n.module for n in ast.walk(tree) if isinstance(n, ast.ImportFrom) and n.module}
        assert not ({"pickle", "marshal", "shelve", "dill", "cloudpickle", "subprocess_shell"} & imported), p.name
        for n in ast.walk(tree):
            if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id in ("eval", "exec", "compile", "__import__"):
                pytest.fail(f"{p.name}:{n.lineno} calls {n.func.id}")
            if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and n.func.attr in ("system", "popen") and getattr(n.func.value, "id", None) == "os":
                pytest.fail(f"{p.name}:{n.lineno} shells out")
            if isinstance(n, ast.keyword) and n.arg == "shell" and getattr(n.value, "value", False) is True:
                pytest.fail(f"{p.name}:{n.lineno} uses shell=True")


# ================================================================== fail closed: no silent 'latest model'
GUARDED = [ROOT / "apex/research_lab/manifest.py", ROOT / "apex/ops/manifest_check.py", ROOT / "apex/ops/runtime.py", ROOT / "apex/intraday/portfolio_engine.py"]


@pytest.mark.parametrize("path", GUARDED, ids=lambda p: p.name)
def test_no_latest_model_fallback_exists_in_the_activation_path(path):
    names = set()
    for n in ast.walk(ast.parse(path.read_text())):
        if isinstance(n, (ast.FunctionDef, ast.ClassDef)):
            names.add(n.name)
        elif isinstance(n, ast.Attribute):
            names.add(n.attr)
        elif isinstance(n, ast.Name):
            names.add(n.id)
    assert not [x for x in names if re.search(r"latest|most_recent|fallback|default_model", x, re.I)], path.name


def test_production_code_never_opts_out_of_the_manifest_requirement():
    for p in (ROOT / "apex").rglob("*.py"):
        if p.name == "portfolio_engine.py":
            continue
        assert "allow_unmanifested=True" not in p.read_text() and "allow_unmanifested = True" not in p.read_text(), p
    for p in (ROOT / "scripts").glob("*.py"):
        assert "allow_unmanifested" not in p.read_text(), p
    src = (ROOT / "apex/intraday/portfolio_engine.py").read_text()
    assert re.search(r"allow_unmanifested:\s*bool\s*=\s*False", src)  # the default is strict


def test_the_paper_runtime_constructs_engines_only_with_the_verified_manifest():
    tree = ast.parse((ROOT / "apex/ops/runtime.py").read_text())
    calls = [n for n in ast.walk(tree) if isinstance(n, ast.Call) and getattr(n.func, "id", getattr(n.func, "attr", None)) == "PortfolioEngine"]
    assert calls
    for c in calls:
        kw = {k.arg for k in c.keywords}
        assert "active_manifest" in kw and "allow_unmanifested" not in kw


# ================================================================== determinism / hygiene
def test_random_uuids_exist_only_in_the_id_module():
    for p in (ROOT / "apex" / "intraday").glob("*.py"):
        if p.name == "ids.py":
            continue
        assert "uuid" not in p.read_text(), f"{p.name} bypasses apex.intraday.ids (crash replay needs deterministic ids)"


def test_scripts_are_thin_wrappers_around_the_cli():
    for name in ("apex_paper", "apex_research", "apex_governance", "apex_diagnose"):
        src = (ROOT / "scripts" / f"{name}.py").read_text()
        assert "main_for_group" in src and len(src.splitlines()) < 30 and "os.environ" not in src


def test_importing_the_ops_package_has_no_side_effects(tmp_path):
    code = "import importlib, pathlib\n" + "\n".join(f"importlib.import_module('{m}')" for m in _modules("apex.ops")) + "\nprint('ok')\n"
    r = subprocess.run([sys.executable, "-c", code], cwd=tmp_path, capture_output=True, text=True, env={"PATH": "/usr/bin:/bin", "PYTHONPATH": str(ROOT)}, timeout=180)
    assert r.returncode == 0 and r.stdout.strip() == "ok", r.stderr[-800:]
    assert list(tmp_path.iterdir()) == []  # no directories, logs or state files created at import time
