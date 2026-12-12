"""Static architecture and security audit (Phase 10, sections 38-39, 43). Pure source analysis: nothing is imported or executed.

Every function returns a list of violations (empty == clean) so the same checks serve the test suite, the release gate and the CLI.
"""

from __future__ import annotations

import ast
import re
import subprocess
from functools import lru_cache
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

# Modules that can EXECUTE a paper cycle (the only mutating entry points).
PAPER_EXECUTORS = {"apex.ops.runtime", "apex.ops.session", "apex.ops.system", "apex.intraday.portfolio_engine"}
# The paper engine's own state path: it must never depend on a reporting destination.
PAPER_STATE_MODULES = ("apex.ops.runtime", "apex.ops.session", "apex.ops.startup", "apex.ops.daily_close", "apex.ops.feed", "apex.ops.signals", "apex.intraday.portfolio_engine")
REPORTING_MODULES = {"apex.ops.reporting_ops", "apex.ops.sync", "apex.performance.base44_sync", "apex.execution.base44_webhook", "apex.execution.base44_payload_mapper", "requests"}
RESEARCH_MUTATORS = {"apex.research_lab.runner", "apex.research_lab.triggers", "apex.research_lab.drift", "apex.research_lab.promotion", "apex.research_lab.reproducibility",
                     "apex.research_lab.shadow", "apex.ops.research_ops"}
BROKER_LIBS = {"alpaca", "alpaca_trade_api", "ib_insync", "ccxt", "robin_stocks", "tda", "schwab", "tradier", "binance", "coinbase"}
PAPER_BROKER_MODULE = "apex.execution.broker.alpaca_paper"


def _path_of(mod: str, root: Path = ROOT) -> Path | None:
    p = root / Path(*mod.split("."))
    if p.with_suffix(".py").exists():
        return p.with_suffix(".py")
    return p / "__init__.py" if (p / "__init__.py").exists() else None


@lru_cache(maxsize=None)
def _direct(mod: str, root: Path = ROOT) -> frozenset[str]:
    path = _path_of(mod, root)
    if path is None:
        return frozenset()
    out: set[str] = set()
    for n in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(n, ast.Import):
            out |= {a.name for a in n.names}
        elif isinstance(n, ast.ImportFrom) and n.module and n.level == 0:
            out.add(n.module)
            out |= {f"{n.module}.{a.name}" for a in n.names}
    return frozenset(out)


def closure(mod: str, root: Path = ROOT) -> set[str]:
    """Every first-party module reachable from `mod` through imports (and parent packages), plus third-party top-level names as their bare module name."""
    seen: set[str] = set()
    todo = [mod]
    while todo:
        m = todo.pop()
        if m in seen:
            continue
        seen.add(m)
        if not m.startswith("apex") or _path_of(m, root) is None:
            continue
        todo.extend(_direct(m, root))
        if "." in m:
            todo.append(m.rsplit(".", 1)[0])
    return seen


def modules_in(pkg: str, root: Path = ROOT) -> list[str]:
    return sorted(f"{pkg}.{p.stem}" for p in (root / Path(*pkg.split("."))).glob("*.py") if p.stem != "__init__")


def all_python(root: Path = ROOT, include_tests: bool = True) -> list[Path]:
    dirs = ["apex", "scripts"] + (["tests"] if include_tests else [])
    return sorted(p for d in dirs for p in (root / d).rglob("*.py") if "__pycache__" not in p.parts and ".venv" not in str(p))


# ====================================================================== architecture (section 39)
def research_cannot_reach_paper(root: Path = ROOT) -> list[str]:
    """Research modules must not be able to reach a paper executor; shadow cannot create ACTIVE_PAPER orders."""
    bad = []
    for mod in modules_in("apex.research_lab", root) + ["apex.ops.research_ops", "apex.ops.research_invariants", "apex.ops.worker_view"]:
        reached = closure(mod, root) & PAPER_EXECUTORS
        if reached:
            bad.append(f"{mod} can reach paper executor(s) {sorted(reached)}")
    return bad


def paper_cannot_reach_research(root: Path = ROOT) -> list[str]:
    """The paper engine may read the frozen manifest but must not depend on research execution / shadow code."""
    bad = []
    for mod in PAPER_STATE_MODULES:
        for d in _direct(mod, root):
            if d in RESEARCH_MUTATORS or d.startswith("apex.research_lab.shadow"):
                bad.append(f"{mod} imports research code {d}")
    return bad


def research_cannot_read_prospective(root: Path = ROOT) -> list[str]:
    """PROSPECTIVE_DATA != TRAINING_DATA: the research engine's own modules never reference the paper stores, evidence, or the prospective ledgers. (The drift monitor
    lives on the OPERATIONS side and only OBSERVES; it writes research events, never training data.)"""
    bad = []
    mods = [root / "apex" / "research_lab" / f"{m.rsplit('.', 1)[1]}.py" for m in modules_in("apex.research_lab", root)] + [root / "apex/ops/research_ops.py", root / "apex/ops/research_invariants.py"]
    for p in mods:
        if not p.exists():
            continue
        src = p.read_text(encoding="utf-8")
        for pat in ('"prospective"', "prospective/", "paper_dir", "evidence_dir", "drift_observations", "daily_performance.jsonl", "paper/stores"):
            if pat in src:
                bad.append(f"{p.relative_to(root)} references {pat!r}")
    return bad


#: Phase 12 ANALYSIS-only modules (apex.quant.target_weights, apex.quant.pipeline's PortfolioConstructor):
#: they may compute what an order would look like, but must never be able to reach code that actually submits one.
ORDER_SUBMISSION_MODULES = {"apex.intraday.entry_engine", "apex.intraday.exit_engine", "apex.ops.runtime", "apex.execution.broker.alpaca_paper"}
QUANT_ANALYSIS_MODULES = ("apex.quant.target_weights", "apex.quant.pipeline")


def quant_analysis_cannot_submit_orders(root: Path = ROOT) -> list[str]:
    """The Phase 12 target-weight / portfolio-constructor layer computes ANALYSIS-labeled adjustments only (Phase 12,
    section 12.2: 'This must coexist with the existing entry/exit engines... build an adapter first'). It must never be
    able to reach the modules that actually place a paper order."""
    bad = []
    for mod in QUANT_ANALYSIS_MODULES:
        reached = closure(mod, root) & ORDER_SUBMISSION_MODULES
        if reached:
            bad.append(f"{mod} depends on order-submission module(s) {sorted(reached)}")
    return bad


#: Phase 13's vectorized screen must stay a PRELIMINARY_RESEARCH tool: it may never reach model activation/promotion,
#: baseline registration, or order submission -- the only sanctioned path onward is a plain-data ExperimentDraft a
#: human turns into a real, pre-registered experiment (section 13.4: never "VectorBT result -> ACTIVE PAPER").
MODEL_ACTIVATION_MODULES = {"apex.research_lab.promotion", "apex.research_lab.lifecycle", "apex.ops.v1_baseline"} | ORDER_SUBMISSION_MODULES
VECTOR_RESEARCH_MODULES = ("apex.quant.vector_research",)


def vector_research_cannot_activate_models(root: Path = ROOT) -> list[str]:
    bad = []
    for mod in VECTOR_RESEARCH_MODULES:
        reached = closure(mod, root) & MODEL_ACTIVATION_MODULES
        if reached:
            bad.append(f"{mod} depends on model-activation/order-submission module(s) {sorted(reached)}")
    return bad


#: Phase 14's research factory may draft and (with a named human) preregister an experiment -- preregistering is not
#: activating -- but it must never itself be able to activate a model, register a baseline, or submit an order.
RESEARCH_FACTORY_MODULES = ("apex.quant.research_factory",)


def research_factory_cannot_activate_models(root: Path = ROOT) -> list[str]:
    bad = []
    for mod in RESEARCH_FACTORY_MODULES:
        reached = closure(mod, root) & MODEL_ACTIVATION_MODULES
        if reached:
            bad.append(f"{mod} depends on model-activation/order-submission module(s) {sorted(reached)}")
    return bad


#: Phase 15's AI Research Council is an analytical system: it may read (via ResearchTools, logged) and synthesize, but
#: it must never activate a model, register a baseline, or submit an order (section 15.10, "No AI Trade Authority").
RESEARCH_COUNCIL_MODULES = ("apex.quant.research_council",)


def research_council_cannot_activate_models_or_trade(root: Path = ROOT) -> list[str]:
    bad = []
    for mod in RESEARCH_COUNCIL_MODULES:
        reached = closure(mod, root) & MODEL_ACTIVATION_MODULES
        if reached:
            bad.append(f"{mod} depends on model-activation/order-submission module(s) {sorted(reached)}")
    return bad


#: Phase 16B/16D's research-case linker only ever holds and follows ids; like target_weights/vector_research/
#: research_factory it has no legitimate reason to reach model activation or order submission.
#: (apex.quant.api_server is NOT in this list: it legitimately needs broad READ access to governance/model-version
#: history for its /governance endpoint, which import-closure cannot distinguish from write access -- its isolation
#: is instead proven behaviorally, in tests/test_p16_api_server.py, by hashing every file under the deployment root
#: before and after every endpoint is hit and asserting nothing changed.)
RESEARCH_CASE_MODULES = ("apex.quant.research_case",)


def research_case_cannot_activate_models(root: Path = ROOT) -> list[str]:
    bad = []
    for mod in RESEARCH_CASE_MODULES:
        reached = closure(mod, root) & MODEL_ACTIVATION_MODULES
        if reached:
            bad.append(f"{mod} depends on model-activation/order-submission module(s) {sorted(reached)}")
    return bad


#: Phase 18's continuous-learning modules: trade-level observation, diagnosis, counterfactual analysis, pattern
#: detection, the learning-episode ledger, hypothesis generation and the kill-switch/halt layer. Every one of these
#: is purely offline research over already-recorded, already-completed trades -- none has any legitimate reason to
#: reach model activation or order submission, so the full MODEL_ACTIVATION_MODULES ban applies, same as
#: research_factory/research_case/vector_research above.
PHASE18_OFFLINE_MODULES = ("apex.quant.trade_learning", "apex.quant.trade_diagnosis", "apex.quant.counterfactuals", "apex.quant.trade_patterns",
                          "apex.quant.learning_memory", "apex.quant.adaptive_hypothesis", "apex.quant.learning_safety")


def phase18_offline_modules_cannot_activate_models(root: Path = ROOT) -> list[str]:
    bad = []
    for mod in PHASE18_OFFLINE_MODULES:
        reached = closure(mod, root) & MODEL_ACTIVATION_MODULES
        if reached:
            bad.append(f"{mod} depends on model-activation/order-submission module(s) {sorted(reached)}")
    return bad


#: apex.quant.strategy_candidate and apex.quant.shadow_adaptive are NOT in PHASE18_OFFLINE_MODULES: both legitimately
#: import apex.research_lab.lifecycle (ModelVersionRegistry, to create a RESEARCH-state ModelVersion, and to read a
#: shadow candidate's own lifecycle state) so the full MODEL_ACTIVATION_MODULES closure ban is the wrong tool here --
#: exactly the same situation documented above for apex.quant.integration. What must never be true is reaching actual
#: ORDER SUBMISSION, or apex.research_lab.promotion (the only module that can move a version to FROZEN_ACTIVE), which
#: this check verifies; tests/test_p18_strategy_candidate.py and tests/test_p18_shadow_adaptive.py additionally prove
#: by direct source inspection that neither module's import list names "promotion" at all.
PHASE18_LIFECYCLE_MODULES = ("apex.quant.strategy_candidate", "apex.quant.shadow_adaptive")


def phase18_lifecycle_modules_cannot_submit_orders_or_promote(root: Path = ROOT) -> list[str]:
    bad = []
    for mod in PHASE18_LIFECYCLE_MODULES:
        reached = closure(mod, root) & (ORDER_SUBMISSION_MODULES | {"apex.research_lab.promotion"})
        if reached:
            bad.append(f"{mod} depends on order-submission/promotion module(s) {sorted(reached)}")
    return bad


#: Phase 17's integration hook is wired INTO the live paper session (unlike the offline Phase 12-16 modules), so -- like
#: apex.quant.api_server -- it legitimately needs some broader read reach (apex.ops.incidents, which it reuses rather
#: than duplicating, itself reaches apex.research_lab.lifecycle for read purposes). The full MODEL_ACTIVATION_MODULES
#: closure ban is therefore the wrong tool here; what matters is that it can never reach actual ORDER SUBMISSION, which
#: this check verifies, and the definitive guarantee is the behavioral zero-behavior-change proof in
#: tests/test_p17_integration.py (identical real stores whether or not every integration is enabled).
INTEGRATION_MODULES = ("apex.quant.integration",)


def integration_cannot_submit_orders(root: Path = ROOT) -> list[str]:
    bad = []
    for mod in INTEGRATION_MODULES:
        reached = closure(mod, root) & ORDER_SUBMISSION_MODULES
        if reached:
            bad.append(f"{mod} depends on order-submission module(s) {sorted(reached)}")
    return bad


def base44_not_source_of_truth(root: Path = ROOT) -> list[str]:
    """Nothing on the paper state path may import a reporting destination: Base44 is written to, never read back into portfolio state."""
    bad = []
    for mod in PAPER_STATE_MODULES:
        reached = {m for m in closure(mod, root) if m in REPORTING_MODULES or m.split(".")[0] == "requests"}
        if reached:
            bad.append(f"{mod} depends on reporting/network module(s) {sorted(reached)}")
    return bad


def live_order_paths(root: Path = ROOT) -> list[str]:
    """Any construct that could send an order to a LIVE venue. The only sanctioned broker is the paper-locked Alpaca adapter."""
    bad: list[str] = []
    for p in all_python(root, include_tests=False):
        rel = p.relative_to(root)
        if rel.as_posix() == "apex/ops/static_audit.py":
            continue  # this file DEFINES the patterns it searches for
        src = p.read_text(encoding="utf-8")
        tree = ast.parse(src)
        imported = {a.name.split(".")[0] for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names} | {n.module.split(".")[0] for n in ast.walk(tree) if isinstance(n, ast.ImportFrom) and n.module and n.level == 0}
        for lib in sorted(imported & BROKER_LIBS):
            if not (lib == "alpaca" and rel.as_posix() == "apex/execution/broker/alpaca_paper.py"):
                bad.append(f"{rel}: imports brokerage library {lib}")
        for n in ast.walk(tree):
            if isinstance(n, ast.keyword) and n.arg == "paper" and not (isinstance(n.value, ast.Constant) and n.value.value is True):
                bad.append(f"{rel}:{n.value.lineno}: paper= is not the literal True")
            if isinstance(n, ast.Call) and getattr(n.func, "id", getattr(n.func, "attr", None)) == "TradingClient":
                paper_kw = {k.arg: k.value for k in n.keywords}.get("paper")
                if not (rel.as_posix() == "apex/execution/broker/alpaca_paper.py" and isinstance(paper_kw, ast.Constant) and paper_kw.value is True):
                    bad.append(f"{rel}:{n.lineno}: TradingClient constructed outside the paper-locked adapter")
        if re.search(r"(?<![\w-])api\.alpaca\.markets", src) and "paper-api" not in src.split("api.alpaca.markets")[0][-12:]:
            bad.append(f"{rel}: references the LIVE Alpaca trading host")
        if re.search(r"\bALPACA_(?:LIVE|BASE_URL|API_BASE)", src):
            bad.append(f"{rel}: has a configurable / live Alpaca endpoint switch")
    return bad


def order_submission_sites(root: Path = ROOT) -> list[str]:
    """Inventory (not violations): every place an order can be submitted to a broker. Expected: the paper adapter and its two callers."""
    out = []
    for p in all_python(root, include_tests=False):
        for i, line in enumerate(p.read_text(encoding="utf-8").splitlines(), 1):
            if re.search(r"\bsubmit_(?:market_)?order\s*\(|place_order\s*\(|\.orders\.create\b", line) and not line.lstrip().startswith("#"):
                out.append(f"{p.relative_to(root)}:{i}")
    return out


def intraday_stack_has_no_broker(root: Path = ROOT) -> list[str]:
    bad = []
    for mod in modules_in("apex.intraday", root) + modules_in("apex.ops", root) + modules_in("apex.research_lab", root):
        reached = {m for m in closure(mod, root) if m.startswith("apex.execution.broker") or m.split(".")[0] in BROKER_LIBS}
        if reached:
            bad.append(f"{mod} reaches brokerage code {sorted(reached)}")
    return bad


# ====================================================================== security (section 38)
SECRET_LITERAL = re.compile(r"(sk-[A-Za-z0-9]{16,}|xox[abp]-[A-Za-z0-9-]{10,}|AKIA[0-9A-Z]{12,}|ghp_[A-Za-z0-9]{20,}|-----BEGIN [A-Z ]*PRIVATE KEY-----|"
                            r"https?://[^\s\"']*[?&](?:token|api[_-]?key|secret|sig)=[A-Za-z0-9]{8,}|https?://[^/\s\"'@]+:[^/\s\"'@]+@)")
SECRET_ASSIGN = re.compile(r"""(?i)\b(api[_-]?key|secret[_-]?key|api[_-]?secret|token|password|webhook[_-]?url)\b\s*[:=]\s*["'][A-Za-z0-9/+_=-]{16,}["']""")
LIVE_URL_IN_TESTS = re.compile(r"https?://(?!localhost|127\.0\.0\.1|(?:[a-z0-9-]+\.)*example\.[a-z0-9.]+|[a-z0-9.-]+\.invalid|paper-api|hooks\.example)[a-z0-9.-]+\.[a-z]{2,}/")


def _is_audit_fixture(p: Path, root: Path) -> bool:
    """A TEST file may declare `# audit-fixture` in its first lines: it deliberately contains planted violations to prove the audits fire. Production code cannot."""
    return p.relative_to(root).parts[0] == "tests" and "audit-fixture" in "\n".join(p.read_text(encoding="utf-8").splitlines()[:3])


def hardcoded_secrets(root: Path = ROOT) -> list[str]:
    bad = []
    for p in all_python(root):
        if _is_audit_fixture(p, root):
            continue
        text = p.read_text(encoding="utf-8")
        for i, line in enumerate(text.splitlines(), 1):
            if "synthetic-secret" in line:
                continue  # an explicitly marked fixture used to test redaction
            if SECRET_LITERAL.search(line) or SECRET_ASSIGN.search(line):
                bad.append(f"{p.relative_to(root)}:{i}")
    return bad


def env_file_tracked(root: Path = ROOT) -> list[str]:
    try:
        out = subprocess.run(["git", "ls-files", ".env", "*.env", ".env.*"], cwd=root, capture_output=True, text=True, timeout=30).stdout.split()
    except (OSError, subprocess.SubprocessError):
        return ["git unavailable: cannot verify that .env files are untracked"]
    return [f"{f} is tracked by git" for f in out if f != ".env.example"]


def tests_pointing_at_live_services(root: Path = ROOT) -> list[str]:
    """A test must never hit a real service: URLs in tests must be local / example hosts or paper endpoints."""
    bad = []
    for p in (root / "tests").rglob("*.py"):
        if _is_audit_fixture(p, root):
            continue
        for i, line in enumerate(p.read_text(encoding="utf-8").splitlines(), 1):
            if LIVE_URL_IN_TESTS.search(line) and "pytest.mark" not in line:
                bad.append(f"{p.relative_to(root)}:{i}: {line.strip()[:90]}")
    return bad


def secret_env_reads(root: Path = ROOT) -> dict[str, list[str]]:
    """Inventory: where credentials are read from the environment (must only be env/config, never literals)."""
    out: dict[str, list[str]] = {}
    for p in all_python(root, include_tests=False):
        for i, line in enumerate(p.read_text(encoding="utf-8").splitlines(), 1):
            m = re.search(r"""(?:environ(?:\.get)?\s*[\[(]|getenv\s*\()\s*["']([A-Z0-9_]*(?:KEY|SECRET|TOKEN|PASSWORD|WEBHOOK)[A-Z0-9_]*)["']""", line)
            if m:
                out.setdefault(m.group(1), []).append(f"{p.relative_to(root)}:{i}")
    return out


def full_audit(root: Path = ROOT) -> dict[str, list[str]]:
    return {
        "research_cannot_reach_paper": research_cannot_reach_paper(root), "paper_cannot_reach_research": paper_cannot_reach_research(root),
        "base44_not_source_of_truth": base44_not_source_of_truth(root), "research_cannot_read_prospective": research_cannot_read_prospective(root), "live_order_paths": live_order_paths(root), "intraday_stack_has_no_broker": intraday_stack_has_no_broker(root),
        "hardcoded_secrets": hardcoded_secrets(root), "env_file_tracked": env_file_tracked(root), "tests_pointing_at_live_services": tests_pointing_at_live_services(root),
        "quant_analysis_cannot_submit_orders": quant_analysis_cannot_submit_orders(root), "vector_research_cannot_activate_models": vector_research_cannot_activate_models(root),
        "research_factory_cannot_activate_models": research_factory_cannot_activate_models(root),
        "research_council_cannot_activate_models_or_trade": research_council_cannot_activate_models_or_trade(root),
        "research_case_cannot_activate_models": research_case_cannot_activate_models(root),
        "integration_cannot_submit_orders": integration_cannot_submit_orders(root),
        "phase18_offline_modules_cannot_activate_models": phase18_offline_modules_cannot_activate_models(root),
        "phase18_lifecycle_modules_cannot_submit_orders_or_promote": phase18_lifecycle_modules_cannot_submit_orders_or_promote(root),
    }


def broker_adapters_are_paper_locked(root: Path = ROOT) -> list[str]:
    """Every class deriving from the `Broker` interface must be a *Paper* adapter with `is_paper=True` and no configurable live switch."""
    bad = []
    for p in all_python(root, include_tests=False):
        tree = ast.parse(p.read_text(encoding="utf-8"))
        for n in ast.walk(tree):
            if isinstance(n, ast.ClassDef) and any(getattr(b, "id", getattr(b, "attr", None)) == "Broker" for b in n.bases):
                if "Paper" not in n.name:
                    bad.append(f"{p.relative_to(root)}: broker adapter {n.name} is not a paper adapter")
                src = ast.get_source_segment(p.read_text(encoding="utf-8"), n) or ""
                if not re.search(r"is_paper\s*=\s*True", src):
                    bad.append(f"{p.relative_to(root)}: {n.name} does not hard-code is_paper=True")
    return bad


def live_order_submission_possible(root: Path = ROOT) -> bool:
    """LIVE_ORDER_SUBMISSION. False iff no live venue, live host, configurable paper flag, non-paper adapter, or brokerage import reachable from the paper stack exists."""
    return bool(live_order_paths(root) or intraday_stack_has_no_broker(root) or broker_adapters_are_paper_locked(root))
