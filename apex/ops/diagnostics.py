"""System diagnostics (Phase 9, sections 34-35): a clear PASS / FAIL / DEGRADED summary. Secrets are reported ONLY as
CONFIGURED / MISSING / INVALID -- never their values, and never a URL that could contain one.
"""

from __future__ import annotations

import importlib
import sys
from dataclasses import dataclass
from pathlib import Path

from apex.ops.audit import OperationalAuditLog
from apex.ops.context import SYSTEM_VERSION, OpsContext
from apex.ops.manifest_check import verify_active_manifest
from apex.ops.secrets import CONFIGURED, INVALID, MISSING, redact, secret_status
from apex.ops.session import SessionCorrupt, SessionStore, read_current_pointer
from apex.research_lab.common import IntegrityError

PASS, FAIL, DEGRADED = "PASS", "FAIL", "DEGRADED"
REQUIRED_MODULES = ("pandas", "numpy", "scipy", "sklearn", "hmmlearn", "requests", "dotenv")
OPTIONAL_MODULES = ("yfinance",)


@dataclass(frozen=True)
class Check:
    name: str
    status: str
    detail: str = ""


def _writable(path: Path) -> tuple[bool, str]:
    try:
        path.mkdir(parents=True, exist_ok=True)
        p = path / ".diag_probe"
        p.write_text("x")
        p.unlink()
        return True, "read/write ok"
    except OSError as exc:
        return False, f"not writable ({type(exc).__name__})"


def _is_url(v: str) -> bool:
    return v.startswith(("http://", "https://")) and len(v) > 12


def run_diagnostics(ops: OpsContext, strategy_id: str = "APEX-V1") -> dict:
    checks: list[Check] = []
    add = lambda n, s, d="": checks.append(Check(n, s, d))  # noqa: E731

    ok = sys.version_info >= (3, 10)
    add("python_environment", PASS if ok else FAIL, f"Python {sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}")
    for m in REQUIRED_MODULES:
        try:
            importlib.import_module(m)
            add(f"dependency:{m}", PASS)
        except Exception as exc:
            add(f"dependency:{m}", FAIL, f"import failed ({type(exc).__name__})")
    for m in OPTIONAL_MODULES:
        try:
            importlib.import_module(m)
            add(f"dependency:{m}", PASS)
        except Exception:
            add(f"dependency:{m}", DEGRADED, "not importable (only needed for the yfinance data provider)")

    for label, path in (("filesystem:root", ops.root), ("research_root", ops.gov.root), ("portfolio_storage", ops.paper_dir)):
        w, d = _writable(path)
        add(label, PASS if w else FAIL, d)

    try:
        ptr = read_current_pointer(ops.paper_dir)
        if ptr:
            st = SessionStore(ops.paper_dir, ptr).read_state()
            add("paper_session_state", PASS, f"session {ptr} is {st['state'] if st else 'stateless'}")
        else:
            add("paper_session_state", PASS, "no session yet")
    except SessionCorrupt as exc:
        add("paper_session_state", FAIL, str(exc)[:160])

    res = verify_active_manifest(ops, strategy_id)
    if res.ok:
        add("active_manifest", PASS, f"{res.manifest.strategy_version if res.manifest else ''} / {res.manifest.model_version if res.manifest else ''}")
    elif any(n == "manifest_present" and not ok_ for n, ok_, _ in res.checks):
        add("active_manifest", DEGRADED, "no baseline registered yet (paper trading cannot start until `governance register-baseline`)")
    else:
        add("active_manifest", FAIL, "; ".join(res.failures)[:300])
    if res.manifest is not None:
        add("model_artifacts", PASS if ops.gov.artifacts.verify_any(res.manifest.artifact_hash) else FAIL, "active artifact verifies" if ops.gov.artifacts.verify_any(res.manifest.artifact_hash) else "active artifact missing/corrupt")
        try:
            ops.configs.get(res.manifest.configuration_version)
            add("configuration", PASS, f"{res.manifest.configuration_version} verified")
        except Exception as exc:
            add("configuration", FAIL, f"{type(exc).__name__}")
    else:
        try:
            n = len(ops.configs.all())
            add("configuration", PASS, f"{n} version(s) registered, hashes verified")
        except IntegrityError as exc:
            add("configuration", FAIL, str(exc)[:160])
    try:
        ops.audit.verify_chain()
        add("audit_log_integrity", PASS)
    except IntegrityError as exc:
        add("audit_log_integrity", FAIL, str(exc)[:160])
    try:
        ops.gov.manifests.verify_chain()
        add("activation_log_integrity", PASS)
    except IntegrityError as exc:
        add("activation_log_integrity", FAIL, str(exc)[:160])

    add("data_provider_configuration", PASS, "yfinance (no credentials required)")
    for name, validator in (("BASE44_WEBHOOK_API_KEY", None), ("BASE44_WEBHOOK_URL", _is_url), ("BASE44_PERFORMANCE_WEBHOOK_URL", _is_url), ("BASE44_RESEARCH_WEBHOOK_URL", _is_url)):
        secret_state = secret_status(name, ops.env, validator)
        add(f"base44:{name}", PASS if secret_state == CONFIGURED else (DEGRADED if secret_state == MISSING else FAIL), secret_state)
    rs = ops.repo_state_provider()
    add("repository_state", PASS if rs.working_tree_clean else DEGRADED, f"commit {rs.git_commit[:12]}, working tree {'clean' if rs.working_tree_clean else 'DIRTY (activation is blocked)'}")

    overall = FAIL if any(c.status == FAIL for c in checks) else (DEGRADED if any(c.status == DEGRADED for c in checks) else PASS)
    out = {"system_version": SYSTEM_VERSION, "overall": overall, "checks": [c.__dict__ for c in checks]}
    return redact(out, ops.env)


def render_diagnostics_text(d: dict) -> str:
    lines = [f"APEX DIAGNOSTICS — {d['overall']}  ({d['system_version']})"]
    lines += [f"  [{c['status']:<8}] {c['name']:<34} {c['detail']}" for c in d["checks"]]
    return "\n".join(lines)


_ = (OperationalAuditLog, INVALID)
