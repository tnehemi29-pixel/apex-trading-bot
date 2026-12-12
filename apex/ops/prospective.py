"""Prospective paper deployment (Phase 11): the deployment home, its preflight, and the service that keeps prospective evidence clean.

WHAT MAKES DATA "PROSPECTIVE". A session is PROSPECTIVE_PAPER only if ALL of these hold, checked before it starts and recorded in its manifest:
  * the home holds a `deployment.json` (a hash-verified, immutable record of exactly which release, model, configuration and artifact were deployed and who approved);
  * the data provider is the REAL provider named in that record -- a simulated / replayed feed is refused, so synthetic or historical data cannot be labeled prospective;
  * the trading date is on or after the deployment's first eligible session and (unless a test overrides the guard) is TODAY on the wall clock -- no back-dated session;
  * the running code is the deployed release (same commit, clean tree) and the active manifest is the deployed one or a recorded, approved successor;
  * no CRITICAL incident is open and multi-day continuity holds.
PROSPECTIVE_DATA is neither TRAINING_DATA nor MODEL_SELECTION_DATA: from the first eligible date onward an OOS-style lock covers the universe, so a preregistered
experiment that would fit or select on that window is refused by the research registry itself; the formal sample lock is recorded at the first meaningful sample.
"""

from __future__ import annotations

import json
import os
import shutil
import tempfile
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable

import pandas as pd

from apex.ops import static_audit as SA
from apex.ops.audit import AuditEventType
from apex.ops.context import SYSTEM_VERSION, OpsContext
from apex.ops.diagnostics import run_diagnostics
from apex.ops.evidence import evidence_dir, finalize_package
from apex.ops.incidents import AlertManager, IncidentClass, IncidentLog, IssueType, Severity
from apex.ops.manifest_check import verify_active_manifest
from apex.ops.secrets import CONFIGURED, INVALID, secret_status
from apex.ops.startup import GateCheck
from apex.ops.timeutil import MARKET_TZ, session_bounds
from apex.research_lab.common import GovernanceError, IntegrityError, JsonlStore, canonical_json, hash_of, sha256_hex, to_plain
from apex.research_lab.spec import PeriodSpec

ROOT = Path(__file__).resolve().parents[2]
PERIOD = "PROSPECTIVE_PAPER"
LOCK_END = "2099-12-31"
MILESTONES = (1, 5, 10, 20, 30, 50)
SAMPLE_LOCK_AT_SESSIONS = 5  # "the first meaningful prospective sample": a working week of completed sessions
NON_REAL_PROVIDERS = ("simulated", "replay", "rehearsal", "synthetic")


class DeploymentBlocked(GovernanceError):
    def __init__(self, report: "PreflightReport") -> None:
        self.report = report
        super().__init__("DEPLOYMENT_BLOCKED: " + ", ".join(c.code for c in report.critical_failures))


# ====================================================================== the deployment record
@dataclass(frozen=True)
class ProspectiveDeployment:
    deployment_id: str
    created_at: str
    release_version: str
    release_hash: str
    git_commit: str
    working_tree_clean: bool
    strategy_id: str
    strategy_version: str
    model_version: str
    feature_set_version: str
    config_version: str
    config_hash: str
    artifact_hash: str
    active_manifest_hash: str
    approver_name: str
    approval_reason: str
    activation_timestamp: str
    data_provider: str
    bar_frequency: str
    universe: tuple[str, ...]
    benchmark_tickers: tuple[str, ...]
    first_eligible_session_date: str
    realtime_guard: bool = True
    drift_reference_hash: str | None = None
    preflight_pre_hash: str = ""
    preflight_post_hash: str = ""
    period_type: str = PERIOD
    schema: int = 1
    deployment_hash: str = ""

    def compute_hash(self) -> str:
        return hash_of({k: v for k, v in asdict(self).items() if k != "deployment_hash"})


def prospective_dir(ops: OpsContext) -> Path:
    return ops.root / "prospective"


def deployment_path(ops: OpsContext) -> Path:
    return prospective_dir(ops) / "deployment.json"


def load_deployment(ops: OpsContext) -> ProspectiveDeployment | None:
    p = deployment_path(ops)
    if not p.exists():
        return None
    d = json.loads(p.read_text())
    d["universe"], d["benchmark_tickers"] = tuple(d["universe"]), tuple(d["benchmark_tickers"])
    dep = ProspectiveDeployment(**d)
    if dep.compute_hash() != dep.deployment_hash:
        raise IntegrityError("deployment.json was modified (hash mismatch): the deployment record is immutable")
    return dep


_AUDIT_MEMO: dict[tuple, dict] = {}


def _cached_audit(root: Path) -> dict:
    """The static audit reads the whole tree; within one process (the source cannot change under a running process's release check) it is computed once per root."""
    key = (str(root), id(SA.full_audit), id(SA.live_order_paths))
    if key not in _AUDIT_MEMO:
        _AUDIT_MEMO[key] = SA.full_audit(root)
    return _AUDIT_MEMO[key]


# ====================================================================== preflight
@dataclass(frozen=True)
class PreflightCheck:
    name: str
    ok: bool
    severity: str  # CRITICAL (blocks) | WARNING (recorded, does not block)
    code: str
    detail: str = ""


@dataclass
class PreflightReport:
    phase: str  # PRE (before the baseline is registered) | POST (after)
    at: str
    release_version: str
    checks: list[PreflightCheck] = field(default_factory=list)

    @property
    def critical_failures(self) -> list[PreflightCheck]:
        return [c for c in self.checks if not c.ok and c.severity == "CRITICAL"]

    @property
    def status(self) -> str:
        return "READY" if not self.critical_failures else "NOT_READY"

    def as_dict(self) -> dict:
        body = {"phase": self.phase, "at": self.at, "release_version": self.release_version, "status": self.status,
                "checks": [asdict(c) for c in self.checks]}
        return {**body, "report_hash": hash_of(body)}


def save_preflight(ops: OpsContext, rep: PreflightReport) -> Path:
    """Every preflight is recorded immutably (never overwritten): the complete result, hashed."""
    d = prospective_dir(ops) / "preflight"
    d.mkdir(parents=True, exist_ok=True)
    doc = rep.as_dict()
    p = d / f"{pd.Timestamp(rep.at).strftime('%Y%m%dT%H%M%S')}-{rep.phase}-{doc['report_hash'][:8]}.json"
    if not p.exists():
        p.write_text(canonical_json(doc), encoding="utf-8")
    ops.audit.record(AuditEventType.DEPLOYMENT, "preflight", SYSTEM_VERSION, {"phase": rep.phase, "release_version": rep.release_version},
                     {"status": rep.status, "failed": [c.code for c in rep.critical_failures], "report_hash": doc["report_hash"]}, "INFO" if rep.status == "READY" else "ERROR")
    return p


def yfinance_probe() -> tuple[bool, str]:
    """The real provider must answer with a recent daily SPY bar (the market may be closed: a bar from the last few days is fine)."""
    try:
        from apex.data.providers.yfinance_provider import YFinanceProvider
        end = pd.Timestamp.now(tz="UTC").tz_localize(None).normalize() + pd.Timedelta(days=1)
        df = YFinanceProvider().get_ohlcv("SPY", (end - pd.Timedelta(days=14)).strftime("%Y-%m-%d"), end.strftime("%Y-%m-%d"), "1d")
        if df is None or df.empty:
            return False, "yfinance returned no daily bars for SPY"
        age = (end - pd.Timestamp(df.index[-1]).tz_localize(None)).days
        return (age <= 6), f"latest SPY daily bar {pd.Timestamp(df.index[-1]).date()} ({age} day(s) old)" + ("" if age <= 6 else "; too stale")
    except Exception as exc:  # noqa: BLE001
        return False, f"{type(exc).__name__}: {str(exc)[:120]}"


def _release_checks(ops: OpsContext, release_version: str, root: Path, phase: str) -> list[PreflightCheck]:
    from apex.ops import release as REL
    out: list[PreflightCheck] = []

    def add(name: str, ok: bool, code: str, detail: str = "", sev: str = "CRITICAL") -> None:
        out.append(PreflightCheck(name, bool(ok), sev, "OK" if ok else code, "" if ok else detail))
    path = REL.release_path(ops.root, release_version)
    rm = None
    try:
        rm = REL.load_release(path)
        add("release_manifest", True, "")
    except (IntegrityError, FileNotFoundError, KeyError, TypeError) as exc:
        add("release_manifest", False, "RELEASE_MANIFEST_INVALID", f"{release_version}: {type(exc).__name__} ({path})")
    rs = ops.repo_state_provider()
    add("release_commit", rm is not None and rs.git_commit == rm.git_commit, "RELEASE_COMMIT_MISMATCH",
        f"HEAD {rs.git_commit[:12]} != release {rm.git_commit[:12] if rm else '?'}")
    add("working_tree_clean", rs.working_tree_clean, "WORKING_TREE_DIRTY", f"{rs.dirty_file_count} changed file(s) (uncommitted hash {rs.uncommitted_file_hash[:12]})")
    if rm is None:
        return out
    tr = REL.load_test_report(ops.root)
    checks = {n: (ok, d) for n, ok, d in REL.check_release_integrity(ops, rm, tr, root)}
    for n in ("release_hash", "engine_fingerprints", "schema_versions", "tests_ran_on_this_commit", "tests_passed", "test_report_bound_to_release"):
        add(f"release.{n}", checks[n][0], f"RELEASE_{n.upper()}", checks[n][1])
    # portable identity: the V1 artifact / configuration this code would register must be the ones the release recorded
    try:
        from apex.ops.v1_baseline import build_v1_frozen_definition, v1_config_sections
        from apex.ops.config_registry import ConfigRegistry
        definition = build_v1_frozen_definition(root)
        art = sha256_hex(canonical_json({"kind": "CONFIG", "config": dict(definition)}))
        add("v1_artifact_hash", art == rm.artifact_hash, "V1_ARTIFACT_HASH_MISMATCH", f"computed {art[:12]} != release {rm.artifact_hash[:12]}")
        tmp = Path(tempfile.mkdtemp(prefix="apex-cfg-"))
        try:
            cfg = ConfigRegistry(tmp / "c.jsonl", ops.clock).register(rm.config_version, v1_config_sections(definition), "preflight recomputation")
            add("configuration_hash", cfg.config_hash == rm.config_hash, "CONFIG_HASH_MISMATCH", f"computed {cfg.config_hash[:12]} != release {rm.config_hash[:12]}")
        finally:
            shutil.rmtree(tmp, ignore_errors=True)
    except Exception as exc:  # noqa: BLE001
        add("v1_artifact_hash", False, "V1_DEFINITION_UNBUILDABLE", f"{type(exc).__name__}: {exc}"[:160])
    if phase == "POST":
        ver = verify_active_manifest(ops, "APEX-V1")
        add("active_manifest_valid", ver.ok, "ACTIVE_MANIFEST_INVALID", "; ".join(ver.failures[:2]))
        m = ver.manifest
        add("active_manifest_is_the_release", ver.ok and m is not None and (m.model_version, m.artifact_hash, m.configuration_version) == (rm.model_version, rm.artifact_hash, rm.config_version),
            "ACTIVE_MANIFEST_NOT_THE_RELEASE", "the active manifest does not match the release candidate")
        active = ops.gov.versions.active_version("APEX-V1")
        add("frozen_active_is_v1", active is not None and active.model_version == "apex-v1-ensemble", "FROZEN_ACTIVE_NOT_V1", f"FROZEN_ACTIVE = {active.model_version if active else None}")
    return out


def run_preflight(ops: OpsContext, release_version: str, phase: str = "PRE", root: Path = ROOT, data_probe: Callable[[], tuple[bool, str]] = yfinance_probe,
                  startup_gate: Callable[[], Any] | None = None) -> PreflightReport:
    """Twelve preflight items (release commit, clean tree, release manifest, active manifest, V1 artifact hash, configuration hash, research root, paper storage,
    data provider, Base44 configuration, no live brokerage path, complete diagnostics) plus, after registration, the startup safety gate."""
    rep = PreflightReport(phase, pd.Timestamp(ops.clock()).isoformat(), release_version)
    rep.checks += _release_checks(ops, release_version, root, phase)

    def add(name: str, ok: bool, code: str, detail: str = "", sev: str = "CRITICAL") -> None:
        rep.checks.append(PreflightCheck(name, bool(ok), sev, "OK" if ok else code, "" if ok else detail))
    # research root
    probs: list[str] = []
    try:
        ops.gov.root.mkdir(parents=True, exist_ok=True)
        t = ops.gov.root / ".preflight_probe"
        t.write_text("ok")
        t.unlink()
        ops.gov.manifests.verify_chain()
    except (OSError, IntegrityError) as exc:
        probs.append(f"{type(exc).__name__}")
    add("research_root", not probs, "RESEARCH_ROOT_UNUSABLE", "; ".join(probs))
    # paper storage
    probs = []
    try:
        ops.paper_dir.mkdir(parents=True, exist_ok=True)
        t = ops.paper_dir / ".preflight_probe"
        t.write_text("ok")
        t.unlink()
        if shutil.disk_usage(ops.paper_dir).free < 200 * 1024 * 1024:
            probs.append("less than 200 MB free")
        sessions = ops.paper_dir / "sessions"
        if phase == "PRE" and sessions.exists() and any(sessions.iterdir()):
            probs.append("the paper directory already holds sessions: a prospective deployment starts from an EMPTY paper portfolio")
    except OSError as exc:
        probs.append(f"{type(exc).__name__}")
    add("paper_storage", not probs, "PAPER_STORAGE_UNUSABLE", "; ".join(probs))
    ok, why = data_probe()
    add("data_provider", ok, "DATA_PROVIDER_UNAVAILABLE", why)
    # Base44: configured / missing is REPORTED; an outage never blocks (jobs queue)
    b44 = {n: (secret_status(n, ops.env, (lambda v: v.startswith(("http://", "https://")) and len(v) > 12) if n.endswith("URL") else None))
           for n in ("BASE44_PERFORMANCE_WEBHOOK_URL", "BASE44_RESEARCH_WEBHOOK_URL", "BASE44_WEBHOOK_API_KEY")}
    add("base44_configuration", all(v == CONFIGURED for v in b44.values()), "BASE44_NOT_FULLY_CONFIGURED", ", ".join(f"{k}={v}" for k, v in b44.items()) + " (jobs will queue until configured)", sev="WARNING")
    if any(v == INVALID for v in b44.values()):
        add("base44_configuration_valid", False, "BASE44_CONFIGURATION_INVALID", "an endpoint is set but is not a URL", sev="WARNING")
    # no live brokerage path
    audit = _cached_audit(root)
    bad = {k: v[:2] for k, v in audit.items() if v}
    add("no_live_brokerage_path", not SA.live_order_submission_possible(root) and not bad, "LIVE_BROKERAGE_PATH_OR_AUDIT_FAILURE", str(bad)[:200] or "live order path present")
    d = run_diagnostics(ops)
    failing = [c["name"] for c in d["checks"] if c["status"] == "FAIL"]
    add("diagnostics", d["overall"] != "FAIL", "DIAGNOSTICS_FAILED", f"failing: {failing}")
    if phase == "PRE":
        add("diagnostics_manifest_pending", True, "", "")
    if startup_gate is not None:
        g = startup_gate()
        add("startup_safety_gate", g.status == "READY", "STARTUP_GATE_BLOCKED", ", ".join(g.reason_codes))
        for w in g.warnings:
            rep.checks.append(PreflightCheck("startup_gate_note", True, "WARNING", "OK", w[:200]))
    return rep


# ====================================================================== initialization
def _first_eligible_date(now: pd.Timestamp) -> str:
    d = now.tz_convert(MARKET_TZ).normalize().tz_localize(None)
    for _ in range(14):
        b = session_bounds(str(d.date()))
        if b is not None and b[1] > now:
            return str(d.date())
        d += pd.Timedelta(days=1)
    raise GovernanceError("no trading session found in the next two weeks")


def init_deployment(ops: OpsContext, approver: str, reason: str, release_version: str, root: Path = ROOT, data_probe: Callable[[], tuple[bool, str]] = yfinance_probe,
                    startup_gate: Callable[[], Any] | None = None, reference_builder: Callable[[dict, str], dict | None] | None = None, data_provider: str = "yfinance",
                    bar_frequency: str = "5m", benchmark_tickers: tuple[str, ...] = ("SPY",), realtime_guard: bool = True) -> ProspectiveDeployment:
    """Initialize THE deployment home: preflight -> register the frozen V1 baseline -> post-registration preflight -> immutable deployment record -> research boundary.
    Nothing here creates a research candidate or changes V1. Idempotent for the same release; a different release is refused."""
    from apex.ops import release as REL
    from apex.ops.v1_baseline import register_v1_baseline
    existing = load_deployment(ops)
    if existing is not None:
        if existing.release_version != release_version:
            raise GovernanceError(f"this home is already deployed for {existing.release_version}; a different release needs a new deployment home")
        return existing
    if not approver.strip() or not reason.strip():
        raise GovernanceError("deployment needs a named approver and a reason (approval metadata is recorded)")
    pre = run_preflight(ops, release_version, "PRE", root, data_probe)
    pre_path = save_preflight(ops, pre)
    if pre.status != "READY":
        raise DeploymentBlocked(pre)
    reg = register_v1_baseline(ops.gov, ops.configs, approver, reason, root)
    post = run_preflight(ops, release_version, "POST", root, data_probe, startup_gate)
    post_path = save_preflight(ops, post)
    if post.status != "READY":
        raise DeploymentBlocked(post)
    m = ops.gov.manifests.load_active("APEX-V1")
    rm = REL.load_release(REL.release_path(ops.root, release_version))
    rs = ops.repo_state_provider()
    definition = json.loads(ops.gov.artifacts.path_for(m.artifact_hash).read_text())["config"]
    universe = tuple(definition["strategy"]["universe"])
    now = pd.Timestamp(ops.clock())
    ref_hash = None
    if reference_builder is not None:
        try:
            ref = reference_builder(definition, _first_eligible_date(now))
            if ref is not None:
                from apex.ops.drift_monitor import save_reference
                save_reference(ops, ref)
                ref_hash = ref["reference_hash"]
        except Exception as exc:  # noqa: BLE001 -- a reference that cannot be frozen is recorded, not fatal: drift stays UNAVAILABLE and the incident is visible
            IncidentLog(ops).open("drift_reference", IncidentClass.RESEARCH, IssueType.OPERATIONAL_ISSUE, Severity.WARNING,
                                  f"the frozen drift reference could not be built at deployment ({type(exc).__name__}); drift monitoring is UNAVAILABLE until it is", session_id=None,
                                  dedupe_key="drift-reference-unbuilt")
    dep = ProspectiveDeployment(
        deployment_id="DEP-" + hash_of([str(ops.root.resolve()), now.isoformat(), release_version])[:12], created_at=now.isoformat(), release_version=release_version,
        release_hash=rm.release_hash, git_commit=rs.git_commit, working_tree_clean=rs.working_tree_clean, strategy_id=m.strategy_id, strategy_version=m.strategy_version,
        model_version=m.model_version, feature_set_version=m.feature_set_version, config_version=m.configuration_version, config_hash=ops.configs.get(m.configuration_version).config_hash,
        artifact_hash=m.artifact_hash, active_manifest_hash=m.manifest_hash(), approver_name=approver, approval_reason=reason, activation_timestamp=m.activated_at,
        data_provider=data_provider, bar_frequency=bar_frequency, universe=universe, benchmark_tickers=tuple(benchmark_tickers), first_eligible_session_date=_first_eligible_date(now),
        realtime_guard=realtime_guard, drift_reference_hash=ref_hash, preflight_pre_hash=pre.as_dict()["report_hash"], preflight_post_hash=post.as_dict()["report_hash"])
    dep = ProspectiveDeployment(**{**asdict(dep), "universe": dep.universe, "benchmark_tickers": dep.benchmark_tickers, "deployment_hash": dep.compute_hash()})
    deployment_path(ops).parent.mkdir(parents=True, exist_ok=True)
    tmp = deployment_path(ops).with_suffix(".tmp")
    tmp.write_text(canonical_json(asdict(dep)), encoding="utf-8")
    os.replace(tmp, deployment_path(ops))
    lock_prospective_boundary(ops, dep)
    ops.audit.record(AuditEventType.DEPLOYMENT, "deployment", SYSTEM_VERSION, {"deployment_id": dep.deployment_id, "release_version": release_version},
                     {"approver": approver, "model_version": dep.model_version, "first_eligible_session_date": dep.first_eligible_session_date, "pre": str(pre_path.name), "post": str(post_path.name),
                      "baseline_already_registered": reg.already_registered})
    return dep


# ====================================================================== research boundary (sections 4, 5, 26)
def lock_prospective_boundary(ops: OpsContext, dep: ProspectiveDeployment) -> str:
    """PROSPECTIVE_DATA != TRAINING_DATA != MODEL_SELECTION_DATA. From the first eligible date on, the universe's data is OOS-locked in the research registry, so
    any preregistered experiment whose research / validation window overlaps it is refused by the registry itself."""
    lid = ops.gov.oos_locks.lock(PeriodSpec(dep.first_eligible_session_date, LOCK_END), list(dep.universe), dep.approver_name,
                                 "PROSPECTIVE_DATA is not training data and not model-selection data (Phase 11 research boundary)")
    JsonlStore(ops.gov.root / "prospective_lock.jsonl").append({"event": "PROSPECTIVE_BOUNDARY", "PROSPECTIVE_LOCKED": True, "from": dep.first_eligible_session_date, "lock_id": lid,
                                                                 "deployment_id": dep.deployment_id, "at": pd.Timestamp(ops.clock()).isoformat()})
    return lid


def prospective_locked(ops: OpsContext) -> bool:
    return any(r.get("PROSPECTIVE_LOCKED") for r in JsonlStore(ops.gov.root / "prospective_lock.jsonl").read_all())


def lock_prospective_sample(ops: OpsContext, sessions: list[str], through_date: str) -> dict:
    """The formal lock of the first meaningful sample: recorded in research provenance with the hash of the finalized evidence it covers. Idempotent."""
    store = JsonlStore(ops.gov.root / "prospective_lock.jsonl")
    if any(r.get("event") == "PROSPECTIVE_SAMPLE_LOCKED" for r in store.read_all()):
        return next(r for r in store.read_all() if r.get("event") == "PROSPECTIVE_SAMPLE_LOCKED")
    fin = [r for r in JsonlStore(prospective_dir(ops) / "finalized.jsonl").read_all() if r["session_id"] in sessions]
    rec = {"event": "PROSPECTIVE_SAMPLE_LOCKED", "PROSPECTIVE_LOCKED": True, "through_date": through_date, "sessions": sorted(sessions), "evidence_root_hash": hash_of([r["package_hash"] for r in fin]),
           "rule": "the locked sample must not be used for active-model optimization; any strategy change goes through preregistration, validation, untouched evaluation, shadow, and explicit approval",
           "at": pd.Timestamp(ops.clock()).isoformat()}
    store.append(rec)
    ops.audit.record(AuditEventType.DEPLOYMENT, "prospective_lock", SYSTEM_VERSION, {"through_date": through_date}, {"sessions": len(sessions), "evidence_root_hash": rec["evidence_root_hash"]})
    return rec


# ====================================================================== the service
DQ_CATEGORIES = {"missing_bars": ("MISSING_BARS", "BACKFILL_FAILED"), "duplicate_bars": ("DUPLICATE_BAR",), "out_of_order_bars": ("OUT_OF_ORDER",), "stale_data": ("STALE",),
                 "unexpected_timestamps": ("TIME_INTEGRITY",), "provider_failures": ("CONNECTION_LOST", "TIMEOUT", "EMPTY_RESPONSE", "MALFORMED"), "backfill_events": ("BACKFILL",)}


def session_observations(ops: OpsContext, session_id: str) -> list[dict]:
    """The closing observation per asset, read back from the session's own journal: signal, confidence, forecast vol, regime, last validated price and bar volume."""
    from apex.ops.session import SessionStore
    from apex.ops.state_codec import decode
    last: dict[str, dict] = {}
    for rec in SessionStore(ops.paper_dir, session_id).journal():
        if rec.get("kind") != "CYCLE_BEGIN":
            continue
        inp = decode(rec["inputs"])
        for o in inp["observations"]:
            last.setdefault(o.ticker, {})
            last[o.ticker].update(ticker=o.ticker, signal=o.signal, confidence=o.confidence, forecast_vol=o.forecast_vol, regime=o.regime, observed_at=str(o.evaluation_timestamp))
        for tk, sl in inp["market_data"].items():
            if getattr(sl, "bar", None) is not None:
                last.setdefault(tk, {"ticker": tk})
                last[tk].update(close=float(sl.bar.close), bar_volume=float(sl.bar.volume))
    return [v for v in last.values() if "signal" in v or "close" in v]


class ProspectiveService:
    """Attached to a `PaperSystem`. Everything it adds is OBSERVATION and RECORD-KEEPING: it never changes a signal, size, limit or model, and it cannot place an order."""

    def __init__(self, ops: OpsContext, deployment: ProspectiveDeployment | None = None, realtime: bool | None = None, root: Path = ROOT,
                 notifier: Callable[[dict], None] | None = None, drift: Any = None) -> None:
        from apex.ops.drift_monitor import DriftMonitor
        self.ops = ops
        dep = deployment or load_deployment(ops)
        if dep is None:
            raise GovernanceError("not a prospective deployment home (no prospective/deployment.json): run `apex-paper deploy` first")
        self.deployment: ProspectiveDeployment = dep
        self.realtime = self.deployment.realtime_guard if realtime is None else realtime  # a test may relax the wall-clock guard; the CLI never does
        self.root = root
        self.incidents = IncidentLog(ops)
        self.alerts = AlertManager(ops, self.incidents, notifier=notifier)
        self.drift = drift or DriftMonitor(ops)
        self._safety: tuple[bool, str] | None = None
        self._pdir = prospective_dir(ops)

    # ------------------------------------------------------------------ configuration
    def runtime_overrides(self) -> dict:
        d = self.deployment
        return {"period_type": PERIOD, "release_version": d.release_version, "deployment_id": d.deployment_id, "data_provider": d.data_provider, "bar_frequency": d.bar_frequency}

    def runtime_overrides_for_config(self) -> dict:
        return {k: v for k, v in self.runtime_overrides().items() if k in ("period_type", "release_version", "deployment_id")}

    # ------------------------------------------------------------------ start guards (become gate checks)
    def paper_only_safety(self) -> tuple[bool, str]:
        if self._safety is None:
            bad = SA.live_order_paths(self.root) + SA.intraday_stack_has_no_broker(self.root) + SA.broker_adapters_are_paper_locked(self.root)
            self._safety = (not bad, "; ".join(bad[:2]) or "no live order path exists")
        return self._safety

    def gate_checks(self, plan_date: str, now: pd.Timestamp, provider_name: str) -> list[GateCheck]:
        from apex.ops import continuity
        d = self.deployment
        out: list[GateCheck] = []

        def add(name: str, ok: bool, code: str, detail: str = "") -> None:
            out.append(GateCheck(name, bool(ok), "OK" if ok else code, "" if ok else detail))
        rs = self.ops.repo_state_provider()
        add("Release Integrity", rs.git_commit == d.git_commit and rs.working_tree_clean, "RELEASE_INTEGRITY",
            f"running commit {rs.git_commit[:12]} (clean={rs.working_tree_clean}) is not the deployed release {d.release_version} @ {d.git_commit[:12]}")
        ok, why = self.paper_only_safety()
        add("Paper-Only Safety", ok, "PAPER_ONLY_SAFETY_FAILURE", why)
        probs = []
        if provider_name in NON_REAL_PROVIDERS or provider_name != d.data_provider:
            probs.append(f"data provider {provider_name!r} is not the deployed real provider {d.data_provider!r}: simulated / replayed data can never be prospective")
        if plan_date < d.first_eligible_session_date:
            probs.append(f"{plan_date} is before the first eligible prospective session {d.first_eligible_session_date}")
        if self.realtime:
            today = now.tz_convert(MARKET_TZ).strftime("%Y-%m-%d")
            if plan_date != today:
                probs.append(f"{plan_date} is not today ({today}): a prospective session is observed as it happens, never back-dated or replayed")
        add("Prospective Guard", not probs, "PROSPECTIVE_GUARD", "; ".join(probs))
        blocking = self.incidents.blocking()
        add("Incident Gate", not blocking, "OPEN_CRITICAL_INCIDENT", "unresolved CRITICAL incident(s): " + ", ".join(i.incident_id for i in blocking) + " (resolve with `apex-paper incident resolve`)")
        c = continuity.validate_continuity(self.ops)
        add("Continuity", c.ok, "CONTINUITY_BROKEN", "; ".join(c.problems[:2]))
        m = self.ops.gov.manifests.load_active(d.strategy_id) if self.ops.gov.manifests.history(d.strategy_id) else None
        if m is not None and m.manifest_hash() != d.active_manifest_hash:
            hist = self.ops.gov.manifests.history(d.strategy_id)
            self.incidents.open("active_manifest", IncidentClass.MODEL, IssueType.OPERATIONAL_ISSUE, Severity.INFO,
                                f"the active manifest changed since deployment (now {m.model_version}, kind {hist[-1].kind}); each session records the manifest it ran under",
                                dedupe_key=f"manifest-{m.manifest_hash()[:12]}")
        return out

    # ------------------------------------------------------------------ audit-derived summaries
    def _session_audit(self, session_id: str) -> list[dict]:
        return [r for r in self.ops.audit.read() if r["ids"].get("session_id") == session_id]

    def data_quality(self, session_id: str) -> dict:
        recs = [r for r in self._session_audit(session_id) if r["event_type"] == "DATA_QUALITY"]
        counts = {k: 0 for k in DQ_CATEGORIES}
        by_ticker: dict[str, dict[str, int]] = {}
        flags: dict[str, list[str]] = {}
        for r in recs:
            code = r["ids"].get("code", "")
            for cat, codes in DQ_CATEGORIES.items():
                if code in codes:
                    counts[cat] += 1
                    by_ticker.setdefault(r["ids"].get("ticker", "?"), {}).setdefault(code, 0)
                    by_ticker[r["ids"]["ticker"]][code] += 1
                    flags.setdefault(r["ids"]["ticker"], [])
                    if code not in flags[r["ids"]["ticker"]]:
                        flags[r["ids"]["ticker"]].append(code)
        outages = [r for r in self._session_audit(session_id) if r["event_type"] == "MARKET_DATA_OUTAGE"]
        return {"session_id": session_id, "counts": counts, "by_ticker": by_ticker, "feed_outages": len(outages), "flags_by_ticker": flags,
                "asset_cycles_without_validated_data": self._missing_asset_cycles(session_id),
                "note": "counts are audited feed events (each ONSET of an issue; a persisting issue is one event); an asset with an issue is excluded for that cycle and never trades on unvalidated data",
                "clean": sum(counts.values()) == 0 and not outages}

    def _missing_asset_cycles(self, session_id: str) -> dict[str, int]:
        """Exact, journal-derived: for each asset, in how many of the session's cycles it had NO validated data (so no signal, no entry, no exit)."""
        from apex.ops.session import SessionStore
        from apex.ops.state_codec import decode
        n: dict[str, int] = {}
        for rec in SessionStore(self.ops.paper_dir, session_id).journal():
            if rec.get("kind") != "CYCLE_BEGIN":
                continue
            have = set(decode(rec["inputs"])["market_data"])
            for tk in self.deployment.universe:
                if tk not in have:
                    n[tk] = n.get(tk, 0) + 1
        return n

    def benchmark(self, system: Any, date: str) -> dict:
        rows = []
        for tk in self.deployment.benchmark_tickers:
            sl = system.feed.last_slice(tk)
            prev = None
            try:
                h = system.source.history(tk, date)
                prev = float(h.iloc[-1]) if h is not None and len(h) else None
            except Exception:  # noqa: BLE001
                prev = None
            last = float(sl.bar.close) if sl is not None and sl.bar is not None else None
            r = {"date": date, "ticker": tk, "previous_close": prev, "last_price": last, "last_price_at": str(sl.bar.market_timestamp) if sl is not None and sl.bar is not None else None,
                 "return": (last / prev - 1.0) if (last and prev) else None, "status": "OK" if (last and prev) else "UNAVAILABLE",
                 "source": "validated feed last bar / completed daily history", "recorded_at": pd.Timestamp(self.ops.clock()).isoformat()}
            rows.append(r)
        return {"date": date, "benchmarks": rows}

    def reliability(self, system: Any, session_id: str) -> dict:
        aud = self._session_audit(session_id)
        m = system.metrics.summary()
        av = system.availability.report()
        q = system.sync.queue.state()
        b44_fail = sum(v["attempts"] for k, v in q.items() if k.split(":")[1] == session_id)
        return {"session_id": session_id, "market_session_uptime": av["market_session_uptime"], "availability": av["components"], "system_unavailable_seconds": av["system_unavailable_seconds"],
                "cycle_latency_mean_s": m["average_cycle_latency_seconds"], "cycle_latency_max_s": m["maximum_cycle_latency_seconds"], "data_latency": m["data_latency_seconds"],
                "decision_latency": m["decision_latency_seconds"], "storage_latency": m["storage_latency_seconds"], "error_count": m["counters"]["errors"],
                "recovery_count": sum(1 for r in aud if r["event_type"] == "SESSION_RECOVERY" and "recovery started" in str(r["detail"])),
                "risk_halts": sum(1 for r in aud if r["event_type"] == "RISK_HALT" and r["ids"].get("action") != "RESUMED"), "base44_failures": b44_fail,
                "note": "operational reliability only; unrelated to trading performance"}

    def daily_performance(self, rt: Any, result: Any, daily: dict, session_id: str, date: str) -> dict:
        stores = rt.stores_dir
        rd = lambda n: pd.read_csv(stores / n) if (stores / n).exists() else pd.DataFrame()  # noqa: E731
        led, closed = rd("trade_ledger.csv"), rd("closed_trades.csv")
        entries = int((led["prov_session_id"] == session_id).sum()) if len(led) else 0
        exits = int((closed["prov_session_id"] == session_id).sum()) if len(closed) else 0
        st = rd("portfolio_states.csv")
        mine = st[st["prov_session_id"] == session_id]
        first = mine.iloc[0] if len(mine) else None
        end = mine.iloc[-1] if len(mine) else None
        metrics = {k: {"value": (v.value if v.status.value == "OK" else None), "status": ("OK" if v.status.value == "OK" else "INSUFFICIENT_DATA"), "observations": v.observation_count}
                   for k, v in result.metrics.items()}
        return {"session_id": session_id, "date": date, "period_type": PERIOD, "starting_equity": rt.engine.state_tracker._day_start_equity, "ending_equity": float(end["equity"]) if end is not None else None,
                "daily_return": daily.get("daily_return"), "cumulative_return": daily.get("cumulative_return"), "daily_pnl": daily.get("daily_pnl"), "total_pnl": daily.get("cumulative_pnl"),
                "drawdown": daily.get("drawdown"), "gross_exposure": daily.get("gross_exposure"), "net_exposure": daily.get("net_exposure"), "entries": entries, "exits": exits,
                "trade_count": entries + exits, "open_positions": len(daily.get("open_positions", [])), "first_snapshot_at": str(first["timestamp"]) if first is not None else None,
                "metrics": metrics, "note": "risk-adjusted statistics stay INSUFFICIENT_DATA until the Phase 7 minimum-sample rules are met; they are never forced into a number"}

    # ------------------------------------------------------------------ hooks called by PaperSystem
    def build_extras(self, system: Any, rt: Any, plan: Any, result: Any, acct: Any, daily: dict, problems: list[str], close_steps: list) -> dict:
        sid = rt.session.session_id
        dq = self.data_quality(sid)
        bench = self.benchmark(system, plan.date)
        rel = self.reliability(system, sid)
        perf = self.daily_performance(rt, result, daily, sid, plan.date)
        obs = session_observations(self.ops, sid)
        drift_rep = None
        try:
            self.drift.record_observations(sid, plan.date, obs)
            drift_rep = self.drift.run(plan.date, result)
        except Exception as exc:  # noqa: BLE001 -- drift is an observation aid; its failure is recorded, never a session failure
            self.incidents.open("drift_monitor", IncidentClass.RESEARCH, IssueType.OPERATIONAL_ISSUE, Severity.WARNING, f"drift monitoring failed: {type(exc).__name__}: {exc}"[:200],
                                session_id=sid, dedupe_key=f"drift-fail-{sid}")
        self._pdir.mkdir(parents=True, exist_ok=True)
        for name, row in (("data_quality", dq), ("reliability", rel), ("daily_performance", perf), ("benchmarks", bench)):
            store = JsonlStore(self._pdir / f"{name}.jsonl")
            if not any(r.get("session_id", r.get("date")) == row.get("session_id", row.get("date")) for r in store.read_all()):
                store.append(to_plain(row))
        self._soak_at_close(system, sid, plan.date)
        self._alerts_at_close(system, rt, plan, acct, problems, close_steps, dq)
        d = self.deployment
        return {"release_metadata": {"release_version": d.release_version, "release_hash": d.release_hash, "git_commit": rt.session.code_version, "deployed_git_commit": d.git_commit,
                                     "active_manifest_hash": rt.session.active_manifest_hash, "config_hash": rt.session.config_hash, "config_version": rt.session.config_version,
                                     "deployment_id": d.deployment_id, "working_tree_clean": rt.session.working_tree_clean, "period_type": PERIOD, "approver": d.approver_name},
                "model_metadata": {"strategy_id": d.strategy_id, "strategy_version": rt.session.strategy_version, "model_version": rt.session.model_version, "feature_set_version": rt.session.feature_set_version,
                                   "artifact_hash": d.artifact_hash, "frozen": True},
                "market_data_metadata": {"data_provider": d.data_provider, "bar_frequency": d.bar_frequency, "universe": list(d.universe), "assets_with_data": sorted(system.feed.last_accepted),
                                         "last_accepted_bar": {k: str(v) for k, v in system.feed.last_accepted.items()}, "period_type": PERIOD},
                "data_quality": dq, "benchmark": bench, "prospective_daily": perf, "dq_flags": dq["flags_by_ticker"],
                "reconciliation": {"accounting": acct, "structural_problems": problems, "close_steps": [list(s) for s in close_steps]},
                "incidents": [asdict(i) for i in self.incidents.all() if i.session_id == sid], "drift": drift_rep.summary() if drift_rep else {"status": "FAILED"}}

    def _soak_at_close(self, system: Any, sid: str, date: str) -> None:
        """Section 30: one resource record per session, and the trend verdict. A disk that cannot hold the run is a STORAGE_FAILURE alert; every other concern is a WARNING incident."""
        from apex.ops import resources as RES
        try:
            RES.record(self.ops, sid, date, system)
            a = RES.assess(JsonlStore(self._pdir / "resources.jsonl").read_all())
            if a.get("disk", {}).get("status") == "LOW":
                self.alerts.raise_alert("STORAGE_FAILURE", f"disk headroom is low: {a['disk']['free_bytes'] / 1e9:.2f} GB free", sid, f"DISK:{date}", action="none automatic: free space before the next session")
            for c in a["concerns"]:
                if not c.startswith("disk"):
                    self.incidents.open("soak_monitor", IncidentClass.INFRASTRUCTURE, IssueType.OPERATIONAL_ISSUE, Severity.WARNING, f"soak trend: {c}", session_id=sid, dedupe_key=f"soak-{c.split(':')[0]}-{c.split(': ')[1]}")
        except Exception as exc:  # noqa: BLE001 -- observation aid: its failure is recorded, never a session failure
            self.incidents.open("soak_monitor", IncidentClass.INFRASTRUCTURE, IssueType.IMPLEMENTATION_BUG, Severity.WARNING, f"resource monitoring failed: {type(exc).__name__}: {exc}"[:200],
                                session_id=sid, dedupe_key=f"soak-fail-{sid}")

    def _alerts_at_close(self, system: Any, rt: Any, plan: Any, acct: Any, problems: list[str], steps: list, dq: dict) -> None:
        sid = rt.session.session_id
        aud = self._session_audit(sid)
        A = self.alerts.raise_alert
        if acct is not None and not acct.ok:
            A("ACCOUNTING_MISMATCH", "; ".join(acct.failures[:2]), sid, f"ACCT:{sid}", action="session HALTED; evidence preserved")
        if problems:
            A("RECONCILIATION_FAILURE", "; ".join(problems[:2]), sid, f"RECON:{sid}", action="session HALTED; evidence preserved")
        if any(r["event_type"] == "RISK_HALT" and r["ids"].get("action") != "RESUMED" for r in aud) or (rt.engine is not None and rt.engine.risk_engine.is_halted):
            halt = rt.engine.risk_engine.active_halt.halt_reason if rt.engine.risk_engine.active_halt else "risk halt"
            A("RISK_HALT", f"risk engine halted: {halt}. Entries stay blocked until a human resumes.", sid, f"HALT:{sid}:{halt}", action="exits-only; awaiting explicit resume")
        if dq["feed_outages"] or dq["counts"]["stale_data"]:
            A("DATA_STALE", f"{dq['feed_outages']} feed outage(s), {dq['counts']['stale_data']} stale-data record(s)", sid, f"STALE:{sid}", action="entries were blocked while stale")
        if any(r["event_type"] == "SYSTEM_FAILURE" and r["subsystem"] == "storage" for r in aud):
            A("STORAGE_FAILURE", "a storage write failed during the session", sid, f"STORAGE:{sid}")
        if any(r["event_type"] == "MANIFEST_FAILURE" for r in aud):
            A("MANIFEST_INVALID", "the active manifest failed verification during the session", sid, f"MANIFEST:{sid}")
        if any(r["event_type"] == "SESSION_RECOVERY" and "recovery started" in str(r["detail"]) for r in aud):
            A("PROCESS_FAILURE", "the process was interrupted and the session was recovered", sid, f"PROC:{sid}", action="recovered, reconciled, resumed")
        viol = [s for s in steps if s[0] == "research_integrity" and s[1] != "OK"]
        if viol:
            A("RESEARCH_ISOLATION_FAILURE", viol[0][2][:200], sid, f"ISO:{sid}")
        ok, why = self.paper_only_safety()
        if not ok:
            A("PAPER_ONLY_SAFETY_FAILURE", why, sid, f"SAFETY:{sid}")

    def on_startup_blocked(self, report: Any, plan_date: str) -> None:
        codes = report.reason_codes
        if any(c.startswith("ACTIVE_MANIFEST") for c in codes):
            self.alerts.raise_alert("MANIFEST_INVALID", ", ".join(codes), None, f"BLOCKED-MANIFEST:{plan_date}", action="SESSION = NOT_STARTED")
        if "PAPER_ONLY_SAFETY_FAILURE" in codes:
            self.alerts.raise_alert("PAPER_ONLY_SAFETY_FAILURE", ", ".join(codes), None, f"BLOCKED-SAFETY:{plan_date}", action="SESSION = NOT_STARTED")
        if "STORAGE_UNAVAILABLE_OR_CORRUPT" in codes:
            self.alerts.raise_alert("STORAGE_FAILURE", ", ".join(codes), None, f"BLOCKED-STORAGE:{plan_date}", action="SESSION = NOT_STARTED")
        if "MARKET_DATA_UNAVAILABLE" in codes:
            self.alerts.raise_alert("DATA_STALE", ", ".join(codes), None, f"BLOCKED-DATA:{plan_date}", action="SESSION = NOT_STARTED")
        rest = [c for c in codes if not (c.startswith("ACTIVE_MANIFEST") or c in ("PAPER_ONLY_SAFETY_FAILURE", "STORAGE_UNAVAILABLE_OR_CORRUPT", "MARKET_DATA_UNAVAILABLE"))]
        self.incidents.open("startup_gate", IncidentClass.INFRASTRUCTURE, IssueType.OPERATIONAL_ISSUE, Severity.ERROR if rest else Severity.WARNING,
                            f"startup blocked for {plan_date}: {', '.join(codes)}", impact="SESSION = NOT_STARTED; no trade was made", action_taken="none: the gate is never bypassed",
                            dedupe_key=f"blocked-{plan_date}-{hash_of(codes)[:8]}")

    def on_halt(self, system: Any, rt: Any, plan: Any, reason: str, status: str) -> None:
        """Explicit halt behavior: preserve the evidence as it is NOW, reconcile what can be reconciled, record the incident. Nothing is deleted or altered."""
        sid = rt.session.session_id if rt is not None and rt.session else None
        if sid is None:
            return
        d = self._pdir / "halts" / f"{sid}-{status}"
        if not d.exists():
            d.mkdir(parents=True, exist_ok=True)
            src = self.ops.paper_dir / "sessions" / sid
            for f in ("state.json", "events.jsonl", "journal.jsonl"):
                if (src / f).exists():
                    shutil.copy2(src / f, d / f)
            (d / "audit.jsonl").write_text("\n".join(json.dumps(r, sort_keys=True) for r in self._session_audit(sid)) + "\n", encoding="utf-8")
            (d / "health.json").write_text(canonical_json(self.ops.health.snapshot()), encoding="utf-8")
            probs = []
            try:
                from apex.ops.daily_close import structural_reconciliation
                probs = structural_reconciliation(rt) if rt.engine is not None else []
            except Exception as exc:  # noqa: BLE001
                probs = [f"reconciliation could not run: {type(exc).__name__}"]
            (d / "reconciliation.json").write_text(canonical_json({"reason": reason, "status": status, "structural_problems": probs, "at": pd.Timestamp(self.ops.clock()).isoformat()}), encoding="utf-8")
        cls, itype = (IncidentClass.ACCOUNTING, IssueType.IMPLEMENTATION_BUG) if status == "FAILED" else (IncidentClass.INFRASTRUCTURE, IssueType.OPERATIONAL_ISSUE)
        self.incidents.open("paper_session", cls, itype, Severity.CRITICAL, f"session {sid} ended {status}: {reason}"[:400], impact="new entries halted; session not CLOSED; next session blocked until resolved",
                            action_taken=f"evidence preserved in prospective/halts/{d.name}; state left exactly as it was", session_id=sid, affected_records=[str(d.relative_to(self.ops.root))],
                            dedupe_key=f"halt-{sid}-{status}")

    def finalize(self, rt: Any) -> str:
        return finalize_package(self.ops, evidence_dir(self.ops, rt.session.session_id))

    def after_close(self, system: Any, rt: Any, plan: Any) -> dict:
        """Milestones, the formal sample lock, and the weekly / monthly reports. Idempotent; never raises into the session."""
        from apex.ops import prospective_reports as PR
        out: dict = {"reports": []}
        try:
            n = len(JsonlStore(self._pdir / "finalized.jsonl").read_all())
            if n in MILESTONES:
                out["reports"].append(str(PR.milestone_report(self.ops, n).get("path")))
            if n >= SAMPLE_LOCK_AT_SESSIONS:
                done = [r["session_id"] for r in JsonlStore(self._pdir / "finalized.jsonl").read_all()]
                out["lock"] = lock_prospective_sample(self.ops, done, plan.date)["event"]
            nxt = pd.Timestamp(plan.date) + pd.Timedelta(days=1)
            while session_bounds(str(nxt.date())) is None:
                nxt += pd.Timedelta(days=1)
            if nxt.isocalendar()[:2] != pd.Timestamp(plan.date).isocalendar()[:2]:
                y, w = pd.Timestamp(plan.date).isocalendar()[:2]
                out["reports"].append(str(PR.weekly_report(self.ops, f"{y}-W{w:02d}").get("path")))
            if nxt.month != pd.Timestamp(plan.date).month:
                out["reports"].append(str(PR.monthly_report(self.ops, pd.Timestamp(plan.date).strftime("%Y-%m")).get("path")))
        except Exception as exc:  # noqa: BLE001
            self.incidents.open("reporting", IncidentClass.REPORTING, IssueType.IMPLEMENTATION_BUG, Severity.WARNING, f"periodic reports failed: {type(exc).__name__}: {exc}"[:200],
                                session_id=rt.session.session_id, dedupe_key=f"reports-{rt.session.session_id}")
        return out


