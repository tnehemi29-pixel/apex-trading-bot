"""Release manifest, integrity check, and release-candidate criteria (Phase 10, sections 34-35, 46).

A release candidate is a frozen description of a deployable APEX: git commit, active strategy / model / feature / config versions and their content hashes,
schema versions, and fingerprints of the paper- and research-engine source. `release_hash` covers all of it (not `created_at`). A candidate is immutable:
anything that changes afterwards (a commit, a dirty file, a different active manifest) invalidates it and needs a NEW candidate.

`evaluate_release` runs every critical gate against the REAL code in scratch homes (never the operator's live home) and returns
READY_FOR_CONTINUOUS_PAPER only if all pass; otherwise RELEASE_BLOCKED with the reasons. A green test suite alone never makes a release.
"""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
import tempfile
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable

import pandas as pd

from apex.ops import static_audit as SA
from apex.ops.audit import AuditEventType
from apex.ops.context import SYSTEM_VERSION, OpsContext
from apex.ops.manifest_check import verify_active_manifest
from apex.ops.repo_state import RepoState, get_repo_state
from apex.research_lab.common import IntegrityError, canonical_json, hash_of, sha256_hex

ROOT = Path(__file__).resolve().parents[2]
READY = "READY_FOR_CONTINUOUS_PAPER"
BLOCKED = "RELEASE_BLOCKED"
SCHEMAS = {"session_schema_version": 1, "reporting_schema": "apex-reporting-v2", "activation_schema": "apex-manifest-v1", "evidence_schema": 1, "release_schema": 1}
PAPER_ENGINE_FILES = ("apex/intraday/*.py", "apex/ops/runtime.py", "apex/ops/session.py", "apex/ops/system.py", "apex/ops/feed.py", "apex/ops/signals.py", "apex/ops/startup.py",
                      "apex/ops/daily_close.py", "apex/ops/state_codec.py", "apex/ops/invariants.py", "apex/ops/timeutil.py", "apex/ops/degraded.py")
RESEARCH_ENGINE_FILES = ("apex/research_lab/*.py", "apex/ops/research_ops.py", "apex/ops/research_invariants.py", "apex/ops/options_research.py")


def source_fingerprint(patterns: tuple[str, ...], root: Path = ROOT) -> str:
    files = sorted({p for pat in patterns for p in root.glob(pat) if "__pycache__" not in p.parts})
    return hash_of({str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest() for p in files})


@dataclass(frozen=True)
class ReleaseManifest:
    release_version: str
    git_commit: str
    working_tree_clean: bool
    uncommitted_file_hash: str
    strategy_version: str
    model_version: str
    feature_version: str
    config_version: str
    config_hash: str
    artifact_hash: str
    active_manifest_hash: str  # the manifest hash in the home the candidate was built from (includes that home's activation time)
    home_id: str  # identifies that home; the manifest HASH is only compared inside the same home, the portable identity fields everywhere
    schema_version: dict
    paper_engine_version: str
    research_engine_version: str
    system_version: str
    created_at: str
    test_report_hash: str = ""
    release_hash: str = ""

    def compute_hash(self) -> str:
        d = {k: v for k, v in asdict(self).items() if k not in ("created_at", "release_hash")}
        return hash_of(d)


def build_release_manifest(ops: OpsContext, release_version: str, test_report: dict | None = None, root: Path = ROOT, strategy_id: str = "APEX-V1") -> ReleaseManifest:
    ver = verify_active_manifest(ops, strategy_id)
    if not ver.ok or ver.manifest is None:
        raise IntegrityError("cannot build a release manifest: the active manifest does not verify: " + "; ".join(ver.failures))
    m = ver.manifest
    cfg = ops.configs.get(m.configuration_version)
    rs = ops.repo_state_provider()
    fp_paper, fp_research = source_fingerprint(PAPER_ENGINE_FILES, root), source_fingerprint(RESEARCH_ENGINE_FILES, root)
    base = ReleaseManifest(
        release_version=release_version, git_commit=rs.git_commit, working_tree_clean=rs.working_tree_clean, uncommitted_file_hash=rs.uncommitted_file_hash,
        strategy_version=m.strategy_version, model_version=m.model_version, feature_version=m.feature_set_version, config_version=m.configuration_version,
        config_hash=cfg.config_hash, artifact_hash=m.artifact_hash, active_manifest_hash=m.manifest_hash(), home_id=hash_of(str(ops.root.resolve()))[:16],
        schema_version=dict(SCHEMAS),
        paper_engine_version=f"paper-engine/{SYSTEM_VERSION}/{fp_paper[:12]}", research_engine_version=f"research-engine/{SYSTEM_VERSION}/{fp_research[:12]}",
        system_version=SYSTEM_VERSION, created_at=pd.Timestamp(ops.clock()).isoformat(), test_report_hash=(test_report or {}).get("report_hash", ""))
    return ReleaseManifest(**{**asdict(base), "release_hash": base.compute_hash()})


def release_path(home: Path, version: str) -> Path:
    return Path(home) / "releases" / f"{version}.json"


def save_release(home: Path, rm: ReleaseManifest) -> Path:
    """Immutable: an existing candidate with different content is an error (create a new candidate / version instead)."""
    p = release_path(home, rm.release_version)
    p.parent.mkdir(parents=True, exist_ok=True)
    if p.exists():
        old = json.loads(p.read_text())
        if old.get("release_hash") != rm.release_hash:
            raise IntegrityError(f"release candidate {rm.release_version} already exists with a different release_hash; a changed system needs a NEW release candidate")
        return p
    p.write_text(canonical_json(asdict(rm)), encoding="utf-8")
    return p


def load_release(path: Path) -> ReleaseManifest:
    d = json.loads(Path(path).read_text())
    rm = ReleaseManifest(**d)
    if rm.compute_hash() != rm.release_hash:
        raise IntegrityError(f"release manifest {Path(path).name} was modified (hash mismatch)")
    return rm


# ====================================================================== test report (the "full test suite" gate reads this)
def run_test_suite(root: Path = ROOT, home: Path | None = None, extra_args: tuple[str, ...] = ()) -> dict:
    """Runs the ENTIRE suite (never a subset) in a subprocess and records the result against the current commit."""
    cmd = [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", *extra_args, "tests"]
    t = pd.Timestamp.now(tz="UTC")
    r = subprocess.run(cmd, cwd=root, capture_output=True, text=True, timeout=3600)
    tail = r.stdout.strip().splitlines()[-1] if r.stdout.strip() else ""
    import re
    counts = {k: int(v) for v, k in re.findall(r"(\d+) (passed|failed|errors?|skipped|xfailed|xpassed|deselected)", tail)}
    rs = get_repo_state(root)
    rep = {"command": " ".join(cmd[1:]), "git_commit": rs.git_commit, "working_tree_clean": rs.working_tree_clean, "passed": counts.get("passed", 0), "failed": counts.get("failed", 0),
           "errors": counts.get("error", 0) + counts.get("errors", 0), "skipped": counts.get("skipped", 0), "returncode": r.returncode, "summary": tail, "run_at": t.isoformat()}
    rep["report_hash"] = hash_of({k: v for k, v in rep.items() if k != "run_at"})
    if home is not None:
        p = Path(home) / "releases" / "test_report.json"
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(canonical_json(rep), encoding="utf-8")
    return rep


def load_test_report(home: Path) -> dict | None:
    p = Path(home) / "releases" / "test_report.json"
    return json.loads(p.read_text()) if p.exists() else None


# ====================================================================== integrity
def check_release_integrity(ops: OpsContext, rm: ReleaseManifest, test_report: dict | None, root: Path = ROOT) -> list[tuple[str, bool, str]]:
    out: list[tuple[str, bool, str]] = []

    def add(name: str, ok: bool, detail: str = "") -> None:
        out.append((name, bool(ok), detail))
    add("release_hash", rm.compute_hash() == rm.release_hash, "release manifest content does not match its hash")
    rs: RepoState = ops.repo_state_provider()
    add("git_commit", rs.git_commit == rm.git_commit, f"HEAD is {rs.git_commit[:12]}, the candidate was built at {rm.git_commit[:12]}")
    add("working_tree_clean", rs.working_tree_clean and rm.working_tree_clean, "the working tree is not clean" + ("" if rs.working_tree_clean else f" (uncommitted hash {rs.uncommitted_file_hash[:12]})"))
    add("engine_fingerprints", f"paper-engine/{SYSTEM_VERSION}/{source_fingerprint(PAPER_ENGINE_FILES, root)[:12]}" == rm.paper_engine_version
        and f"research-engine/{SYSTEM_VERSION}/{source_fingerprint(RESEARCH_ENGINE_FILES, root)[:12]}" == rm.research_engine_version, "engine source changed since the candidate was created")
    ver = verify_active_manifest(ops, "APEX-V1")
    add("active_manifest_valid", ver.ok, "; ".join(ver.failures[:2]))
    m = ver.manifest
    same_identity = ver.ok and m is not None and (m.strategy_version, m.model_version, m.feature_set_version, m.configuration_version, m.artifact_hash) == (
        rm.strategy_version, rm.model_version, rm.feature_version, rm.config_version, rm.artifact_hash)
    same_home = rm.home_id == hash_of(str(ops.root.resolve()))[:16]
    add("active_manifest_matches", same_identity and (not same_home or m.manifest_hash() == rm.active_manifest_hash),  # type: ignore[union-attr]
        "the active manifest is not the one the candidate recorded")
    try:
        cfg = ops.configs.get(rm.config_version)
        add("configuration_matches", cfg.config_hash == rm.config_hash, "registered configuration differs from the candidate's")
    except Exception as exc:  # noqa: BLE001
        add("configuration_matches", False, f"{type(exc).__name__}")
    add("artifacts_verify", ops.gov.artifacts.verify_any(rm.artifact_hash), "active artifact missing or corrupt")
    add("schema_versions", rm.schema_version == SCHEMAS, f"schema versions {rm.schema_version} != {SCHEMAS}")
    tr = test_report or {}
    add("tests_ran_on_this_commit", bool(tr) and tr.get("git_commit") == rm.git_commit and tr.get("working_tree_clean") is True, "no full-suite test report for this exact clean commit")
    add("tests_passed", bool(tr) and tr.get("failed", 1) == 0 and tr.get("errors", 1) == 0 and tr.get("passed", 0) > 0 and tr.get("returncode", 1) == 0,
        f"test report: {tr.get('summary', 'missing')}")
    add("test_report_bound_to_release", rm.test_report_hash == tr.get("report_hash", "?"), "the release candidate does not reference this test report")
    return out


# ====================================================================== gates
@dataclass
class Gate:
    name: str
    ok: bool
    detail: str = ""


@dataclass
class ReleaseDecision:
    status: str
    gates: list[Gate] = field(default_factory=list)
    release_hash: str | None = None
    release_version: str | None = None

    @property
    def reasons(self) -> list[str]:
        return [f"{g.name}: {g.detail}" for g in self.gates if not g.ok]

    def as_dict(self) -> dict:
        return {"status": self.status, "release_version": self.release_version, "release_hash": self.release_hash, "reasons": self.reasons,
                "gates": [{"name": g.name, "ok": g.ok, "detail": g.detail} for g in self.gates]}


def _scratch_ops(base: Path, name: str, clock=None, provider=None) -> OpsContext:
    from apex.ops.v1_baseline import register_v1_baseline
    ops = OpsContext.open(base / name, clock or (lambda: pd.Timestamp.now(tz="UTC")), repo_state_provider=provider)
    register_v1_baseline(ops.gov, ops.configs, "release-check", "release-candidate verification baseline")
    return ops


def evaluate_release(sessions: int = 12, root: Path = ROOT, home: Path | None = None, test_report: dict | None = None, release_version: str | None = None,
                     progress: Callable[[str], None] = lambda s: None, repo_state_provider: Callable[[], RepoState] | None = None) -> ReleaseDecision:
    """Runs the gates. `home` (optional) is the operator's deployment home: its active manifest is verified and the candidate is written there."""
    from apex.ops.feed import FeedIssueCode, ValidatedFeed
    from apex.ops.harness import SoakHarness, make_system
    from apex.ops.invariants import check_persisted_stores
    from apex.ops.simulation import SimulatedSource, scenario_market
    from apex.ops.system import regular_session_plan
    from apex.ops import reporting_ops as R
    from apex.ops.sync import DailySync

    gates: list[Gate] = []

    def gate(name: str, ok: bool, detail: str = "") -> None:
        gates.append(Gate(name, bool(ok), detail))
        progress(f"{'PASS' if ok else 'FAIL'}  {name}" + ("" if ok else f"  {detail}")[:200])

    tmp = Path(tempfile.mkdtemp(prefix="apex-release-"))
    market = scenario_market(sessions)
    try:
        ops_a = _scratch_ops(tmp, "ref", provider=repo_state_provider)
    except Exception as exc:  # noqa: BLE001 -- e.g. a dirty working tree refuses baseline registration
        gate("active_manifest_valid", False, f"baseline registration failed: {type(exc).__name__}: {exc}"[:200])
        return ReleaseDecision(BLOCKED, gates)
    ver = verify_active_manifest(ops_a, "APEX-V1")
    gate("active_manifest_valid", ver.ok, "; ".join(ver.failures[:2]))

    # ---- 1/3/4: startup gate + configuration on the reference home, market data validation battery
    system_a = make_system(ops_a, market)
    rep, _ = system_a.startup_check(regular_session_plan(market.dates[0], market.interval).cycle_times[0])
    gate("startup_safety_gate", rep.status == "READY", ", ".join(rep.reason_codes))
    cfg_check = [c for c in rep.checks if c.name == "Configuration"][0]
    gate("configuration_consistent", cfg_check.ok, cfg_check.detail)
    t1 = regular_session_plan(market.dates[0], market.interval).cycle_times[3]
    kinds = {"TIMEOUT": FeedIssueCode.TIMEOUT, "CONNECTION": FeedIssueCode.CONNECTION_LOST, "EMPTY": FeedIssueCode.EMPTY_RESPONSE, "MALFORMED": FeedIssueCode.MALFORMED,
             "NAIVE": FeedIssueCode.TIME_INTEGRITY, "FUTURE": FeedIssueCode.TIME_INTEGRITY, "OUT_OF_ORDER": FeedIssueCode.OUT_OF_ORDER}
    bad_kinds = []
    for kind, code in kinds.items():
        fd = ValidatedFeed(SimulatedSource(market, faults={("SPY", t1): kind}), market.interval)
        r = fd.poll(["SPY", "TLT"], t1)
        if not (r.excluded.get("SPY") == code.value and "TLT" in r.slices and "SPY" not in r.slices):
            bad_kinds.append(kind)
    gate("data_validation", not bad_kinds, f"feed faults not handled: {bad_kinds}")

    # ---- 5/7/11/12/14: the long-run simulation through the real system (uninterrupted)
    progress(f"running {sessions} simulated sessions ...")
    soak = SoakHarness(ops_a, market).run()
    closed = [s for s in soak.run.sessions if s.status == "CLOSED"]
    gate("long_run_simulation", soak.ok, f"{len(closed)}/{sessions} sessions CLOSED, problems {soak.final_problems[:2]}")
    accts = [s.close.accounting for s in closed if s.close and s.close.accounting]
    gate("accounting_reconciles", bool(accts) and all(a.ok for a in accts), f"{sum(1 for a in accts if a.ok)}/{len(accts)} session statements reconcile")
    gate("performance_reconciles", bool(closed) and all(s.close.performance is not None and s.close.performance.integrity_ok for s in closed if s.close),
         "Phase 7 performance integrity flag on every session close")
    n_entries, n_exits = soak.counts.get("trades_opened", 0), soak.counts.get("trades_closed", 0)
    gate("entries_and_exits_work", n_entries > 0 and n_exits > 0, f"{n_entries} entries, {n_exits} exits in the window")
    prov = check_persisted_stores(ops_a.paper_dir / "stores")
    st_prov = [p.code for p in prov]
    gate("provenance_complete", not prov, f"store problems: {st_prov[:3]}")

    # ---- 8/9: restart + recovery converge to the uninterrupted run
    progress("running the restart / crash-recovery run ...")
    ops_b = _scratch_ops(tmp, "restart", provider=repo_state_provider)
    soak_b = SoakHarness(ops_b, scenario_market(sessions), restart_every=3, restart_point="after_fill").run()
    same = _final_signature(ops_a) == _final_signature(ops_b)
    gate("restart_works", soak_b.ok and soak_b.restarts >= 1, f"{soak_b.restarts} mid-session process deaths, {len(soak_b.run.sessions)} sessions completed")
    gate("recovery_converges", same, "final portfolio / store signature equals the uninterrupted run" if same else "recovered run diverged from the uninterrupted run")

    # ---- 6: risk engine failure blocks entries, exits remain
    ok6, d6 = _risk_engine_gate(tmp, market, repo_state_provider)
    gate("risk_engine_works", ok6, d6)

    # ---- 10: research isolation
    iso = SA.research_cannot_reach_paper(root) + SA.paper_cannot_reach_research(root) + SA.base44_not_source_of_truth(root)
    gate("research_isolated", not iso, "; ".join(iso[:2]))

    # ---- 13: Base44 works or degrades safely
    class _Down:
        def send(self, payload):
            raise ConnectionError("down")
    ops_c = _scratch_ops(tmp, "sync", provider=repo_state_provider)
    m2 = scenario_market(2)
    sysm = make_system(ops_c, m2, sinks=_Down())
    rep_down = sysm.run_session(regular_session_plan(m2.dates[0], m2.interval))
    pending_down = len(sysm.sync.queue.pending())
    outbox = tmp / "outbox.jsonl"
    sysm2 = DailySync(ops_c, R.LocalOutboxSink(outbox), sysm.sync.queue)
    flushed = sysm2.flush()
    gate("base44_sync_or_safe_degrade", rep_down.status == "CLOSED" and pending_down >= 5 and flushed["delivered"] >= 5 and flushed["pending"] == 0,
         f"session {rep_down.status} with Base44 down; {pending_down} jobs queued, {flushed['delivered']} delivered on recovery")

    # ---- 15: final safety audit
    audit = SA.full_audit(root)
    failing = {k: v[:2] for k, v in audit.items() if v}
    gate("final_safety_audit", not failing, str(failing)[:300])
    gate("live_order_submission_false", not audit["live_order_paths"] and not audit["intraday_stack_has_no_broker"], "LIVE_ORDER_SUBMISSION = FALSE")

    # ---- 16: release candidate + integrity + full test suite
    ops_r = ops_a
    if home is not None:
        try:
            deploy = OpsContext.open(Path(home), repo_state_provider=repo_state_provider)
            has_history = bool(deploy.gov.manifests.history("APEX-V1"))
            if has_history:
                dv = verify_active_manifest(deploy, "APEX-V1")
                gate("deployment_manifest_valid", dv.ok, "; ".join(dv.failures[:2]))
                ops_r = deploy if dv.ok else ops_a
            else:
                gate("deployment_manifest_valid", True, "no baseline registered in the deployment home yet (register-baseline is a deployment step); candidate built from the reference home")
        except Exception as exc:  # noqa: BLE001
            gate("deployment_manifest_valid", False, f"{type(exc).__name__}: {exc}"[:160])
    version = release_version or f"apex-rc-{pd.Timestamp.now(tz='UTC').strftime('%Y%m%dT%H%M%SZ')}"
    rm: ReleaseManifest | None = None
    try:
        rm = build_release_manifest(ops_r, version, test_report, root)
        integ = check_release_integrity(ops_r, rm, test_report, root)
        for n, ok, d in integ:
            gate(f"release_integrity.{n}", ok, "" if ok else d)  # a passing check carries no failure text
    except IntegrityError as exc:
        gate("release_manifest", False, str(exc)[:200])
    decision = ReleaseDecision(READY if all(g.ok for g in gates) else BLOCKED, gates, rm.release_hash if rm else None, version)
    if decision.status == READY and rm is not None and home is not None:
        save_release(Path(home), rm)
    ops_r.audit.record(AuditEventType.RELEASE_CHECK, "release", SYSTEM_VERSION, {"release_version": version}, {"status": decision.status, "failed": decision.reasons[:5]},
                       "INFO" if decision.status == READY else "WARNING")
    return decision


def _final_signature(ops: OpsContext) -> dict:
    stores = ops.paper_dir / "stores"
    out: dict[str, Any] = {}
    for name in ("paper_orders.csv", "paper_fills.csv", "trade_ledger.csv", "closed_trades.csv"):
        p = stores / name
        if p.exists():
            df = pd.read_csv(p)
            drop = [c for c in df.columns if c in ("created_at", "prov_session_id") or c.endswith("_id")]
            out[name] = sha256_hex(df.drop(columns=drop).sort_values(list(df.drop(columns=drop).columns[:4])).to_csv(index=False))
    states = pd.read_csv(stores / "portfolio_states.csv")
    out["final_equity"] = round(float(states["equity"].iloc[-1]), 6)
    out["final_cash"] = round(float(states["cash"].iloc[-1]), 6)
    out["rows"] = {n: (len(pd.read_csv(stores / n)) if (stores / n).exists() else 0) for n in ("paper_orders.csv", "paper_fills.csv", "trade_ledger.csv", "closed_trades.csv")}
    return out


def _risk_engine_gate(tmp: Path, market, provider=None) -> tuple[bool, str]:
    """Break the risk engine AFTER a healthy startup (a dead engine at startup is already a startup block) and require: entries blocked, session still closes."""
    from apex.intraday.risk_engine import RiskEngine
    from apex.ops.harness import make_system
    from apex.ops.simulation import SimulatedSource
    from apex.ops.system import regular_session_plan
    ops = _scratch_ops(tmp, "risk", provider=provider)
    original = RiskEngine.evaluate_exit
    plan = regular_session_plan(market.dates[0], market.interval)

    def broken(self, *a, **k):
        raise RuntimeError("simulated risk engine failure")
    src = SimulatedSource(market)
    src.on_fetch = lambda tk, now: setattr(RiskEngine, "evaluate_exit", broken) if now == plan.cycle_times[1] else None
    system = make_system(ops, market, src)
    try:
        rep = system.run_session(plan)
    finally:
        RiskEngine.evaluate_exit = original  # type: ignore[method-assign]
    events = [e for e in ops.health.events() if e.get("component") == "risk_engine"]
    entries = 0
    p = ops.paper_dir / "stores" / "trade_ledger.csv"
    if p.exists():
        entries = len(pd.read_csv(p))
    ok = rep.status == "CLOSED" and entries == 0 and bool(events)
    return ok, f"session {rep.status}, entries while the risk engine was down: {entries}, health events: {len(events)}"
