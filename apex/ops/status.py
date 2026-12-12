"""Machine-readable and human-readable system status (Phase 9, section 23) -- usable by the future APEX dashboard.
Read-only: it verifies and reports, never repairs or mutates. No secret values appear (only CONFIGURED / MISSING / INVALID).
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from apex.ops import degraded
from apex.ops.context import SYSTEM_VERSION, OpsContext
from apex.ops.manifest_check import verify_active_manifest
from apex.ops.secrets import CONFIGURED, MISSING, secret_status
from apex.ops.session import SessionCorrupt, SessionStore, read_current_pointer
from apex.research_lab.common import JsonlStore, TaskStatus
from apex.research_lab.triggers import ResearchQueue

STRATEGY_ID = "APEX-V1"


def _last_heartbeat(ops: OpsContext) -> str | None:
    rows = JsonlStore(ops.paper_dir / "heartbeats.jsonl").read_all()
    return rows[-1]["timestamp"] if rows else None


def _storage_ok(path: Path) -> tuple[bool, str]:
    try:
        path.mkdir(parents=True, exist_ok=True)
        probe = path / ".probe"
        probe.write_text("x")
        probe.unlink()
        return True, "writable"
    except OSError as exc:
        return False, f"{type(exc).__name__}"


def build_system_status(ops: OpsContext, strategy_id: str = STRATEGY_ID) -> dict:
    ptr = None
    session: dict = {"session_id": None, "state": "NO_SESSION"}
    try:
        ptr = read_current_pointer(ops.paper_dir)
        if ptr:
            st = SessionStore(ops.paper_dir, ptr).read_state()
            if st:
                c = st["counters"]
                session = {"session_id": ptr, "state": st["state"], "started_at": st["manifest"]["started_at"], "strategy_version": st["manifest"]["strategy_version"],
                           "model_version": st["manifest"]["model_version"], "config_version": st["manifest"]["config_version"], "code_version": st["manifest"]["code_version"],
                           "working_tree_clean": st["manifest"]["working_tree_clean"], "cycles": c["cycles"], "last_cycle_at": c["last_cycle_at"],
                           "last_market_event": c["last_market_event"], "last_portfolio_update": c["last_portfolio_update"], "pending_manifest_hash": c["pending_manifest_hash"],
                           "recovery_count": c.get("recovery_count", 0)}
    except SessionCorrupt as exc:
        session = {"session_id": ptr, "state": "CORRUPT", "error": str(exc)}
    ver = verify_active_manifest(ops, strategy_id)
    manifest = {"status": "VALID" if ver.ok else ("MISSING" if any(n == "manifest_present" and not ok for n, ok, _ in ver.checks) else "INVALID"),
                "failures": ver.failures, "strategy_version": ver.manifest.strategy_version if ver.manifest else None, "model_version": ver.manifest.model_version if ver.manifest else None,
                "feature_set_version": ver.manifest.feature_set_version if ver.manifest else None, "configuration_version": ver.manifest.configuration_version if ver.manifest else None,
                "manifest_hash": ver.record.manifest_hash if ver.record else None, "activated_at": ver.manifest.activated_at if ver.manifest else None}
    health = ops.health.snapshot()
    queue = ResearchQueue(ops.gov.root / "research_queue.jsonl", ops.clock)
    counts = {s.value: sum(1 for t in queue.all() if t.status == s) for s in TaskStatus}
    versions_by_state: dict[str, int] = {}
    for v in ops.gov.versions.all():
        versions_by_state[v.state.value] = versions_by_state.get(v.state.value, 0) + 1
    ok_paper, detail_paper = _storage_ok(ops.paper_dir)
    ok_lab, detail_lab = _storage_ok(ops.gov.root)
    from apex.ops.worker_view import worker_summary
    return {
        "system_version": SYSTEM_VERSION, "generated_at": pd.Timestamp(ops.clock()).isoformat(),
        "paper_session": session,
        "active_strategy": {"strategy_id": strategy_id, "strategy_version": manifest["strategy_version"]},
        "active_model": {"model_version": manifest["model_version"], "feature_set_version": manifest["feature_set_version"], "configuration_version": manifest["configuration_version"]},
        "manifest_status": manifest,
        "data_feed_status": health["data_feed"],
        "portfolio_status": {"portfolio_engine": health["portfolio_engine"], "session_state": session["state"]},
        "risk_status": {"session_halted": session["state"] == "HALTED", "entries_blocked_by": degraded.entries_blocked_by(ops.health), "must_stop_trading": degraded.must_stop_trading(ops.health)},
        "research_worker": worker_summary(ops),
        "research_queue": {"health": health["research_queue"], "tasks": counts},
        "model_versions_by_state": versions_by_state,
        "performance_engine": health["performance_engine"],
        "base44": {**health["base44_sync"], "endpoints": {n: (CONFIGURED if secret_status(n, ops.env) == CONFIGURED else MISSING)
                                                              for n in ("BASE44_WEBHOOK_URL", "BASE44_PERFORMANCE_WEBHOOK_URL", "BASE44_RESEARCH_WEBHOOK_URL", "BASE44_WEBHOOK_API_KEY")}},
        "storage": {"paper_dir": {"ok": ok_paper, "detail": detail_paper}, "research_root": {"ok": ok_lab, "detail": detail_lab}, "health": health["storage"]},
        "last_heartbeat": _last_heartbeat(ops), "last_successful_cycle": session.get("last_cycle_at"), "degraded_components": degraded.degraded_view(ops.health),
        "components": health,
    }


def render_status_text(s: dict) -> str:
    def line(k: str, v) -> str:
        return f"  {k:<22} {v}"
    sess, man = s["paper_session"], s["manifest_status"]
    out = [f"APEX SYSTEM STATUS  ({s['system_version']}, {s['generated_at']})", "PAPER SESSION",
           line("session", f"{sess.get('session_id')}  [{sess['state']}]"), line("cycles / last cycle", f"{sess.get('cycles')} / {sess.get('last_cycle_at')}"),
           line("last heartbeat", s["last_heartbeat"]), "ACTIVE STRATEGY / MODEL",
           line("strategy / model", f"{s['active_strategy']['strategy_version']} / {s['active_model']['model_version']}"),
           line("manifest", f"{man['status']}  {man['manifest_hash'][:12] if man['manifest_hash'] else ''}")]
    out += [line("  failure", f) for f in man["failures"][:3]]
    out += ["PORTFOLIO / RISK", line("engine", s["portfolio_status"]["portfolio_engine"]["status"]),
            line("entries blocked by", s["risk_status"]["entries_blocked_by"] or "-"), line("trading must stop", s["risk_status"]["must_stop_trading"] or "-"),
            "DATA FEED", line("status", f"{s['data_feed_status']['status']} (last ok {s['data_feed_status']['last_success']})"),
            "RESEARCH", line("worker", f"{s['research_worker']['status']} (heartbeat {s['research_worker'].get('last_heartbeat')})"),
            line("queue", s["research_queue"]["tasks"]), line("model versions", s["model_versions_by_state"]),
            "SYSTEM", line("performance engine", s["performance_engine"]["status"]), line("base44", s["base44"]["status"]),
            line("storage", f"paper={s['storage']['paper_dir']['ok']} research={s['storage']['research_root']['ok']}"),
            line("degraded components", s["degraded_components"] or "none")]
    return "\n".join(out)
