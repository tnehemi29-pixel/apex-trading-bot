"""Read-only view of the research worker's persisted state (no import of the worker itself: keeps status/diagnostics decoupled)."""

from __future__ import annotations

import json

from apex.ops.context import OpsContext


def worker_summary(ops: OpsContext) -> dict:
    d = ops.ops_dir / "worker"
    out = {"status": "NOT_STARTED", "worker_id": None, "last_heartbeat": None, "current_task": None, "current_stage": None, "last_completed_task": None, "error_state": None,
           "health": ops.health.snapshot()["research_worker"]}
    for p in sorted(d.glob("*.json")) if d.exists() else []:
        if p.name.endswith("_events.json"):
            continue
        try:
            st = json.loads(p.read_text())["state"]
        except (OSError, json.JSONDecodeError, KeyError):
            return {**out, "status": "STATE_CORRUPT"}
        out.update({k: st.get(k) for k in ("status", "worker_id", "last_heartbeat", "current_task", "current_stage", "last_completed_task", "error_state")})
    return out
