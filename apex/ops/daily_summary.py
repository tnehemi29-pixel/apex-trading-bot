"""Daily operational summary (Phase 9, section 24): TRADING, RISK, RESEARCH, SYSTEM, MODEL STATUS, DATA QUALITY, and (when a Phase 7
performance result is supplied) ACTIVE PAPER PERFORMANCE -- kept apart and concise enough for the automated email.
Built from the operational audit log, the research stores and the health registry, so every number is traceable to a record.
"""

from __future__ import annotations

from typing import Any

import pandas as pd

from apex.ops.audit import AuditEventType as A
from apex.ops.context import SYSTEM_VERSION, OpsContext
from apex.ops.status import STRATEGY_ID
from apex.research_lab.common import JsonlStore, ModelState


def _day(ts: str, tz: str = "America/New_York") -> str:
    return str(pd.Timestamp(ts).tz_convert(tz).date())


def build_daily_operational_summary(ops: OpsContext, date: str, performance: dict | None = None, strategy_id: str = STRATEGY_ID, session_id: str | None = None) -> dict:
    """`session_id`, when given, selects the session's own audit records (exact in simulations, whose wall clock is not the market date); otherwise the wall-clock day."""
    audit = [r for r in ops.audit.read() if (r["ids"].get("session_id") == session_id if session_id else _day(r["timestamp"]) == date)]
    count = lambda t: sum(1 for r in audit if r["event_type"] == t.value)  # noqa: E731
    events = ops.gov.root / "research_events.jsonl"
    drift_today = [e for e in JsonlStore(events).read_all() if _day(e["created_at"]) == date]
    versions = ops.gov.versions.all()
    active = ops.gov.versions.active_version(strategy_id)
    starts = [r for r in audit if r["event_type"] == A.SESSION_START.value]
    cycles = [r for r in audit if r["event_type"] == A.CYCLE_COMMIT.value]
    uptime = None
    if starts and cycles:
        uptime = (pd.Timestamp(cycles[-1]["timestamp"]) - pd.Timestamp(starts[0]["timestamp"])).total_seconds()
    return {
        "date": date, "system_version": SYSTEM_VERSION,
        "active_paper_performance": performance,
        "trading": {"cycles": len(cycles), "paper_orders": count(A.PAPER_ORDER), "paper_fills": count(A.PAPER_FILL), "position_changes": count(A.POSITION_CHANGE),
                    "entries_rejected": count(A.ENTRY_REJECTED)},
        "risk": {"warnings": count(A.RISK_WARNING), "halts": count(A.RISK_HALT), "invariant_violations": count(A.INVARIANT_VIOLATION)},
        "research": {"tasks": count(A.RESEARCH_TASK), "experiments_completed": count(A.EXPERIMENT_COMPLETED), "experiments_failed": count(A.EXPERIMENT_FAILED),
                     "drift_events": len(drift_today), "shadow_updates": count(A.SHADOW_UPDATE)},
        "model_status": {"active_model_version": active.model_version if active else None,
                         "candidates": {s.value: sum(1 for v in versions if v.state == s) for s in (ModelState.CANDIDATE, ModelState.VALIDATED, ModelState.SHADOW, ModelState.PROMOTION_PENDING)},
                         "promotion_events": count(A.PROMOTION_REQUEST) + count(A.PROMOTION_APPROVAL) + count(A.ROLLBACK)},
        "data_quality": {"outages": count(A.MARKET_DATA_OUTAGE), "recoveries": count(A.MARKET_DATA_RECOVERED), "data_feed_status": ops.health.snapshot()["data_feed"]["status"]},
        "system": {"uptime_seconds": uptime, "degraded_components": ops.health.degraded_components(), "recovery_events": count(A.SESSION_RECOVERY) + count(A.SYSTEM_RECOVERY),
                   "system_failures": count(A.SYSTEM_FAILURE), "base44_syncs": count(A.BASE44_SYNC)},
    }


def render_daily_operational_text(s: dict) -> str:
    p = s.get("active_paper_performance") or {}
    lines = [f"APEX DAILY OPERATIONS — {s['date']}  ({s['system_version']})", "ACTIVE PAPER PERFORMANCE"]
    if p.get("available"):
        lines.append(f"  equity {p['portfolio_equity']:,.2f}  daily P&L {p['daily_pnl']:+,.2f} ({p['daily_return']:+.2%})  drawdown {p['drawdown']:+.2%}")
    else:
        lines.append("  n/a (no performance section supplied or no snapshot for this date)")
    t, r, rs, sy, m, dq = s["trading"], s["risk"], s["research"], s["system"], s["model_status"], s["data_quality"]
    lines += ["TRADING", f"  cycles {t['cycles']}  orders {t['paper_orders']}  fills {t['paper_fills']}  position changes {t['position_changes']}  rejected entries {t['entries_rejected']}",
              "RISK", f"  warnings {r['warnings']}  halts {r['halts']}  invariant violations {r['invariant_violations']}",
              "RESEARCH", f"  experiments completed {rs['experiments_completed']}  failed {rs['experiments_failed']}  drift events {rs['drift_events']}  shadow updates {rs['shadow_updates']}",
              "MODEL STATUS", f"  active {m['active_model_version']}  candidates {m['candidates']}",
              "DATA QUALITY", f"  outages {dq['outages']}  recoveries {dq['recoveries']}  feed {dq['data_feed_status']}",
              "SYSTEM", f"  uptime {('%.0fs' % sy['uptime_seconds']) if sy['uptime_seconds'] is not None else 'n/a'}  degraded {sy['degraded_components'] or 'none'}  recovery events {sy['recovery_events']}"]
    return "\n".join(lines)


def attach_to_daily_snapshot(snapshot: Any, ops_summary: dict, provenance: dict | None) -> Any:
    """DailySnapshot is frozen; returns a copy with provenance + operational summary attached."""
    import dataclasses
    return dataclasses.replace(snapshot, operational=ops_summary, provenance=provenance)
