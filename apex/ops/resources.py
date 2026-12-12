"""Soak monitoring of a long-running prospective deployment (Phase 11, section 30).

One record per closed session in `prospective/resources.jsonl`: process memory, storage, the event log, the Base44 sync queue and the research queue. `assess` looks at how each
series GROWS between sessions. Bounded growth is expected (the ledgers are append-only: linear growth is the design); what it flags is growth that ACCELERATES, memory that keeps
climbing, and a disk that will not hold the rest of the run. Operational observation only: it changes nothing about trading and never uses trading results.
"""

from __future__ import annotations

import resource
import shutil
import sys
from pathlib import Path
from typing import Any

import pandas as pd

from apex.ops.context import OpsContext
from apex.research_lab.common import JsonlStore, to_plain

SERIES = ("rss_mb", "storage_bytes", "audit_events", "sync_queue_records", "sync_queue_pending", "research_queue_records", "research_events", "incidents")
MIN_SESSIONS = 5  # fewer samples than this say nothing about a trend
ACCELERATION = 2.0  # the mean per-session increment of the second half vs the first
MEMORY_GROWTH = 1.5  # last vs first process RSS, and monotone, is a leak suspicion
MIN_FREE_BYTES = 500 * 1024 * 1024
PLANNED_SESSIONS = 250  # about a trading year: the disk must be able to hold the growth observed so far, extended to this


def _lines(p: Path) -> int:
    return sum(1 for _ in p.open("rb")) if p.exists() else 0


def _tree_bytes(root: Path) -> int:
    return sum(f.stat().st_size for f in root.rglob("*") if f.is_file() and not f.is_symlink())


def _rss_mb() -> float:
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return round(peak / (1024 * 1024 if sys.platform == "darwin" else 1024), 2)  # macOS reports bytes, Linux kilobytes


def snapshot(ops: OpsContext, session_id: str, date: str, system: Any = None) -> dict:
    pend = len(system.sync.queue.pending()) if system is not None else None
    return {"session_id": session_id, "date": date, "at": pd.Timestamp(ops.clock()).isoformat(), "rss_mb": _rss_mb(), "storage_bytes": _tree_bytes(ops.root),
            "disk_free_bytes": shutil.disk_usage(ops.root).free, "audit_events": _lines(ops.ops_dir / "audit.jsonl"),
            "sync_queue_records": _lines(ops.ops_dir / "sync_queue.jsonl"), "sync_queue_pending": pend if pend is not None else 0,
            "research_queue_records": _lines(ops.gov.root / "research_queue.jsonl"), "research_events": _lines(ops.gov.root / "research_events.jsonl"),
            "incidents": _lines(ops.root / "prospective" / "incidents.jsonl")}


def record(ops: OpsContext, session_id: str, date: str, system: Any = None) -> dict:
    store = JsonlStore(ops.root / "prospective" / "resources.jsonl")
    for r in store.read_all():
        if r["session_id"] == session_id:
            return r
    row = to_plain(snapshot(ops, session_id, date, system))
    store.append(row)
    return row


def assess(rows: list[dict], min_free_bytes: int = MIN_FREE_BYTES, planned_sessions: int = PLANNED_SESSIONS) -> dict:
    """Trend verdicts per series: OK / GROWTH_ACCELERATING / MEMORY_GROWING / INSUFFICIENT_DATA, and the disk-headroom projection."""
    n = len(rows)
    out: dict[str, Any] = {"sessions": n, "series": {}, "concerns": []}
    for k in SERIES:
        v = [float(r[k]) for r in rows if r.get(k) is not None]
        if len(v) < MIN_SESSIONS:
            out["series"][k] = {"status": "INSUFFICIENT_DATA", "samples": len(v), "latest": v[-1] if v else None}
            continue
        inc = [b - a for a, b in zip(v, v[1:])]
        half = len(inc) // 2
        first, second = sum(inc[:half]) / max(1, half), sum(inc[half:]) / max(1, len(inc) - half)
        status = "OK"
        if k == "rss_mb":
            if v[-1] > v[0] * MEMORY_GROWTH and all(b >= a for a, b in zip(v, v[1:])):
                status = "MEMORY_GROWING"
        elif first > 0 and second > first * ACCELERATION and second - first > 0:
            status = "GROWTH_ACCELERATING"
        out["series"][k] = {"status": status, "samples": len(v), "latest": v[-1], "mean_increment_first_half": round(first, 3), "mean_increment_second_half": round(second, 3)}
        if status != "OK":
            out["concerns"].append(f"{k}: {status}")
    if rows:
        free = float(rows[-1]["disk_free_bytes"])
        per = (rows[-1]["storage_bytes"] - rows[0]["storage_bytes"]) / max(1, n - 1) if n > 1 else None
        remaining = max(0, planned_sessions - n)
        proj = None if per is None else per * remaining
        out["disk"] = {"free_bytes": free, "storage_per_session_bytes": per, "projected_growth_to_plan_bytes": proj,
                       "status": "LOW" if free < min_free_bytes or (proj is not None and proj > free) else "OK"}
        if out["disk"]["status"] == "LOW":
            out["concerns"].append("disk: free space is below the minimum or cannot hold the projected growth")
    return out
