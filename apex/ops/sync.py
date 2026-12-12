"""Automated daily Base44 sync with a durable queue and bounded retry (Phase 10, sections 32-33).

Five jobs per completed session -- portfolio, performance, research, system status, daily report -- each with an idempotency key
(`<kind>:<session_id>:<date>`), so a duplicate request (a restart, a re-run of the close) never delivers twice. Every job is QUEUED first (durable, before any
network call) and then delivered by `flush`; if Base44 is unavailable the job simply stays queued for the next flush. Nothing here raises into the
paper session and nothing waits on Base44 to make a trading decision or to close the session: Base44 is a reporting destination, never a source of truth.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import pandas as pd

from apex.ops import reporting_ops as R
from apex.ops.audit import AuditEventType
from apex.ops.context import SYSTEM_VERSION, OpsContext
from apex.ops.metrics import OperationalMetrics
from apex.ops.secrets import redact
from apex.ops.status import build_system_status
from apex.performance.base44_sync import PerformanceSyncer, build_performance_payload
from apex.performance.common import jsonable
from apex.research_lab.common import canonical_json

JOB_KINDS = ("portfolio", "performance", "trading_activity", "research", "system_status", "daily_report")


class PerformanceSink:
    """Adapts the Phase 7 `PerformanceSyncer` (dedicated performance endpoint) to the `ResearchSink` interface."""

    def __init__(self, syncer: PerformanceSyncer) -> None:
        self._s = syncer

    def send(self, payload: dict):
        return self._s.sync(payload)


class SyncQueue:
    """Append-only JSONL: QUEUED / DELIVERED / ATTEMPT / EXPIRED events keyed by idempotency key. `compact` rewrites it bounded."""

    def __init__(self, path: Path, env: Any = None) -> None:
        self.path = Path(path)
        self._env = env

    def _events(self) -> list[dict]:
        if not self.path.exists():
            return []
        out = []
        for line in self.path.read_text(encoding="utf-8").splitlines():
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError:
                continue  # a torn tail from a crash mid-append: the job was not durably queued, and will be re-queued by the close
        return out

    def _append(self, rec: dict) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.path, "a", encoding="utf-8") as f:
            f.write(canonical_json(rec) + "\n")
            f.flush()
            os.fsync(f.fileno())

    def state(self) -> dict[str, dict]:
        st: dict[str, dict] = {}
        for e in self._events():
            k = e["key"]
            if e["event"] == "QUEUED":
                st.setdefault(k, {"payload": e["payload"], "status": "PENDING", "attempts": 0, "kind": e["kind"], "error": None})
            elif k in st:
                if e["event"] == "DELIVERED":
                    st[k]["status"] = "DELIVERED"
                elif e["event"] == "EXPIRED":
                    st[k]["status"] = "EXPIRED"
                elif e["event"] == "ATTEMPT":
                    st[k]["attempts"] += 1
                    st[k]["error"] = e.get("error")
        return st

    def enqueue(self, key: str, kind: str, payload: dict) -> bool:
        """False (and no write) if the key is already queued or delivered: sync requests are idempotent."""
        if key in self.state():
            return False
        self._append({"event": "QUEUED", "key": key, "kind": kind, "payload": payload})
        return True

    def pending(self) -> list[tuple[str, dict]]:
        return [(k, v) for k, v in self.state().items() if v["status"] == "PENDING"]

    def mark(self, key: str, event: str, **extra: Any) -> None:
        if isinstance(extra.get("error"), str):
            extra["error"] = redact(extra["error"], self._env)  # a sink's error text can quote the endpoint and key: never persist them
        self._append({"event": event, "key": key, **extra})

    def compact(self, keep_delivered: int = 200, max_pending: int = 500) -> int:
        """Bound the file: drop old delivered payloads (keeping their keys for idempotency), expire the oldest pending beyond `max_pending`. Returns pending count."""
        st = self.state()
        pend = [k for k, v in st.items() if v["status"] == "PENDING"]
        expired = pend[:-max_pending] if len(pend) > max_pending else []
        delivered = [k for k, v in st.items() if v["status"] == "DELIVERED"]
        drop = set(delivered[:-keep_delivered] if len(delivered) > keep_delivered else [])
        lines = []
        for k, v in st.items():
            if k in drop:
                lines.append({"event": "QUEUED", "key": k, "kind": v["kind"], "payload": {}})
                lines.append({"event": "DELIVERED", "key": k})
            elif k in expired:
                lines.append({"event": "QUEUED", "key": k, "kind": v["kind"], "payload": {}})
                lines.append({"event": "EXPIRED", "key": k})
            else:
                lines.append({"event": "QUEUED", "key": k, "kind": v["kind"], "payload": v["payload"]})
                if v["status"] in ("DELIVERED", "EXPIRED"):
                    lines.append({"event": v["status"], "key": k})
                lines += [{"event": "ATTEMPT", "key": k, "error": v["error"]}] * v["attempts"]
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text("".join(canonical_json(x) + "\n" for x in lines), encoding="utf-8")
        os.replace(tmp, self.path)
        return len([k for k, v in st.items() if v["status"] == "PENDING" and k not in expired])


class DailySync:
    def __init__(self, ops: OpsContext, sinks: dict[str, Any] | Any | None = None, queue: SyncQueue | None = None, metrics: OperationalMetrics | None = None) -> None:
        self.ops = ops
        self.sinks = sinks if isinstance(sinks, dict) else {k: sinks for k in JOB_KINDS}
        self.queue = queue or SyncQueue(ops.ops_dir / "sync_queue.jsonl", ops.env)
        self.metrics = metrics

    @property
    def configured(self) -> bool:
        return any(s is not None and not isinstance(s, R.NullSink) for s in self.sinks.values())

    # ------------------------------------------------------------------ payloads (built from persisted records)
    def build_jobs(self, rt: Any, result: Any, daily: dict, daily_text: str, date: str) -> dict[str, dict]:
        ops, sess = self.ops, rt.session
        session = {"session_id": sess.session_id, "strategy_version": sess.strategy_version, "model_version": sess.model_version, "config_version": sess.config_version,
                   "state": rt.state.value, "period_type": sess.period_type, "release_version": sess.release_version, "code_version": sess.code_version,
                   "active_manifest_hash": sess.active_manifest_hash, "config_hash": sess.config_hash, "data_provider": sess.data_provider}
        cat = R.paper_category(session)
        perf = build_performance_payload(result, date)
        jobs: dict[str, dict] = {}
        snap = perf.get("portfolio_snapshot")
        jobs["portfolio"] = R.wrap(ops, [R.envelope(ops, cat, "portfolio", strategy_version=sess.strategy_version, session=session, date=date,
                                                    portfolio_snapshot=snap, open_positions=daily.get("open_positions", []), trades=perf.get("trade_attribution", []),
                                                    risk_events=perf.get("risk_events", []))])
        jobs["performance"] = R.wrap(ops, R.active_paper_records(ops, perf, session))
        jobs["trading_activity"] = R.wrap(ops, [R.envelope(ops, cat, "trading_activity", strategy_version=sess.strategy_version, session=session, date=date,
                                                            trades=perf.get("trade_attribution", []), trade_count_today=len(perf.get("trade_attribution", [])),
                                                            open_positions=daily.get("open_positions", []))])
        jobs["research"] = R.wrap(ops, R.research_records(ops))
        jobs["system_status"] = R.wrap(ops, [R.envelope(ops, cat, "system_status", strategy_version=sess.strategy_version, session=session, date=date,
                                                        status=jsonable(build_system_status(ops)))])
        jobs["daily_report"] = R.wrap(ops, [R.envelope(ops, cat, "daily_report", strategy_version=sess.strategy_version, session=session, date=date,
                                                       structured=daily, text=daily_text)])
        return jobs

    def enqueue_session(self, rt: Any, result: Any, daily: dict, daily_text: str, date: str) -> dict:
        jobs = self.build_jobs(rt, result, daily, daily_text, date)
        new = 0
        for kind, payload in jobs.items():
            new += int(self.queue.enqueue(f"{kind}:{rt.session.session_id}:{date}", kind, payload))
        return {"jobs": len(jobs), "newly_queued": new}

    # ------------------------------------------------------------------ delivery
    def flush(self, max_jobs: int | None = None) -> dict:
        """Try every pending job once (the sink applies its own bounded retry). Never raises. Returns counts."""
        delivered = failed = deferred = 0
        unconfigured: set[int] = set()  # sinks that answered NOT_CONFIGURED in this flush: their remaining jobs are deferred without another attempt / audit record
        for i, (key, item) in enumerate(self.queue.pending()):
            if max_jobs is not None and i >= max_jobs:
                break
            sink = self.sinks.get(item["kind"]) or R.NullSink()
            if id(sink) in unconfigured or isinstance(sink, R.NullSink):
                deferred += 1
                self.ops.health.disable("base44_sync", "no reporting endpoint configured; jobs stay queued")
                continue
            self.ops.health.enable("base44_sync")  # a configured sink is being used: (re-)enable the component if it was disabled for lack of one
            try:
                if self.metrics:
                    with self.metrics.timer("base44"):
                        res = R.dispatch(self.ops, sink, item["payload"])
                else:
                    res = R.dispatch(self.ops, sink, item["payload"])
            except Exception as exc:  # noqa: BLE001 -- defence in depth: dispatch itself never raises
                self.queue.mark(key, "ATTEMPT", error=f"{type(exc).__name__}")
                failed += 1
                continue
            if res.status in ("SYNCED", "SPOOLED"):
                self.queue.mark(key, "DELIVERED", status=res.status)
                delivered += 1
            elif res.status == "NOT_CONFIGURED":
                unconfigured.add(id(sink))
                deferred += 1
                self.ops.health.disable("base44_sync", "no reporting endpoint configured; jobs stay queued")  # no endpoint configured: stays queued (bounded by compact) so it goes out when one is
            else:
                self.queue.mark(key, "ATTEMPT", error=res.error)
                failed += 1
        left = self.queue.compact()
        return {"delivered": delivered, "failed": failed, "deferred": deferred, "pending": left}

    def sync_session(self, rt: Any, result: Any, daily: dict, daily_text: str, date: str) -> dict:
        info = self.enqueue_session(rt, result, daily, daily_text, date)
        flushed = self.flush()
        self.ops.audit.record_once(AuditEventType.BASE44_SYNC, "daily_sync", SYSTEM_VERSION, {"session_id": rt.session.session_id, "date": date, "phase": "daily"}, {**info, **flushed})
        return {**info, **flushed, "checked_at": pd.Timestamp(self.ops.clock()).isoformat()}
