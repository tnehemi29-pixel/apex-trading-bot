"""Base44 reporting integration with strict category separation (Phase 9, sections 21-22).

Four categories, never mixed in one record or one payload section:
    ACTIVE_PAPER         the FROZEN_ACTIVE model's paper portfolio (prospective, simulated)
    SHADOW               hypothetical portfolios of SHADOW models
    HISTORICAL_RESEARCH  historical / walk-forward / OOS RESULTS (retrospective; never prospective)
    RESEARCH_EXPERIMENT  experiments, their status, validation results, reports, drift events, model versions, promotion history

Every outbound record carries: reporting_category, timestamp, system_version, and (where applicable) experiment_id and
strategy_version. `validate_payload` is the machine-checkable contract a receiving Base44 endpoint can rely on.

The external research endpoint may not exist yet: everything goes through the `ResearchSink` interface, so it is either
delivered (`Base44ResearchSink`), spooled locally (`LocalOutboxSink`), or dropped (`NullSink`) -- and a failure NEVER blocks
local operation (`dispatch` never raises).
"""

from __future__ import annotations

import json
from enum import Enum
from pathlib import Path
from typing import Any, Callable, Protocol

import pandas as pd

from apex.ops.audit import AuditEventType
from apex.ops.context import SYSTEM_VERSION, OpsContext
from apex.performance.base44_sync import PerformanceSyncer, RetryPolicy, SyncResult
from apex.research_lab import run_store as rs
from apex.research_lab.common import GovernanceError, to_plain
from apex.research_lab.drift import ResearchEventStore
from apex.research_lab.reporting import research_transport
from apex.research_lab.shadow import shadow_performance

SCHEMA_VERSION = "apex-reporting-v2"


class ReportingCategory(str, Enum):
    ACTIVE_PAPER = "ACTIVE_PAPER"  # a paper session of the frozen-active model that is NOT a prospective observation (development, rehearsal, simulation)
    PROSPECTIVE_PAPER = "PROSPECTIVE_PAPER"  # Phase 11: a session of a prospective deployment on a real data provider, observed as it happened
    SHADOW = "SHADOW"
    HISTORICAL_RESEARCH = "HISTORICAL_RESEARCH"
    RESEARCH_EXPERIMENT = "RESEARCH_EXPERIMENT"


#: fields that only an ACTIVE_PAPER record may carry: they would make research/shadow numbers look like portfolio numbers
PORTFOLIO_ONLY_KEYS = {"equity", "portfolio_equity", "daily_pnl", "portfolio_snapshot", "cash", "gross_exposure", "net_exposure", "open_positions", "portfolio_pnl"}
#: Phase 10: the period a record's numbers belong to. HISTORICAL_RESEARCH splits into walk-forward (HISTORICAL_BACKTEST) and locked-OOS (OUT_OF_SAMPLE) so
#: the two are never one series; PROSPECTIVE_PAPER is the evidence class of ACTIVE_PAPER records (the paper portfolio traded forward in time).
PERIOD_TYPES = {"ACTIVE_PAPER": {"ACTIVE_PAPER"}, "PROSPECTIVE_PAPER": {"PROSPECTIVE_PAPER"}, "SHADOW": {"SHADOW"}, "HISTORICAL_RESEARCH": {"HISTORICAL_BACKTEST", "OUT_OF_SAMPLE"}, "RESEARCH_EXPERIMENT": {"RESEARCH_METADATA"}}
_DEFAULT_PERIOD = {"ACTIVE_PAPER": "ACTIVE_PAPER", "PROSPECTIVE_PAPER": "PROSPECTIVE_PAPER", "SHADOW": "SHADOW", "HISTORICAL_RESEARCH": "HISTORICAL_BACKTEST", "RESEARCH_EXPERIMENT": "RESEARCH_METADATA"}
EVIDENCE = {ReportingCategory.ACTIVE_PAPER: "PAPER_NON_PROSPECTIVE", ReportingCategory.PROSPECTIVE_PAPER: "PROSPECTIVE_PAPER", ReportingCategory.SHADOW: "HYPOTHETICAL_SHADOW", ReportingCategory.HISTORICAL_RESEARCH: "HISTORICAL_BACKTEST",
            ReportingCategory.RESEARCH_EXPERIMENT: "RESEARCH_METADATA"}


def envelope(ops: OpsContext, category: ReportingCategory, kind: str, experiment_id: str | None = None, strategy_version: str | None = None,
             period_type: str | None = None, **body: Any) -> dict:
    rec = {"reporting_category": category.value, "kind": kind, "timestamp": pd.Timestamp(ops.clock()).isoformat(), "system_version": SYSTEM_VERSION,
           "evidence_class": EVIDENCE[category], "period_type": period_type or _DEFAULT_PERIOD[category.value], **body}
    if experiment_id is not None:
        rec["experiment_id"] = experiment_id
    if strategy_version is not None:
        rec["strategy_version"] = strategy_version
    if category == ReportingCategory.SHADOW:
        rec["portfolio_type"] = "SHADOW"
    return to_plain(rec)


def validate_payload(payload: dict) -> None:
    """The contract. Raises GovernanceError on any violation of category separation or a missing mandatory field."""
    records = payload.get("records")
    if not isinstance(records, list):
        raise GovernanceError("payload must contain a `records` list")
    for r in records:
        cat = r.get("reporting_category")
        if cat not in {c.value for c in ReportingCategory}:
            raise GovernanceError(f"record has invalid reporting_category {cat!r}")
        for f in ("timestamp", "system_version", "kind", "evidence_class"):
            if not r.get(f):
                raise GovernanceError(f"{cat}/{r.get('kind')}: missing mandatory field {f!r}")
        if r.get("period_type") not in PERIOD_TYPES[cat]:
            raise GovernanceError(f"{cat}/{r.get('kind')}: period_type {r.get('period_type')!r} is not one of {sorted(PERIOD_TYPES[cat])} (periods are never combined into one series)")
        if r["evidence_class"] != EVIDENCE[ReportingCategory(cat)]:
            raise GovernanceError(f"{cat} records must have evidence_class {EVIDENCE[ReportingCategory(cat)]}, got {r['evidence_class']!r} (historical or shadow results cannot be labeled prospective)")
        if cat not in (ReportingCategory.ACTIVE_PAPER.value, ReportingCategory.PROSPECTIVE_PAPER.value):
            leaked = PORTFOLIO_ONLY_KEYS & set(r)
            if leaked:
                raise GovernanceError(f"{cat}/{r.get('kind')} carries portfolio-only field(s) {sorted(leaked)}")
        if cat == ReportingCategory.SHADOW.value and r.get("portfolio_type") != "SHADOW":
            raise GovernanceError("shadow records must carry portfolio_type=SHADOW")
        if cat in (ReportingCategory.RESEARCH_EXPERIMENT.value, ReportingCategory.HISTORICAL_RESEARCH.value) and r["kind"] in ("experiment", "validation_result", "research_report", "historical_result") \
                and not r.get("experiment_id"):
            raise GovernanceError(f"{cat}/{r['kind']} must carry experiment_id")
        if cat in (ReportingCategory.ACTIVE_PAPER.value, ReportingCategory.PROSPECTIVE_PAPER.value) and not r.get("strategy_version"):
            raise GovernanceError(f"{cat} records must carry strategy_version")
    try:
        json.dumps(payload, allow_nan=False)
    except (TypeError, ValueError) as exc:
        raise GovernanceError(f"payload is not strict JSON: {exc}") from exc


def wrap(ops: OpsContext, records: list[dict]) -> dict:
    payload = {"schema_version": SCHEMA_VERSION, "timestamp": pd.Timestamp(ops.clock()).isoformat(), "system_version": SYSTEM_VERSION, "records": records}
    validate_payload(payload)
    return payload


# ====================================================================== builders
def paper_category(session: dict | None) -> ReportingCategory:
    """Which paper category a session's records belong to: decided by the session's OWN recorded period_type, never inferred from the data."""
    return ReportingCategory.PROSPECTIVE_PAPER if (session or {}).get("period_type") == "PROSPECTIVE_PAPER" else ReportingCategory.ACTIVE_PAPER


def active_paper_records(ops: OpsContext, performance_payload: dict, session: dict | None) -> list[dict]:
    """Wraps a Phase 7 performance payload (labeled ACTIVE_PAPER by the analytics layer) with the envelope and session provenance; a prospective session's
    payload is relabeled PROSPECTIVE_PAPER so the two are never confusable."""
    if performance_payload.get("reporting_category") != "ACTIVE_PAPER":
        raise GovernanceError("only an ACTIVE_PAPER performance payload can be published as a paper record")
    cat = paper_category(session)
    if cat == ReportingCategory.PROSPECTIVE_PAPER:
        performance_payload = {**performance_payload, "reporting_category": "PROSPECTIVE_PAPER"}
    sv = (session or {}).get("strategy_version") or (performance_payload.get("provenance", {}).get("strategy_versions") or [None])[0]
    return [envelope(ops, cat, "performance", strategy_version=sv or "UNKNOWN", session=session, performance=performance_payload)]


def research_records(ops: OpsContext) -> list[dict]:
    gov = ops.gov
    out: list[dict] = []
    for e in gov.experiments.all():
        store = rs.ExperimentRunStore(gov.runs_dir, e.experiment_id)
        out.append(envelope(ops, ReportingCategory.RESEARCH_EXPERIMENT, "experiment", e.experiment_id, e.parent_strategy_version, status=e.status.value, decision=e.decision.value if e.decision else None,
                            hypothesis=e.hypothesis, experiment_type=e.experiment_type, family=e.experiment_family_id, preregistration_hash=e.preregistration_hash,
                            candidate_model_version=e.candidate_model_version, created_at=e.created_at))
        dec = store.try_read(rs.STAGE_DECISION)
        if dec:
            out.append(envelope(ops, ReportingCategory.RESEARCH_EXPERIMENT, "validation_result", e.experiment_id, e.parent_strategy_version, decision=dec["decision"],
                                reason=dec.get("reason"), criteria=dec.get("criteria"), sufficiency=dec.get("sufficiency")))
        comp = store.try_read(rs.STAGE_COMPARISON)
        if comp:  # walk-forward / OOS numbers are HISTORICAL_RESEARCH, explicitly not prospective
            oos = store.try_read(rs.STAGE_OOS) or {}
            out.append(envelope(ops, ReportingCategory.HISTORICAL_RESEARCH, "historical_result", e.experiment_id, e.parent_strategy_version, period_type="HISTORICAL_BACKTEST",
                                note="retrospective walk-forward evaluation; not prospective paper performance",
                                baseline={k: comp["baseline"].get(k) for k in ("net_return", "sharpe", "max_drawdown", "trade_count")},
                                challenger={k: comp["challenger"].get(k) for k in ("net_return", "sharpe", "max_drawdown", "trade_count")}))
            if oos.get("status") == "OK":  # the locked-OOS numbers are a SEPARATE record, never merged into the walk-forward series
                out.append(envelope(ops, ReportingCategory.HISTORICAL_RESEARCH, "oos_result", e.experiment_id, e.parent_strategy_version, period_type="OUT_OF_SAMPLE",
                                    note="single-shot locked out-of-sample evaluation; retrospective, not prospective paper performance",
                                    net_return={a: (oos.get(a) or {}).get("net_return") for a in ("baseline", "challenger")}))
        text = store.read_text("report.md")
        if text:
            out.append(envelope(ops, ReportingCategory.RESEARCH_EXPERIMENT, "research_report", e.experiment_id, e.parent_strategy_version, report_markdown=text))
    for v in gov.versions.all():
        out.append(envelope(ops, ReportingCategory.RESEARCH_EXPERIMENT, "model_version", v.experiment_id, None, model_version=v.model_version, strategy_id=v.strategy_id, state=v.state.value,
                            parent_version=v.parent_version, artifact_hash=v.artifact_hash, history=[(h["to"], h["at"]) for h in v.history]))
        if gov.shadow.observation_count(v.model_version):
            perf = shadow_performance(gov.shadow, v.model_version)
            out.append(envelope(ops, ReportingCategory.SHADOW, "shadow_result", v.experiment_id, None, model_version=v.model_version, observations=perf.get("observations"),
                                shadow_return=perf.get("total_return"), shadow_max_drawdown=perf.get("max_drawdown"), note="hypothetical; not portfolio performance"))
    for strategy in sorted({v.strategy_id for v in gov.versions.all()}):
        for r in gov.manifests.history(strategy):
            out.append(envelope(ops, ReportingCategory.RESEARCH_EXPERIMENT, "promotion_history", r.approval.get("experiment_id"), r.manifest.strategy_version, activation_id=r.activation_id,
                                activation_kind=r.kind, model_version=r.manifest.model_version, previous_model_version=r.previous_model_version, activated_at=r.manifest.activated_at,
                                approver_name=r.approval.get("approver_name") or r.approval.get("approver"), new_active_hash=r.approval.get("new_active_hash"),
                                previous_active_hash=r.approval.get("previous_active_hash"), candidate_hash=r.approval.get("candidate_hash")))
    for ev in ResearchEventStore(gov.root / "research_events.jsonl").all():
        out.append(envelope(ops, ReportingCategory.RESEARCH_EXPERIMENT, "drift_event", None, None, event_id=ev["event_id"], trigger_type=ev["trigger_type"], severity=ev["severity"],
                            target=ev["target"], active_strategy_modified=False))
    return out


# ====================================================================== sinks
class ResearchSink(Protocol):
    def send(self, payload: dict) -> SyncResult: ...


class Base44ResearchSink:
    """Delivers to the DEDICATED research endpoint (BASE44_RESEARCH_WEBHOOK_URL) with bounded retry; never raises."""

    def __init__(self, policy: RetryPolicy | None = None, transport: Callable[[dict], Any] | None = None, outbox: Path | None = None, sleep=None) -> None:
        kw: dict[str, Any] = {"outbox_path": outbox}
        if sleep is not None:
            kw["sleep"] = sleep
        self._syncer = PerformanceSyncer(transport or research_transport(policy), policy, **kw)

    def send(self, payload: dict) -> SyncResult:
        return self._syncer.sync(payload)


class LocalOutboxSink:
    """Clean stub for a not-yet-deployed endpoint: append the validated payload to a local JSONL file."""

    def __init__(self, path: Path) -> None:
        self.path = Path(path)

    def send(self, payload: dict) -> SyncResult:
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with open(self.path, "a", encoding="utf-8") as f:
                f.write(json.dumps(payload, allow_nan=False) + "\n")
            return SyncResult("SPOOLED", 1)
        except OSError as exc:
            return SyncResult("FAILED", 1, f"{type(exc).__name__}")


class NullSink:
    def send(self, payload: dict) -> SyncResult:
        return SyncResult("NOT_CONFIGURED", 0, "no sink configured")


def dispatch(ops: OpsContext, sink: ResearchSink, payload: dict) -> SyncResult:
    """Validate, send, audit, update health. NEVER raises: Base44 being down cannot block local operation."""
    try:
        validate_payload(payload)
        res = sink.send(payload)
    except Exception as exc:  # contract violation or a misbehaving sink: recorded, not propagated
        res = SyncResult("FAILED", 0, f"{type(exc).__name__}: {exc}"[:200])
    cats = sorted({str(r.get("reporting_category")) for r in payload.get("records", []) if isinstance(r, dict)})
    ops.audit.record(AuditEventType.BASE44_SYNC, "base44_sync", SYSTEM_VERSION, {"categories": cats, "records": len(payload.get("records", []))},
                     {"status": res.status, "attempts": res.attempts, "error": res.error}, "INFO" if res.status in ("SYNCED", "SPOOLED", "NOT_CONFIGURED") else "WARNING")
    if res.status in ("SYNCED", "SPOOLED"):
        ops.health.report_success("base44_sync")
    elif res.status == "NOT_CONFIGURED":
        ops.health.disable("base44_sync", "no endpoint configured")
    else:
        ops.health.report_error("base44_sync", res.error or "sync failed")
    return res
