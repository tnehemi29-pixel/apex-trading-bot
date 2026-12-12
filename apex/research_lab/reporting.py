"""Reporting categories and the (optional) Base44 research payload (spec section 32).

Three categories are kept apart everywhere:

    ACTIVE_PAPER         the FROZEN_ACTIVE model's paper portfolio (Phase 7 payload; key added there)
    SHADOW               hypothetical portfolios of SHADOW models
    HISTORICAL_RESEARCH  experiments, walk-forward / OOS results, reports, drift events

`build_research_payload` never contains ACTIVE_PAPER P&L, and every shadow row carries
`portfolio_type = SHADOW`; `assert_no_mixing` re-checks that before anything is sent.
The research endpoint is DEDICATED (`BASE44_RESEARCH_WEBHOOK_URL`) -- never the V1
portfolio endpoint nor the Phase 7 performance endpoint -- and research execution
never depends on it: `PerformanceSyncer.sync` (bounded retry, never raises) is reused.
"""

from __future__ import annotations

import json
import os
from typing import Any, Callable

from apex.performance.base44_sync import PerformanceSyncer, RetryPolicy
from apex.research_lab import run_store as rs
from apex.research_lab.common import GovernanceError, PortfolioType, to_plain
from apex.research_lab.context import GovernanceContext
from apex.research_lab.drift import ResearchEventStore
from apex.research_lab.shadow import shadow_performance

RESEARCH_SCHEMA = "apex-research-v1"
RESEARCH_WEBHOOK_URL_ENV = "BASE44_RESEARCH_WEBHOOK_URL"
_ACTIVE_PNL_KEYS = {"portfolio_snapshot", "daily_report", "trade_attribution", "strategy_attribution", "asset_attribution", "asset_class_attribution", "regime_attribution"}


def build_research_payload(ctx: GovernanceContext, events: ResearchEventStore | None = None) -> dict:
    experiments = []
    reports = []
    for e in ctx.experiments.all():
        experiments.append({"reporting_category": PortfolioType.HISTORICAL_RESEARCH.value, "experiment_id": e.experiment_id, "type": e.experiment_type, "status": e.status.value,
                            "decision": e.decision.value if e.decision else None, "hypothesis": e.hypothesis, "family": e.experiment_family_id,
                            "preregistration_hash": e.preregistration_hash, "candidate_model_version": e.candidate_model_version, "created_at": e.created_at})
        text = rs.ExperimentRunStore(ctx.runs_dir, e.experiment_id).read_text("report.md")
        if text:
            reports.append({"reporting_category": PortfolioType.HISTORICAL_RESEARCH.value, "experiment_id": e.experiment_id, "report_markdown": text})
    versions = [{"model_version": v.model_version, "strategy_id": v.strategy_id, "state": v.state.value, "parent_version": v.parent_version, "experiment_id": v.experiment_id,
                 "artifact_hash": v.artifact_hash, "feature_set_version": v.feature_set_version} for v in ctx.versions.all()]
    shadow = [shadow_performance(ctx.shadow, v.model_version) for v in ctx.versions.all() if ctx.shadow.observation_count(v.model_version)]
    promotions = []
    for strategy in sorted({v.strategy_id for v in ctx.versions.all()}):
        for r in ctx.manifests.history(strategy):
            promotions.append({"activation_id": r.activation_id, "kind": r.kind, "strategy_id": strategy, "model_version": r.manifest.model_version,
                               "previous_model_version": r.previous_model_version, "activated_at": r.manifest.activated_at, "approval": r.approval,
                               "note": "version history only; contains no portfolio P&L"})
    payload = {
        "schema_version": RESEARCH_SCHEMA, "source": "APEX-RESEARCH", "reporting_categories": [PortfolioType.HISTORICAL_RESEARCH.value, PortfolioType.SHADOW.value],
        "experiments": experiments, "model_versions": versions, "research_reports": reports, "drift_events": (events or ResearchEventStore(ctx.root / "research_events.jsonl")).all(),
        "shadow_performance": shadow, "promotion_history": promotions,
    }
    payload = to_plain(payload)
    assert_no_mixing(payload)
    json.dumps(payload, allow_nan=False)
    return payload


def assert_no_mixing(payload: dict) -> None:
    """Fails loudly if a research payload could make research/shadow data look like the active paper portfolio."""
    if PortfolioType.ACTIVE_PAPER.value in payload.get("reporting_categories", []):
        raise GovernanceError("a research payload must not claim the ACTIVE_PAPER category")
    leaked = _ACTIVE_PNL_KEYS & set(payload)
    if leaked:
        raise GovernanceError(f"research payload contains active-portfolio keys {sorted(leaked)}")
    for row in payload.get("shadow_performance", []):
        if row.get("portfolio_type") != PortfolioType.SHADOW.value:
            raise GovernanceError("every shadow performance row must carry portfolio_type=SHADOW")
    for row in payload.get("experiments", []) + payload.get("research_reports", []):
        if row.get("reporting_category") != PortfolioType.HISTORICAL_RESEARCH.value:
            raise GovernanceError("experiment/report rows must be categorized HISTORICAL_RESEARCH")


def research_transport(policy: RetryPolicy | None = None) -> Callable[[dict], Any]:
    """Posts to the DEDICATED research endpoint (shared auth scheme). Raises Base44ConfigError if unset; never falls back to another URL."""
    import requests

    from apex.execution.base44_webhook import Base44ConfigError, _auth_headers

    timeout = (policy or RetryPolicy()).request_timeout_seconds

    def send(payload: dict):
        url = os.environ.get(RESEARCH_WEBHOOK_URL_ENV)
        if not url:
            raise Base44ConfigError(f"{RESEARCH_WEBHOOK_URL_ENV} is not set; research data is never sent to the V1 or performance endpoints")
        return requests.post(url, json=payload, headers=_auth_headers(), timeout=timeout)

    return send


def make_research_syncer(policy: RetryPolicy | None = None, transport: Callable[[dict], Any] | None = None, outbox_path=None) -> PerformanceSyncer:
    return PerformanceSyncer(transport or research_transport(policy), policy, outbox_path=outbox_path)
