"""Base44 structured performance sync (spec section 27).

APEX stays the source of truth: this module only serializes a
`PerformanceResult` that was already computed from persisted local records,
and posts it. Base44 is a reporting destination.

Design decisions, stated plainly:
  * A DEDICATED endpoint. The URL comes from `BASE44_PERFORMANCE_WEBHOOK_URL`
    -- never from `BASE44_WEBHOOK_URL`, which is APEX-V1's real-account
    `ingestApexPortfolio` endpoint. Posting this SIMULATED intraday
    portfolio there would conflate two different portfolios on one
    dashboard. If the dedicated URL is not configured the sync reports
    NOT_CONFIGURED and does nothing (it never falls back to the V1 URL).
    The credential/auth-header scheme is shared with
    `apex.execution.base44_webhook` (same secret handling; the key is never
    logged or returned).
  * Every payload is labeled `simulated: true`, `source: APEX-INTRADAY-V1`.
  * Bounded retry: at most `RetryPolicy.max_attempts` attempts with capped
    exponential backoff; only network errors, HTTP 429 and 5xx are retried.
    `sync()` never raises -- an unavailable dashboard is logged, the payload
    is (optionally) appended to a local JSONL outbox, and local operation
    continues untouched. `sync_in_background()` runs the whole bounded
    procedure on a daemon thread when even that wait is unacceptable.
"""

from __future__ import annotations

import json
import logging
import os
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import pandas as pd

from apex.performance.common import jsonable
from apex.performance.daily import DailyPerformance, build_daily_performance, daily_performance_dict, render_daily_text
from apex.performance.engine import PerformanceResult

log = logging.getLogger(__name__)

SCHEMA_VERSION = "apex-intraday-performance-v1"
SOURCE = "APEX-INTRADAY-V1"
PERFORMANCE_WEBHOOK_URL_ENV = "BASE44_PERFORMANCE_WEBHOOK_URL"


def _metric_dict(result: PerformanceResult) -> dict:
    return {k: {"value": v.value, "status": v.status.value, "observation_count": v.observation_count, "period": v.period, "note": v.note}
            for k, v in result.metrics.items()}


def _attr_rows(result: PerformanceResult, dim: str) -> list[dict]:
    t = result.attribution.get(dim)
    if t is None:
        return []
    return [{
        "group": r.group, "position_count": r.position_count, "closed_count": r.closed_count, "net_pnl": r.net_pnl, "gross_pnl_mid": r.gross_pnl_mid,
        "fees": r.fees, "slippage": r.slippage, "return_contribution": r.return_contribution, "share_of_total_pnl": r.share_of_total_pnl,
        "win_rate": r.win_rate.value, "win_rate_status": r.win_rate.status.value, "profit_factor": r.profit_factor.value,
        "profit_factor_status": r.profit_factor.status.value, "low_sample": r.low_sample,
    } for r in t.rows]


def build_performance_payload(
    result: PerformanceResult, date: str | pd.Timestamp, daily: DailyPerformance | None = None, test: bool = False,
) -> dict:
    """One JSON-safe payload for one evaluation date. Deterministic for the same result/date."""
    d = pd.Timestamp(date).normalize()
    daily = daily or build_daily_performance(result, d)
    eq = result.equity.daily
    snapshot = None
    if d in eq.index:
        r = eq.loc[d]
        snapshot = {
            "date": str(d.date()), "equity": float(r["equity"]), "cash": float(r["cash"]), "gross_exposure": float(r["gross_exposure"]),
            "net_exposure": float(r["net_exposure"]), "daily_pnl": float(r["daily_pnl"]), "daily_return": float(r["daily_return"]),
            "cumulative_return": float(r["cumulative_return"]), "drawdown": float(r["drawdown"]), "open_position_count": int(r["open_position_count"]),
            "snapshot_timestamp": r["last_timestamp"],
        }
    pos = result.positions
    trades_today: list[dict] = []
    if len(pos):
        closed = pos[pos["status"] == "CLOSED"].copy()
        if len(closed):
            ed = closed["exit_timestamp"].dt.tz_convert(result.config.market_tz).dt.tz_localize(None).dt.normalize()
            for _, t in closed[ed == d].iterrows():
                trades_today.append({k: t[k] for k in (
                    "position_key", "ticker", "asset_class", "strategy_version", "model_version", "direction", "regime_at_entry", "regime_at_exit",
                    "entry_timestamp", "exit_timestamp", "entry_price", "exit_price", "quantity_closed", "gross_pnl_mid", "fees", "slippage", "net_pnl",
                    "return_pct", "holding_seconds", "exit_reason", "signal_strength", "confidence", "underlying", "contract_id", "expiration",
                    "strike", "option_type", "dte_at_entry", "dte_at_exit", "iv_at_entry", "iv_at_exit", "delta_at_entry", "delta_at_exit",
                    "research_label")})
    risk_events = [{"event_type": e.event_type.value, "timestamp": e.timestamp, "detail": e.detail, "alert": e.alert}
                   for e in result.events if e.alert or e.event_type.value == "NEW_MAX_DRAWDOWN"]
    payload = {
        "schema_version": SCHEMA_VERSION, "source": SOURCE, "simulated": True,
        "reporting_category": "ACTIVE_PAPER",  # Phase 8: never mixed with SHADOW / HISTORICAL_RESEARCH data
        "test": test, "portfolio_id": result.portfolio_id,
        "date": str(d.date()), "as_of": result.as_of, "idempotency_key": f"{result.portfolio_id}:{d.date()}:{result.as_of}",
        "portfolio_snapshot": snapshot, "performance_metrics": _metric_dict(result),
        "trade_attribution": trades_today, "strategy_attribution": _attr_rows(result, "strategy"), "asset_attribution": _attr_rows(result, "asset"),
        "asset_class_attribution": _attr_rows(result, "asset_class"), "regime_attribution": _attr_rows(result, "regime"),
        "risk_events": risk_events, "daily_report": {"structured": daily_performance_dict(daily), "text": render_daily_text(daily)},
        "cost_summary": {"gross_pnl_mid": result.costs.overall.gross_pnl_mid, "fees": result.costs.overall.fees, "slippage": result.costs.overall.slippage,
                         "net_pnl": result.costs.overall.net_pnl},
        "reconciliation": result.reconciliation, "integrity_ok": result.integrity_ok,
        "provenance": {"labels": sorted(result.metrics_by_research_label), "configuration_version": result.versions.get("configuration_version"),
                       "system_version": result.versions.get("system_version"), "strategy_versions": result.versions.get("strategy_versions"),
                       "model_versions": result.versions.get("model_versions")},
    }
    safe = jsonable(payload)
    json.dumps(safe, allow_nan=False)  # fails loudly if any NaN/inf/non-JSON value slipped through
    return safe


@dataclass(frozen=True)
class RetryPolicy:
    max_attempts: int = 3
    base_delay_seconds: float = 1.0
    max_delay_seconds: float = 8.0
    request_timeout_seconds: float = 10.0

    def delay(self, attempt: int) -> float:
        return min(self.max_delay_seconds, self.base_delay_seconds * (2 ** (attempt - 1)))


@dataclass(frozen=True)
class SyncResult:
    status: str  # SYNCED | FAILED | NOT_CONFIGURED
    attempts: int
    error: str | None = None
    http_status: int | None = None


Transport = Callable[[dict], Any]  # returns an object with .status_code


def default_transport(policy: RetryPolicy | None = None) -> Transport:
    """Posts to the DEDICATED performance endpoint. Raises Base44ConfigError if unset."""
    from apex.execution.base44_webhook import Base44ConfigError, _auth_headers
    import requests

    timeout = (policy or RetryPolicy()).request_timeout_seconds

    def send(payload: dict):
        url = os.environ.get(PERFORMANCE_WEBHOOK_URL_ENV)
        if not url:
            raise Base44ConfigError(f"{PERFORMANCE_WEBHOOK_URL_ENV} is not set; the performance sync never falls back to the V1 endpoint")
        return requests.post(url, json=payload, headers=_auth_headers(), timeout=timeout)

    return send


class PerformanceSyncer:
    def __init__(
        self, transport: Transport | None = None, policy: RetryPolicy | None = None, sleep: Callable[[float], None] = time.sleep,
        outbox_path: Path | None = None,
    ) -> None:
        self.policy = policy or RetryPolicy()
        self.transport = transport or default_transport(self.policy)
        self._sleep = sleep
        self.outbox_path = outbox_path

    def sync(self, payload: dict) -> SyncResult:
        from apex.execution.base44_webhook import Base44ConfigError

        last_error: str | None = None
        last_status: int | None = None
        attempts = 0
        try:
            for attempt in range(1, self.policy.max_attempts + 1):
                attempts = attempt
                try:
                    response = self.transport(payload)
                except Base44ConfigError as exc:
                    return SyncResult("NOT_CONFIGURED", attempts, str(exc))
                except Exception as exc:  # network failure: retry
                    last_error, last_status = f"{type(exc).__name__}: {exc}", None
                else:
                    code = getattr(response, "status_code", None)
                    last_status = code
                    if code is not None and 200 <= code < 300:
                        return SyncResult("SYNCED", attempts, None, code)
                    last_error = f"HTTP {code}"
                    if code is not None and code != 429 and code < 500:
                        break  # a client error will not fix itself: do not retry
                if attempt < self.policy.max_attempts:
                    self._sleep(self.policy.delay(attempt))
        except Exception as exc:  # defensive: sync must never raise into the caller
            last_error = f"{type(exc).__name__}: {exc}"
        log.warning("Base44 performance sync failed after %d attempt(s): %s", attempts, last_error)
        self._to_outbox(payload)
        return SyncResult("FAILED", attempts, last_error, last_status)

    def sync_in_background(self, payload: dict, on_done: Callable[[SyncResult], None] | None = None) -> threading.Thread:
        def run() -> None:
            res = self.sync(payload)
            if on_done is not None:
                try:
                    on_done(res)
                except Exception:  # pragma: no cover - callback errors must not escape the thread
                    log.exception("on_done callback failed")

        t = threading.Thread(target=run, name="apex-performance-sync", daemon=True)
        t.start()
        return t

    def _to_outbox(self, payload: dict) -> None:
        if self.outbox_path is None:
            return
        try:
            self.outbox_path.parent.mkdir(parents=True, exist_ok=True)
            with open(self.outbox_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(payload, allow_nan=False) + "\n")
        except Exception:
            log.exception("could not write the Base44 outbox")

    def retry_outbox(self) -> list[SyncResult]:
        """One bounded resend pass over the outbox; successfully sent payloads are removed."""
        if self.outbox_path is None or not self.outbox_path.exists():
            return []
        lines = [ln for ln in self.outbox_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
        self.outbox_path.write_text("", encoding="utf-8")  # failures re-append themselves via sync()
        results = []
        for ln in lines:
            results.append(self.sync(json.loads(ln)))
        return results
