"""Typed domain events (Phase 12, section 12.1) and adapters from APEX's existing authoritative records.

Every event type already has an authoritative home: signals are `apex.intraday.signal_state.SignalObservation`, orders and
fills are `apex.intraday.order.PaperOrder` / `Fill`, positions are `apex.intraday.position_registry.PositionRecord` (and the
persisted `position_snapshots.csv`), the portfolio is `apex.intraday.portfolio_state.PortfolioState`, research findings are
`apex.research_lab.drift.ResearchEvent`, and governance activations are `apex.research_lab.promotion.ApprovalEvent` / the
manifest history. This module does not replace any of them (Phase 12, section 12.7: "authoritative stores... use events as
an audit/replay layer"). It defines a common, versioned envelope and pure `from_*` adapters that project those existing
objects into it -- read-only, no new persistence of its own beyond what `event_bus.py` adds for the replay log.

Every event has `event_id` (deterministic: a content hash, never `uuid4` -- so re-projecting the same source record twice
yields the same id, which is what makes `EventBus.append` idempotent), `event_type`, `timestamp` (when the event was
recorded/observed), `market_timestamp` (when it happened in market time, if applicable), `source` (which subsystem produced
it) and `version` (the `VersionStamp` in `provenance.py`: code/system/strategy/model/feature/config versions).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping

import pandas as pd

from apex.quant.provenance import VersionStamp
from apex.research_lab.common import canonical_json, sha256_hex, to_plain
from apex.ops.timeutil import TimeIntegrityError, require_aware

#: kinds of event this module knows how to produce, in their canonical pipeline order (Phase 12, section 12.5)
EVENT_TYPES = ("MARKET", "FEATURE", "REGIME", "SIGNAL", "TARGET_WEIGHT", "RISK_DECISION", "ORDER_REQUEST", "ORDER", "FILL",
               "POSITION", "PORTFOLIO", "PERFORMANCE", "RESEARCH", "GOVERNANCE")


class EventValidationError(ValueError):
    pass


def _ts_opt(x: Any, name: str) -> str | None:
    """Every event's own timestamps go through the project's existing aware-timestamp guard, so a naive or malformed
    stamp is rejected here rather than silently accepted into a new, parallel event store. For an optional field
    (`market_timestamp`, which not every event has)."""
    if x is None:
        return None
    return _ts(x, name)


def _ts(x: Any, name: str) -> str:
    """As `_ts_opt`, for a field that is always present (`timestamp`)."""
    try:
        return require_aware(pd.Timestamp(x), name).isoformat()
    except TimeIntegrityError as exc:
        raise EventValidationError(str(exc)) from exc


@dataclass(frozen=True)
class Event:
    """The common envelope every typed event carries (Phase 12, section 12.1: id / timestamp / market_timestamp / source
    / version). `payload` holds the event-specific, plain-JSON-safe fields; `event_type` names which of `EVENT_TYPES` it is."""
    event_type: str
    timestamp: str
    source: str
    version: dict
    payload: dict
    market_timestamp: str | None = None
    event_id: str = field(default="")

    def __post_init__(self) -> None:
        if self.event_type not in EVENT_TYPES:
            raise EventValidationError(f"unknown event_type {self.event_type!r}; must be one of {EVENT_TYPES}")
        require_aware(pd.Timestamp(self.timestamp), "timestamp")
        if self.market_timestamp is not None:
            require_aware(pd.Timestamp(self.market_timestamp), "market_timestamp")
        if not self.event_id:
            # content-derived, so projecting the same source record twice (a re-run, a recovered session) yields the SAME id
            object.__setattr__(self, "event_id", sha256_hex(canonical_json({"event_type": self.event_type, "market_timestamp": self.market_timestamp,
                                                                            "source": self.source, "payload": to_plain(self.payload)}))[:32])

    def as_dict(self) -> dict:
        return to_plain({"event_id": self.event_id, "event_type": self.event_type, "timestamp": self.timestamp, "market_timestamp": self.market_timestamp,
                         "source": self.source, "version": self.version, "payload": self.payload})


def _version(version: VersionStamp | Mapping | None) -> dict:
    if version is None:
        return {}
    return to_plain(version) if isinstance(version, VersionStamp) else dict(version)


# ---------------------------------------------------------------------------------------------------------- adapters
def from_signal_observation(obs: Any, *, now: pd.Timestamp, session_id: str, version: VersionStamp | Mapping | None = None) -> Event:
    """`apex.intraday.signal_state.SignalObservation` -> a SIGNAL event. `now` is when the event is being recorded
    (a replay/projection can differ from the original evaluation instant; the observation's own `evaluation_timestamp`
    is kept in the payload as the authoritative decision time)."""
    return Event("SIGNAL", _ts(now, "now"), "signal_engine", _version(version), {
        "session_id": session_id, "ticker": obs.ticker, "signal": float(obs.signal), "confidence": float(obs.confidence), "forecast_vol": float(obs.forecast_vol),
        "regime": obs.regime, "evaluation_timestamp": _ts(obs.evaluation_timestamp, "evaluation_timestamp"), "model_version": obs.model_version,
        "strategy_version": obs.strategy_version, "signal_kind": str(obs.signal_kind),
    }, market_timestamp=_ts(obs.market_timestamp, "market_timestamp"))


def from_risk_decision(decision: Any, *, ticker: str, now: pd.Timestamp, session_id: str, requested_size: float | None = None,
                        version: VersionStamp | Mapping | None = None) -> Event:
    """`apex.intraday.risk_engine.RiskDecision` -> a RISK_DECISION event. Read-only projection: never itself calls the risk engine."""
    return Event("RISK_DECISION", _ts(now, "now"), "risk_engine", _version(version), {
        "session_id": session_id, "ticker": ticker, "approved": bool(decision.approved), "reason_codes": [str(c) for c in decision.reason_codes],
        "warnings": [str(c) for c in decision.warnings], "current_exposure": decision.current_exposure, "projected_exposure": decision.projected_exposure,
        "requested_exposure": decision.requested_exposure, "limits_triggered": list(decision.limits_triggered), "requested_size": requested_size,
    }, market_timestamp=_ts(now, "now"))


def from_paper_order(order: Any, *, now: pd.Timestamp, session_id: str, version: VersionStamp | Mapping | None = None) -> Event:
    """`apex.intraday.order.PaperOrder` -> an ORDER event (its current state at projection time, not a lifecycle diff --
    `event_bus`/`replay` fold successive projections of the same order_id into its history)."""
    status = order.status.value if hasattr(order.status, "value") else str(order.status)  # a real OrderStatus enum's own .value ("FILLED"), never Python's str(Enum) repr ("OrderStatus.FILLED")
    return Event("ORDER", _ts(now, "now"), "execution_simulator", _version(version), {
        "session_id": session_id, "order_id": order.order_id, "ticker": order.ticker, "direction": order.direction, "quantity": order.quantity,
        "remaining_quantity": order.remaining_quantity, "status": status, "expected_price": order.expected_price, "execution_price": order.execution_price,
        "fees": order.fees, "strategy_id": order.strategy_id, "asset_class": order.asset_class, "candidate_id": order.candidate_id,
    }, market_timestamp=_ts(order.submitted_timestamp, "submitted_timestamp"))


def from_fill(fill: Any, ticker: str, *, session_id: str, version: VersionStamp | Mapping | None = None) -> Event:
    """`apex.intraday.order.Fill` -> a FILL event."""
    return Event("FILL", _ts(fill.timestamp, "timestamp"), "execution_simulator", _version(version), {
        "session_id": session_id, "fill_id": fill.fill_id, "order_id": fill.order_id, "ticker": ticker, "quantity": fill.quantity, "price": fill.price,
    }, market_timestamp=_ts(fill.timestamp, "timestamp"))


def from_position_row(row: Mapping, *, session_id: str, version: VersionStamp | Mapping | None = None) -> Event:
    """A row of the persisted `position_snapshots.csv` -> a POSITION event."""
    return Event("POSITION", _ts(row["timestamp"], "timestamp"), "portfolio_engine", _version(version), {
        "session_id": session_id, "ticker": row["ticker"], "quantity": float(row["quantity"]), "entry_price": float(row.get("entry_price", 0.0) or 0.0),
        "mark_price": float(row.get("mark_price", 0.0) or 0.0), "market_value": float(row.get("market_value", 0.0) or 0.0),
    }, market_timestamp=_ts(row["timestamp"], "timestamp"))


def from_portfolio_row(row: Mapping, *, version: VersionStamp | Mapping | None = None) -> Event:
    """A row of the persisted `portfolio_states.csv` -> a PORTFOLIO event."""
    return Event("PORTFOLIO", _ts(row["timestamp"], "timestamp"), "portfolio_engine", _version(version), {
        "session_id": row.get("prov_session_id"), "cash": float(row["cash"]), "equity": float(row["equity"]), "long_exposure": float(row.get("long_exposure", 0.0) or 0.0),
        "short_exposure": float(row.get("short_exposure", 0.0) or 0.0), "realized_pnl": float(row.get("realized_pnl", 0.0) or 0.0),
        "unrealized_pnl": float(row.get("unrealized_pnl", 0.0) or 0.0),
    }, market_timestamp=_ts(row["timestamp"], "timestamp"))


def from_research_event(ev: Any, *, version: VersionStamp | Mapping | None = None) -> Event:
    """`apex.research_lab.drift.ResearchEvent` -> a RESEARCH event. `ev` already carries its own `event_id`; that value is
    kept in the payload (`origin_event_id`) rather than reused as this wrapper's id, since the wrapper's id must be
    derivable from ONLY this module's own content rule."""
    d = to_plain(ev)
    return Event("RESEARCH", _ts(d.get("timestamp") or d.get("at") or pd.Timestamp.now(tz="UTC"), "timestamp"), "research_worker", _version(version),
                 {"origin_event_id": d.get("event_id"), **{k: v for k, v in d.items() if k not in ("event_id",)}})


def from_governance_record(record: Mapping, *, kind: str, version: VersionStamp | Mapping | None = None) -> Event:
    """A governance audit / activation record (baseline registration, promotion, rollback, OOS lock, ...) -> a GOVERNANCE
    event. `kind` names which governance action this was (e.g. 'PROMOTION_APPROVAL', 'BASELINE_REGISTERED')."""
    at = record.get("at") or record.get("activated_at") or record.get("timestamp")
    return Event("GOVERNANCE", _ts(at, "at") if at else _ts(pd.Timestamp.now(tz="UTC"), "now"), "governance", _version(version),
                 {"kind": kind, **{k: v for k, v in record.items()}})
