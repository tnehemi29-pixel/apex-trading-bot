"""Persistent storage for signal/opportunity state (Phase 3, spec section
21). Five entities, CSV-backed and deduplicated on write, matching
apex.intraday.store's existing convention (which this module reuses via
`append_dedup` rather than re-implementing):

  - SignalEvents: every SignalEvent apex.intraday.signal_state emits.
  - SignalSnapshots: the full SignalState after every processed
    observation (one row per ticker per signal_version).
  - OpportunityEvents: every OpportunityCandidate status transition.
  - PositionStateChanges: every PositionState transition.
  - SignalVersions: recorded only when a ticker's model_version or
    strategy_version actually changes (not on every routine signal-value
    update) -- a distinct, lower-frequency record of when the underlying
    model/strategy itself changed under a ticker.

Deliberately kept out of apex.intraday.signal_state.SignalStateEngine and
apex.intraday.opportunity.OpportunityEngine themselves -- those two classes
are pure, in-memory, and side-effect-free, matching this codebase's general
preference for testable core logic; persistence is wired up by whatever
calls them (a future phase's runner, or a test).
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from apex.intraday.opportunity import OpportunityCandidate
from apex.intraday.position_state_machine import PositionState
from apex.intraday.signal_events import SignalEvent
from apex.intraday.signal_state import SignalKind, SignalState
from apex.intraday.store import append_dedup

SIGNAL_EVENT_KEY_COLUMNS = ["event_id"]
SIGNAL_SNAPSHOT_KEY_COLUMNS = ["ticker", "signal_version"]
OPPORTUNITY_EVENT_KEY_COLUMNS = ["candidate_id", "status"]
POSITION_STATE_CHANGE_KEY_COLUMNS = ["ticker", "evaluation_timestamp", "from_state", "to_state"]
SIGNAL_VERSION_KEY_COLUMNS = ["ticker", "model_version", "strategy_version"]

SIGNAL_SNAPSHOT_COLUMNS = [
    "ticker", "evaluation_timestamp", "data_timestamp", "previous_signal", "current_signal",
    "signal_change", "previous_confidence", "current_confidence", "confidence_change",
    "previous_forecast_vol", "current_forecast_vol",
    "previous_regime", "current_regime", "regime_changed", "position_state", "last_action",
    "last_action_timestamp", "signal_version", "signal_kind", "model_version", "strategy_version", "fingerprint",
]


def append_signal_events(path: Path, events: list[SignalEvent]) -> int:
    rows = [{
        "created_at": pd.Timestamp.now(tz="UTC").isoformat(),
        "event_id": e.event_id,
        "event_type": e.event_type.value,
        "ticker": e.ticker,
        "market_timestamp": e.market_timestamp.isoformat(),
        "evaluation_timestamp": e.evaluation_timestamp.isoformat(),
        "data": json.dumps({k: str(v) for k, v in e.data.items()}),
    } for e in events]
    return append_dedup(path, rows, SIGNAL_EVENT_KEY_COLUMNS)


def load_signal_events(path: Path) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame(columns=["created_at", "event_id", "event_type", "ticker", "market_timestamp", "evaluation_timestamp", "data"])
    return pd.read_csv(path, parse_dates=["created_at", "market_timestamp", "evaluation_timestamp"])


def _snapshot_to_row(state: SignalState) -> dict:
    return {
        "ticker": state.ticker,
        "evaluation_timestamp": state.evaluation_timestamp.isoformat(),
        "data_timestamp": state.data_timestamp.isoformat(),
        "previous_signal": state.previous_signal,
        "current_signal": state.current_signal,
        "signal_change": state.signal_change,
        "previous_confidence": state.previous_confidence,
        "current_confidence": state.current_confidence,
        "confidence_change": state.confidence_change,
        "previous_forecast_vol": state.previous_forecast_vol,
        "current_forecast_vol": state.current_forecast_vol,
        "previous_regime": state.previous_regime,
        "current_regime": state.current_regime,
        "regime_changed": state.regime_changed,
        "position_state": state.position_state.value,
        "last_action": state.last_action,
        "last_action_timestamp": state.last_action_timestamp.isoformat() if state.last_action_timestamp is not None else None,
        "signal_version": state.signal_version,
        "signal_kind": state.signal_kind.value,
        "model_version": state.model_version,
        "strategy_version": state.strategy_version,
        "fingerprint": state.fingerprint,
    }


def append_signal_snapshot(path: Path, state: SignalState) -> int:
    return append_dedup(path, [_snapshot_to_row(state)], SIGNAL_SNAPSHOT_KEY_COLUMNS)


def load_signal_snapshots(path: Path) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame(columns=SIGNAL_SNAPSHOT_COLUMNS)
    return pd.read_csv(
        path, parse_dates=["evaluation_timestamp", "data_timestamp", "last_action_timestamp"],
    )


def _row_to_signal_state(row: pd.Series) -> SignalState:
    def _opt_float(value):
        return None if pd.isna(value) else float(value)

    def _opt_str(value):
        return None if pd.isna(value) else str(value)

    return SignalState(
        ticker=str(row["ticker"]),
        evaluation_timestamp=pd.Timestamp(row["evaluation_timestamp"]),
        data_timestamp=pd.Timestamp(row["data_timestamp"]),
        previous_signal=_opt_float(row["previous_signal"]),
        current_signal=float(row["current_signal"]),
        signal_change=_opt_float(row["signal_change"]),
        previous_confidence=_opt_float(row["previous_confidence"]),
        current_confidence=float(row["current_confidence"]),
        confidence_change=_opt_float(row["confidence_change"]),
        previous_forecast_vol=_opt_float(row["previous_forecast_vol"]),
        current_forecast_vol=float(row["current_forecast_vol"]),
        previous_regime=_opt_str(row["previous_regime"]),
        current_regime=_opt_str(row["current_regime"]),
        regime_changed=bool(row["regime_changed"]),
        position_state=PositionState(row["position_state"]),
        last_action=_opt_str(row["last_action"]),
        last_action_timestamp=(
            None if pd.isna(row["last_action_timestamp"]) else pd.Timestamp(row["last_action_timestamp"])
        ),
        signal_version=int(row["signal_version"]),
        signal_kind=SignalKind(row["signal_kind"]),
        model_version=str(row["model_version"]),
        strategy_version=str(row["strategy_version"]),
        fingerprint=str(row["fingerprint"]),
    )


def latest_snapshot_per_ticker(path: Path) -> dict[str, SignalState]:
    """Reconstructs the most recent SignalState per ticker from the
    persisted snapshot store -- the restart-recovery primitive (spec
    section 23): feed each returned SignalState into
    apex.intraday.signal_state.SignalStateEngine.load_state() so a
    restarted process resumes from its last known state instead of
    treating every ticker as freshly FLAT.
    """
    df = load_signal_snapshots(path)
    if df.empty:
        return {}
    latest_idx = df.groupby("ticker")["signal_version"].idxmax()
    latest = df.loc[latest_idx]
    return {row["ticker"]: _row_to_signal_state(row) for _, row in latest.iterrows()}


def append_opportunity_event(path: Path, candidate: OpportunityCandidate, timestamp: pd.Timestamp) -> int:
    row = {
        "created_at": timestamp.isoformat(),
        "candidate_id": candidate.candidate_id,
        "ticker": candidate.ticker,
        "status": candidate.status.value,
        "rejection_reason": candidate.rejection_reason.value if candidate.rejection_reason else None,
        "signal": candidate.signal,
        "confidence": candidate.confidence,
        "regime": candidate.regime,
        "fingerprint": candidate.fingerprint,
    }
    return append_dedup(path, [row], OPPORTUNITY_EVENT_KEY_COLUMNS)


def load_opportunity_events(path: Path) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame(columns=["created_at", "candidate_id", "ticker", "status", "rejection_reason", "signal", "confidence", "regime", "fingerprint"])
    return pd.read_csv(path, parse_dates=["created_at"])


def append_position_state_change(
    path: Path, ticker: str, from_state: PositionState, to_state: PositionState,
    evaluation_timestamp: pd.Timestamp, reason: str | None = None,
) -> int:
    row = {
        "created_at": pd.Timestamp.now(tz="UTC").isoformat(),
        "ticker": ticker,
        "evaluation_timestamp": evaluation_timestamp.isoformat(),
        "from_state": from_state.value,
        "to_state": to_state.value,
        "reason": reason,
    }
    return append_dedup(path, [row], POSITION_STATE_CHANGE_KEY_COLUMNS)


def load_position_state_changes(path: Path) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame(columns=["created_at", "ticker", "evaluation_timestamp", "from_state", "to_state", "reason"])
    return pd.read_csv(path, parse_dates=["created_at", "evaluation_timestamp"])


def maybe_record_signal_version(
    path: Path, ticker: str, previous: SignalState | None, current: SignalState, timestamp: pd.Timestamp,
) -> int:
    """Appends a SignalVersions row only when `current`'s model_version or
    strategy_version actually differs from `previous` -- routine signal-
    value updates (the common case, one per evaluation) are not version
    changes and are not recorded here (they belong in SignalSnapshots).
    """
    if previous is not None and previous.model_version == current.model_version and previous.strategy_version == current.strategy_version:
        return 0
    row = {
        "created_at": timestamp.isoformat(),
        "ticker": ticker,
        "model_version": current.model_version,
        "strategy_version": current.strategy_version,
        "evaluation_timestamp": current.evaluation_timestamp.isoformat(),
    }
    return append_dedup(path, [row], SIGNAL_VERSION_KEY_COLUMNS)


def load_signal_versions(path: Path) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame(columns=["created_at", "ticker", "model_version", "strategy_version", "evaluation_timestamp"])
    return pd.read_csv(path, parse_dates=["created_at", "evaluation_timestamp"])
