"""Event projection and deterministic replay (Phase 12, sections 12.6-12.7).

`project_session` reads a session's EXISTING authoritative records (the journal for signals, the paper CSVs for orders /
fills / positions / portfolio) and emits the typed event sequence for it into an `EventBus`. It is read-only over those
stores and never calls into the live entry/exit engines; it can be run any time after (or during) a session without
affecting it.

`replay_session` takes ONLY that persisted event sequence -- no other input -- and folds it into a reconstruction of the
session's signals, orders, fills, positions and portfolio. `verify_against_stores` then checks that reconstruction against
the same session's authoritative CSVs, so a passing test is a genuine deterministic-replay proof: the events contain
enough information to rebuild the session, not just to echo it back.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pandas as pd

from apex.ops.context import OpsContext
from apex.ops.session import SessionStore
from apex.ops.state_codec import decode
from apex.quant.event_bus import EventBus
from apex.quant.events import from_fill, from_paper_order, from_portfolio_row, from_position_row, from_signal_observation
from apex.quant.provenance import VersionStamp


def _read(stores: Path, name: str) -> pd.DataFrame:
    p = stores / name
    return pd.read_csv(p) if p.exists() else pd.DataFrame()


def _mine(df: pd.DataFrame, session_id: str) -> pd.DataFrame:
    return df[df["prov_session_id"] == session_id] if len(df) and "prov_session_id" in df.columns else df.iloc[0:0]


@dataclass
class _OrderRow:
    """A `paper_orders.csv` row, structurally matching what `events.from_paper_order` reads off a `PaperOrder`."""
    order_id: str
    ticker: str
    direction: str
    quantity: float
    remaining_quantity: float
    status: str
    expected_price: float
    execution_price: float | None
    fees: float
    strategy_id: str
    asset_class: str
    candidate_id: str
    submitted_timestamp: pd.Timestamp


@dataclass
class _FillRow:
    """A `paper_fills.csv` row, structurally matching what `events.from_fill` reads off a `Fill`."""
    fill_id: str
    order_id: str
    quantity: float
    price: float
    timestamp: pd.Timestamp


def session_version(ops: OpsContext, session_id: str) -> VersionStamp | None:
    """The session's OWN provenance anchor (`apex.ops.session.PaperSessionManifest`, written once at session start) --
    not a guess or a caller-supplied default. Every event this projector produces is stamped with it unless the caller
    explicitly overrides `version`."""
    st = SessionStore(ops.paper_dir, session_id).read_state()
    if st is None:
        return None
    m = st.get("manifest") or {}
    code = m.get("code_version", "") if m.get("working_tree_clean", True) else f"dirty:{m.get('code_version', '')}"
    return VersionStamp(code_version=code, system_version=m.get("system_version", ""), strategy_version=m.get("strategy_version"),
                        model_version=m.get("model_version"), feature_version=m.get("feature_set_version"), config_version=m.get("config_version"))


def project_session(ops: OpsContext, session_id: str, version: VersionStamp | None = None) -> list:
    """Builds (but does not persist) the typed event sequence for one session from its existing stores, in the pipeline
    order MARKET->...->SIGNAL->...->ORDER->FILL->POSITION->PORTFOLIO (Phase 12, section 12.5). Two projections of the
    same, unchanged session produce byte-identical event ids (see `events.Event`), which is what makes re-projection safe.
    `version` defaults to the session's own manifest (`session_version`) -- it is derived, not guessed."""
    version = version if version is not None else session_version(ops, session_id)
    events: list = []
    for rec in SessionStore(ops.paper_dir, session_id).journal():
        if rec.get("kind") != "CYCLE_BEGIN":
            continue
        inp = decode(rec["inputs"])
        now = pd.Timestamp(rec["now"])
        for obs in inp.get("observations", []):
            events.append(from_signal_observation(obs, now=now, session_id=session_id, version=version))
    stores = ops.paper_dir / "stores"
    orders, fills = _mine(_read(stores, "paper_orders.csv"), session_id), _mine(_read(stores, "paper_fills.csv"), session_id)
    order_ticker = dict(zip(orders["order_id"], orders["ticker"])) if len(orders) else {}
    for _, row in orders.iterrows():
        o = _OrderRow(order_id=row["order_id"], ticker=row["ticker"], direction=row["direction"], quantity=float(row["quantity"]),
                      remaining_quantity=float(row["remaining_quantity"]), status=row["status"], expected_price=float(row["expected_price"]),
                      execution_price=(float(row["execution_price"]) if pd.notna(row["execution_price"]) else None), fees=float(row["fees"]),
                      strategy_id=row["strategy_id"], asset_class=row["asset_class"], candidate_id=row["candidate_id"],
                      submitted_timestamp=pd.Timestamp(row["submitted_timestamp"]))
        events.append(from_paper_order(o, now=pd.Timestamp(row["submitted_timestamp"]), session_id=session_id, version=version))
    for _, row in fills.iterrows():
        f = _FillRow(fill_id=row["fill_id"], order_id=row["order_id"], quantity=float(row["quantity"]), price=float(row["price"]),
                    timestamp=pd.Timestamp(row["timestamp"]))
        events.append(from_fill(f, order_ticker.get(row["order_id"], "?"), session_id=session_id, version=version))
    for _, row in _mine(_read(stores, "position_snapshots.csv"), session_id).iterrows():
        events.append(from_position_row(row, session_id=session_id, version=version))
    for _, row in _mine(_read(stores, "portfolio_states.csv"), session_id).iterrows():
        events.append(from_portfolio_row(row, version=version))
    return events


@dataclass
class ReplayResult:
    signals: dict[str, list[dict]] = field(default_factory=dict)  # ticker -> [{signal, confidence, regime, ...}]
    orders: dict[str, dict] = field(default_factory=dict)  # order_id -> latest known state
    fills: list[dict] = field(default_factory=list)
    positions: dict[str, dict] = field(default_factory=dict)  # ticker -> last known {quantity, mark_price, market_value}
    portfolio: dict[str, Any] = field(default_factory=dict)  # last known cash/equity/exposures
    event_count: int = 0

    def order_count(self) -> int:
        return len(self.orders)

    def fill_count(self) -> int:
        return len(self.fills)


def replay_session(events: list[dict]) -> ReplayResult:
    """Pure fold over an event sequence (as `EventBus.read_ordered()` returns it, or a plain list of `Event.as_dict()`).
    No other data source is consulted -- this is the deterministic-replay guarantee."""
    r = ReplayResult(event_count=len(events))
    for e in sorted(events, key=lambda x: x.get("seq", 0)) if events and "seq" in events[0] else events:
        p = e["payload"]
        t = e["event_type"]
        if t == "SIGNAL":
            r.signals.setdefault(p["ticker"], []).append(p)
        elif t == "ORDER":
            r.orders[p["order_id"]] = p  # later projections of the same order (more fills applied) overwrite the earlier state
        elif t == "FILL":
            r.fills.append(p)
        elif t == "POSITION":
            r.positions[p["ticker"]] = p
        elif t == "PORTFOLIO":
            r.portfolio = p
    return r


def verify_against_stores(ops: OpsContext, session_id: str, result: ReplayResult, tol: float = 1e-6) -> list[str]:
    """Compares the replayed reconstruction to the session's own authoritative stores. An empty list is the pass case."""
    problems: list[str] = []
    stores = ops.paper_dir / "stores"
    orders = _mine(_read(stores, "paper_orders.csv"), session_id)
    fills = _mine(_read(stores, "paper_fills.csv"), session_id)
    if len(orders) != result.order_count():
        problems.append(f"order count: stores have {len(orders)}, replay reconstructed {result.order_count()}")
    if len(fills) != result.fill_count():
        problems.append(f"fill count: stores have {len(fills)}, replay reconstructed {result.fill_count()}")
    for _, row in orders.iterrows():
        got = result.orders.get(row["order_id"])
        if got is None:
            problems.append(f"order {row['order_id']}: missing from replay")
            continue
        if got["status"] != row["status"] or abs(float(got["remaining_quantity"]) - float(row["remaining_quantity"])) > tol:
            problems.append(f"order {row['order_id']}: replay status/remaining {got['status']}/{got['remaining_quantity']} vs stores {row['status']}/{row['remaining_quantity']}")
    pf = _read(stores, "portfolio_states.csv")
    mine = _mine(pf, session_id)
    if len(mine):
        last = mine.iloc[-1]
        if abs(float(result.portfolio.get("cash", float("nan"))) - float(last["cash"])) > tol:
            problems.append(f"portfolio cash: replay {result.portfolio.get('cash')} vs stores {last['cash']}")
        if abs(float(result.portfolio.get("equity", float("nan"))) - float(last["equity"])) > tol:
            problems.append(f"portfolio equity: replay {result.portfolio.get('equity')} vs stores {last['equity']}")
    return problems


def project_and_store(ops: OpsContext, session_id: str, bus_path: Path, version: VersionStamp | None = None) -> int:
    """Convenience: project a session and append its events into a persisted `EventBus`. Returns how many were NEWLY
    appended (0 on a second call for the same, unchanged session -- idempotent)."""
    return EventBus(bus_path).append_all(project_session(ops, session_id, version))
