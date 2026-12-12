"""Multi-day continuity and per-session validation for prospective operation (Phase 11, sections 19-20).

Continuity: session N must START from exactly the state session N-1 CLOSED with -- cash, positions, reservations, order history, day-start equity, cumulative
realized P&L -- with the same manifest / configuration unless a recorded approval intervened, and every closed session must have verified, finalized evidence.
"No session silently resets portfolio state." Trading days with no session are reported (a missed day is an operational fact, never papered over).

Session validation reconciles a single session's numbers against the persisted records, the evidence package and the queued Base44 payload.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field

import pandas as pd

from apex.ops.context import OpsContext
from apex.ops.evidence import evidence_dir, verify_finalized, verify_package
from apex.ops.session import SessionCorrupt, SessionStore
from apex.ops.state_codec import decode
from apex.ops.timeutil import session_bounds
from apex.research_lab.common import IntegrityError, JsonlStore

TOL = 0.05


@dataclass
class ContinuityReport:
    sessions: list[str] = field(default_factory=list)
    problems: list[str] = field(default_factory=list)  # discontinuities that make the record untrustworthy
    notes: list[str] = field(default_factory=list)  # facts worth knowing (missed trading days, approved model changes)

    @property
    def ok(self) -> bool:
        return not self.problems


def _sessions(ops: OpsContext, period_type: str | None = None) -> list[dict]:
    out: list[dict] = []
    root = ops.paper_dir / "sessions"
    if not root.exists():
        return out
    for d in sorted(root.iterdir()):
        try:
            st = SessionStore(ops.paper_dir, d.name).read_state()
        except SessionCorrupt:
            out.append({"session_id": d.name, "corrupt": True})
            continue
        if st is None:
            continue
        m = st["manifest"]
        if period_type is None or m.get("period_type") == period_type:
            out.append({"session_id": d.name, "state": st["state"], "manifest": m, "counters": st["counters"], "date": st["counters"].get("session_date")})
    return sorted(out, key=lambda x: (x.get("manifest") or {}).get("started_at", ""))


def _engine_at(ops: OpsContext, sid: str, seq: int):
    enc, _ = SessionStore(ops.paper_dir, sid).read_snapshot(seq)
    return decode(enc)


def validate_continuity(ops: OpsContext, period_type: str | None = "PROSPECTIVE_PAPER", tol: float = TOL) -> ContinuityReport:
    rep = ContinuityReport()
    ss = _sessions(ops, period_type)
    rep.sessions = [s["session_id"] for s in ss]
    for s in ss:
        if s.get("corrupt"):
            rep.problems.append(f"{s['session_id']}: state file unreadable")
    ss = [s for s in ss if not s.get("corrupt")]
    for a, b in zip(ss, ss[1:]):
        A, B = a["session_id"], b["session_id"]
        if a["state"] != "CLOSED":
            rep.problems.append(f"{A}: not CLOSED (state {a['state']}) but {B} exists")
            continue
        da, db = a.get("date"), b.get("date")
        if da and db:
            if db <= da:
                rep.problems.append(f"{B}: date {db} does not follow {A} ({da})")
            else:
                missed = [str(d.date()) for d in pd.date_range(pd.Timestamp(da) + pd.Timedelta(days=1), pd.Timestamp(db) - pd.Timedelta(days=1)) if session_bounds(str(d.date())) is not None]
                if missed:
                    rep.notes.append(f"trading day(s) with no session between {A} and {B}: {missed}")
        try:
            ea = _engine_at(ops, A, a["counters"]["last_snapshot_seq"])
        except (SessionCorrupt, IntegrityError, KeyError, OSError) as exc:
            rep.problems.append(f"{A}: its closing snapshot could not be read ({type(exc).__name__})")
            continue
        sb = b["counters"].get("start_state")
        if sb is None:
            rep.problems.append(f"{B}: no recorded start state to compare with {A}'s close")
            continue
        if abs(ea.ledger.cash - sb["cash"]) > tol:
            rep.problems.append(f"{A}->{B}: cash {ea.ledger.cash:.2f} became {sb['cash']:.2f}")
        if {k: v for k, v in ea.ledger.positions.items() if v} != sb["positions"]:
            rep.problems.append(f"{A}->{B}: positions changed between sessions")
        if len(ea.order_history) != sb["order_history"]:
            rep.problems.append(f"{A}->{B}: order history {len(ea.order_history)} became {sb['order_history']}")
        if abs(ea.state_tracker._cumulative_realized_pnl - sb["cumulative_realized_pnl"]) > tol:
            rep.problems.append(f"{A}->{B}: cumulative realized P&L was reset")
        if abs(ea.state_tracker._peak_equity - sb["peak_equity"]) > tol:
            rep.problems.append(f"{A}->{B}: peak equity (drawdown reference) was reset")
        if sb["reservations"]:
            rep.problems.append(f"{B}: started with {sb['reservations']} active capital reservation(s)")
        p = ops.paper_dir / "stores" / "portfolio_states.csv"
        if p.exists():
            st = pd.read_csv(p)
            last_a = st[st["prov_session_id"] == A]
            if len(last_a) and abs(float(last_a["equity"].iloc[-1]) - sb["day_start_equity"]) > tol:
                rep.problems.append(f"{A}->{B}: day-start equity {sb['day_start_equity']:.2f} is not the previous close {float(last_a['equity'].iloc[-1]):.2f}")
        ma, mb = a["manifest"], b["manifest"]
        if (ma["model_version"], ma["config_version"], ma["strategy_version"]) != (mb["model_version"], mb["config_version"], mb["strategy_version"]):
            changed = [r for r in ops.gov.manifests.history(ma["strategy_id"]) if ma["started_at"] < r.manifest.activated_at <= mb["started_at"] and r.kind in ("PROMOTION", "ROLLBACK")]
            (rep.notes if changed else rep.problems).append(
                f"{A}->{B}: model/config changed {ma['model_version']}/{ma['config_version']} -> {mb['model_version']}/{mb['config_version']}"
                + (" (a recorded approval intervened)" if changed else " with NO recorded approval"))
    finalized = {r["session_id"] for r in JsonlStore(ops.root / "prospective" / "finalized.jsonl").read_all()}
    for s in ss:
        if s["state"] == "CLOSED":
            try:
                verify_package(evidence_dir(ops, s["session_id"]))
            except IntegrityError as exc:
                rep.problems.append(f"{s['session_id']}: evidence: {exc}")
            if (s["manifest"].get("period_type") == "PROSPECTIVE_PAPER") and s["session_id"] not in finalized:
                rep.problems.append(f"{s['session_id']}: CLOSED but its evidence was never finalized (immutable)")
    for prob in verify_finalized(ops):
        rep.problems.append(f"finalized evidence: {prob}")
    return rep


@dataclass
class SessionValidation:
    session_id: str
    checks: list[tuple[str, bool, str]] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return all(ok for _, ok, _ in self.checks)

    @property
    def failures(self) -> list[str]:
        return [f"{n}: {d}" for n, ok, d in self.checks if not ok]


def validate_session(ops: OpsContext, session_id: str, tol: float = TOL) -> SessionValidation:
    """First-session (and every-session) validation: starting / ending equity, cash, positions, trades, fills, realized / unrealized / daily P&L, snapshot, evidence, Base44 payload."""
    v = SessionValidation(session_id)

    def chk(name: str, ok: bool, detail: str = "") -> None:
        v.checks.append((name, bool(ok), detail))
    store = SessionStore(ops.paper_dir, session_id)
    st = store.read_state()
    chk("session_closed", st is not None and st["state"] == "CLOSED", f"state {st['state'] if st else None}")
    if st is None:
        return v
    stores = ops.paper_dir / "stores"
    rd = lambda n: pd.read_csv(stores / n) if (stores / n).exists() else pd.DataFrame()  # noqa: E731
    states, orders, fills, led, closed, snaps = rd("portfolio_states.csv"), rd("paper_orders.csv"), rd("paper_fills.csv"), rd("trade_ledger.csv"), rd("closed_trades.csv"), rd("position_snapshots.csv")
    mine = states[states["prov_session_id"] == session_id] if "prov_session_id" in states.columns else states.iloc[0:0]
    chk("snapshot_exists", len(mine) > 0, "no portfolio snapshot for the session")
    if not len(mine):
        return v
    eng = _engine_at(ops, session_id, st["counters"]["last_snapshot_seq"])
    first_eq_ref = eng.state_tracker._day_start_equity
    end = mine.iloc[-1]
    chk("cash", abs(float(end["cash"]) - eng.ledger.cash) <= tol, f"snapshot {float(end['cash']):.2f} vs ledger {eng.ledger.cash:.2f}")
    chk("ending_equity", abs(float(end["equity"]) - (eng.ledger.cash + float(end["long_exposure"]) - float(end["short_exposure"]))) <= tol, "equity != cash + long - short")
    chk("starting_equity", abs(float(end["daily_pnl"]) - (float(end["equity"]) - first_eq_ref)) <= tol, f"daily P&L {float(end['daily_pnl']):.2f} vs equity - day-start {float(end['equity']) - first_eq_ref:.2f}")
    chk("realized_plus_unrealized", abs((float(end["realized_pnl"]) + float(end["unrealized_pnl"])) - (float(end["equity"]) - float(st["config"]["initial_cash"]))) <= tol,
        "realized + unrealized != equity - initial cash")
    open_pos = {p.ticker: p.quantity for p in eng.position_registry.open_positions()}
    if len(snaps) and "prov_session_id" in snaps.columns:
        snaps = snaps[snaps["prov_session_id"] == session_id]  # THIS session's last snapshot: later sessions' snapshots are not evidence about it
    last_ts = snaps["timestamp"].max() if len(snaps) else None
    snap_pos = {r["ticker"]: float(r["quantity"]) for _, r in snaps[snaps["timestamp"] == last_ts].iterrows()} if last_ts else {}
    chk("positions", {k: round(v_, 6) for k, v_ in open_pos.items()} == {k: round(v_, 6) for k, v_ in snap_pos.items() if v_} or (not open_pos and not snap_pos), f"engine {open_pos} vs last snapshot {snap_pos}")
    so, sf = orders[orders["prov_session_id"] == session_id] if len(orders) else orders, fills[fills["prov_session_id"] == session_id] if len(fills) else fills
    chk("fills_match_orders", set(sf["order_id"]) <= set(so["order_id"]) and len(sf) == len(so), f"{len(sf)} fills vs {len(so)} orders")
    chk("trades", len(led[led["prov_session_id"] == session_id]) + len(closed[closed["prov_session_id"] == session_id]) == len(so) if len(led) else len(so) == 0, "orders != entries + exits")
    try:
        m = verify_package(evidence_dir(ops, session_id))
        chk("evidence_package", True)
        acct = json.loads((evidence_dir(ops, session_id) / "accounting.json").read_text())
        chk("evidence_ending_equity", abs(float(acct["ending_equity_ledger"]) - float(end["equity"])) <= tol, "evidence accounting differs from the snapshot")
        chk("evidence_reconciled", all(ok for _, ok, _ in acct["checks"]), "the evidence accounting statement has failing checks")
        fin = [r for r in JsonlStore(ops.root / "prospective" / "finalized.jsonl").read_all() if r["session_id"] == session_id]
        chk("evidence_finalized", bool(fin) and fin[0]["package_hash"] == m["package_hash"], "not finalized, or the finalized hash differs")
    except (IntegrityError, OSError, KeyError) as exc:
        chk("evidence_package", False, f"{type(exc).__name__}: {exc}"[:160])
    q = JsonlStore(ops.ops_dir / "sync_queue.jsonl")
    payload = None
    for r in q.read_all():
        if r.get("event") == "QUEUED" and r["key"].startswith(f"portfolio:{session_id}:") and r.get("payload"):
            payload = r["payload"]
    if payload is None:
        chk("base44_payload", False, "no queued portfolio payload for this session (or it was compacted away after delivery)")
    else:
        rec = payload["records"][0]
        snap = rec.get("portfolio_snapshot") or {}
        chk("base44_payload", abs(float(snap.get("equity", -1)) - float(end["equity"])) <= tol and rec["reporting_category"] == st["manifest"].get("period_type", "ACTIVE_PAPER"),
            "payload equity / category differ from the ledger")
    return v
