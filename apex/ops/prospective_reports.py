"""Weekly evidence, monthly research and milestone reports (Phase 11, sections 27, 28, 34). Every report is labeled PROSPECTIVE PAPER.

Built ONLY from the prospective record (finalized evidence, the per-session ledgers under `<home>/prospective/`, the incident / alert logs) -- never from research data,
never from simulated or historical results. A statistic whose sample is too small stays `INSUFFICIENT_DATA` and is not printed as a number. Reports are immutable
once written: a second call returns the existing report unchanged; corrected analytics live in separate files referenced by a correction record.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from apex.ops.context import OpsContext
from apex.ops.evidence import evidence_dir
from apex.research_lab.common import JsonlStore, canonical_json, hash_of

BANNER = "PROSPECTIVE PAPER -- observed as it happened on the real data provider; not historical, not out-of-sample research, not simulated."
LIMITATIONS = ("A short prospective sample says little: no conclusion is drawn from it and collection does not stop because results look good or bad.",
               "The paper simulator fills whole orders at simulated prices with modeled costs; it is not a brokerage record.",
               "Risk-adjusted statistics are shown only when the Phase 7 minimum-sample rules are met.",
               "Benchmark comparison is descriptive; APEX-V1 is not designed to track a benchmark.",
               "Prospective data is locked from model optimization; any strategy change needs the full research-governance path.")


def _pdir(ops: OpsContext) -> Path:
    return ops.root / "prospective"


def _rows(ops: OpsContext, name: str) -> list[dict]:
    return JsonlStore(_pdir(ops) / f"{name}.jsonl").read_all()


def _trades(ops: OpsContext, sessions: list[str]) -> pd.DataFrame:
    frames = []
    for s in sessions:
        p = evidence_dir(ops, s) / "prospective_trades.csv"
        if p.exists() and p.stat().st_size > 1:
            try:
                frames.append(pd.read_csv(p))
            except pd.errors.EmptyDataError:
                continue
    if not frames:
        return pd.DataFrame()
    df = pd.concat(frames, ignore_index=True)
    return df.drop_duplicates(subset=["entry_order_id"], keep="last")  # a trade appears in every package that touched it; its LATEST state wins


def _compound(xs: list[float | None]) -> float | None:
    v = [x for x in xs if x is not None and np.isfinite(x)]
    return float(np.prod([1 + x for x in v]) - 1) if v and len(v) == len(xs) else None


def _group(df: pd.DataFrame, key: str) -> dict:
    if not len(df) or key not in df:
        return {}
    d = df[df["status"] == "CLOSED"]
    return {str(k): {"closed_trades": int(len(g)), "realized_pnl": round(float(g["realized_pnl"].sum()), 2)} for k, g in d.groupby(key)} if len(d) else {}


def summarize(ops: OpsContext, sessions: list[str], label: str) -> dict:
    perf = [r for r in _rows(ops, "daily_performance") if r["session_id"] in sessions]
    perf.sort(key=lambda r: r["date"])
    dq = {r["session_id"]: r for r in _rows(ops, "data_quality")}
    rel = {r["session_id"]: r for r in _rows(ops, "reliability")}
    bm = {r["date"]: r for r in _rows(ops, "benchmarks")}
    alerts = [a for a in JsonlStore(_pdir(ops) / "alerts.jsonl").read_all() if a.get("session_id") in sessions]
    incidents = [i for i in JsonlStore(_pdir(ops) / "incidents.jsonl").read_all() if i.get("event") == "OPENED" and i.get("session_id") in sessions]
    trades = _trades(ops, sessions)
    dates = [r["date"] for r in perf]
    def spy_return(d: str) -> float | None:
        b = next((x for x in bm.get(d, {}).get("benchmarks", []) if x["ticker"] == "SPY"), None)
        return None if b is None else b.get("return")
    spy = [spy_return(d) for d in dates]
    first, last = (perf[0], perf[-1]) if perf else ({}, {})
    ret = (last["ending_equity"] / first["starting_equity"] - 1) if perf and first.get("starting_equity") else None
    keys = list(next(iter(dq.values()))["counts"]) if dq else []
    dqc = {k: sum(dq[s]["counts"][k] for s in sessions if s in dq) for k in keys}
    up = [rel[s]["market_session_uptime"] for s in sessions if s in rel and rel[s]["market_session_uptime"] is not None]
    fees = float(trades["fees"].sum()) if len(trades) else 0.0
    slip = float(trades["slippage"].sum()) if len(trades) else 0.0
    return {
        "label": label, "banner": BANNER, "sessions": sessions, "session_count": len(sessions), "trading_days": len(set(dates)), "first_date": dates[0] if dates else None, "last_date": dates[-1] if dates else None,
        "trades": {"entries": sum(r["entries"] for r in perf), "exits": sum(r["exits"] for r in perf), "closed": int((trades["status"] == "CLOSED").sum()) if len(trades) else 0},
        "open_positions": last.get("open_positions"), "return": ret, "pnl": round(sum(r["daily_pnl"] or 0 for r in perf), 2), "total_pnl_to_date": last.get("total_pnl"),
        "drawdown_min": min((r["drawdown"] for r in perf if r["drawdown"] is not None), default=None), "starting_equity": first.get("starting_equity"), "ending_equity": last.get("ending_equity"),
        "risk_events": {"alerts_risk_halt": sum(1 for a in alerts if a["kind"] == "RISK_HALT"), "risk_halts_recorded": sum(rel[s]["risk_halts"] for s in sessions if s in rel)},
        "data_issues": dqc, "system_recoveries": sum(rel[s]["recovery_count"] for s in sessions if s in rel), "errors": sum(rel[s]["error_count"] for s in sessions if s in rel),
        "benchmark": {"ticker": "SPY", "return": _compound(spy) if spy else None, "sessions_with_data": sum(1 for x in spy if x is not None), "sessions": len(spy),
                      "note": "compounded from the session-by-session benchmark observations recorded at each close"},
        "excess_return": (ret - _compound(spy)) if (ret is not None and spy and _compound(spy) is not None) else None,
        "attribution": {"strategy": _group(trades, "strategy_version"), "asset": _group(trades, "asset"), "regime": _group(trades, "regime"), "direction": _group(trades, "direction"),
                        "exit_reason": _group(trades, "exit_reason")},
        "cost_drag": {"fees": round(fees, 2), "slippage": round(slip, 2)}, "system_availability": (float(np.mean(up)) if up else None), "base44_failures": sum(rel[s]["base44_failures"] for s in sessions if s in rel),
        "alerts": [{"kind": a["kind"], "severity": a["severity"], "session_id": a["session_id"]} for a in alerts], "incidents_opened": [i["incident_id"] for i in incidents],
    }


def _metrics(ops: OpsContext, last_session: str | None) -> dict:
    """Cumulative Phase 7 metrics from the LAST session's evidence; only those whose sample is sufficient carry a value."""
    if last_session is None:
        return {}
    p = evidence_dir(ops, last_session) / "performance_metrics.json"
    if not p.exists():
        return {}
    m = json.loads(p.read_text())["metrics"]
    return {k: (v["value"] if v["status"] == "OK" else "INSUFFICIENT_DATA") for k, v in m.items()}


def _fmt(x: Any) -> str:
    if x is None:
        return "n/a"
    if isinstance(x, float):
        return f"{x:+.4%}" if abs(x) < 5 else f"{x:,.2f}"
    return str(x)


def _md(doc: dict, title: str, extra: list[tuple[str, Any]] | None = None) -> str:
    L = [f"# {title}", "", f"**{BANNER}**", "", f"* Sessions: {doc['session_count']}  ({doc['first_date']} .. {doc['last_date']}), trading days {doc['trading_days']}",
         f"* Trades: {doc['trades']['entries']} entries, {doc['trades']['exits']} exits, {doc['trades']['closed']} closed; open positions at end: {_fmt(doc['open_positions'])}",
         f"* Return: {_fmt(doc['return'])}   P&L: {doc['pnl']:,.2f}   Max drawdown in period: {_fmt(doc['drawdown_min'])}",
         f"* Benchmark (SPY): {_fmt(doc['benchmark']['return'])} over {doc['benchmark']['sessions_with_data']}/{doc['benchmark']['sessions']} session(s); excess: {_fmt(doc['excess_return'])}",
         f"* Risk events: {doc['risk_events']}   Data issues: {doc['data_issues']}   System recoveries: {doc['system_recoveries']}   Base44 failures: {doc['base44_failures']}",
         f"* System availability (market hours): {_fmt(doc['system_availability'])}   Cost drag: fees {doc['cost_drag']['fees']:,.2f}, slippage {doc['cost_drag']['slippage']:,.2f}",
         "", "## Attribution (realized, closed trades)"]
    for k, v in doc["attribution"].items():
        L.append(f"* {k}: {v if v else 'none yet'}")
    for name, val in (extra or []):
        L += ["", f"## {name}", str(val) if not isinstance(val, (dict, list)) else "```json\n" + json.dumps(val, indent=1, default=str) + "\n```"]
    L += ["", "## Alerts / incidents", f"{doc['alerts'] or 'no alerts'}; incidents opened: {doc['incidents_opened'] or 'none'}"]
    return "\n".join(L) + "\n"


def _write(ops: OpsContext, kind: str, name: str, doc: dict, md: str) -> dict:
    d = _pdir(ops) / "reports" / kind
    d.mkdir(parents=True, exist_ok=True)
    jp, mp = d / f"{name}.json", d / f"{name}.md"
    if jp.exists():
        old = json.loads(jp.read_text())
        return {"path": jp, "doc": old, "created": False}
    body = {**doc, "generated_at": pd.Timestamp(ops.clock()).isoformat()}
    jp.write_text(canonical_json({**body, "report_hash": hash_of(body)}), encoding="utf-8")
    mp.write_text(md, encoding="utf-8")
    return {"path": jp, "doc": body, "created": True}


def _all_sessions(ops: OpsContext) -> list[str]:
    return [r["session_id"] for r in JsonlStore(_pdir(ops) / "finalized.jsonl").read_all()]


def weekly_report(ops: OpsContext, iso_week: str) -> dict:
    """`iso_week` like `2026-W39`. Contains every field the weekly evidence report requires."""
    y, w = iso_week.split("-W")
    perf = _rows(ops, "daily_performance")
    ids = [r["session_id"] for r in perf if tuple(pd.Timestamp(r["date"]).isocalendar()[:2]) == (int(y), int(w))]
    doc = {**summarize(ops, ids, f"weekly {iso_week}"), "kind": "WEEKLY", "iso_week": iso_week}
    return _write(ops, "weekly", iso_week, doc, _md(doc, f"APEX weekly evidence report {iso_week}"))


def monthly_report(ops: OpsContext, month: str) -> dict:
    perf = _rows(ops, "daily_performance")
    ids = [r["session_id"] for r in perf if r["date"].startswith(month)]
    doc = {**summarize(ops, ids, f"monthly {month}"), "kind": "MONTHLY", "month": month}
    tr = _trades(ops, ids)
    doc["trade_distribution"] = {"by_asset": tr["asset"].value_counts().to_dict() if len(tr) else {}, "by_direction": tr["direction"].value_counts().to_dict() if len(tr) else {},
                                 "by_exit_reason": tr["exit_reason"].value_counts().to_dict() if len(tr) else {}}
    doc["statistics"] = _metrics(ops, ids[-1] if ids else None)
    from apex.ops.resources import assess
    doc["soak"] = assess(JsonlStore(_pdir(ops) / "resources.jsonl").read_all())
    doc["research_events"] = {"drift_events_total": len(JsonlStore(ops.gov.root / "research_events.jsonl").read_all()), "research_tasks_total": len(JsonlStore(ops.gov.root / "research_queue.jsonl").read_all())}
    doc["limitations"] = list(LIMITATIONS)
    md = _md(doc, f"APEX monthly research report {month}", [("Statistics (only where the sample is sufficient)", doc["statistics"] or "no sessions"), ("Trade distribution", doc["trade_distribution"]),
                                                            ("Research events", doc["research_events"]), ("Soak (memory / storage / queues)", doc["soak"]), ("Limitations", "\n".join("* " + x for x in LIMITATIONS))])
    return _write(ops, "monthly", month, doc, md)


def milestone_report(ops: OpsContext, n: int) -> dict:
    """Checkpoint after the Nth completed prospective session. It reports; it does not conclude, and it never stops collection."""
    ids = _all_sessions(ops)[:n]
    doc = {**summarize(ops, ids, f"milestone {n}"), "kind": "MILESTONE", "milestone_sessions": n}
    from apex.ops.continuity import validate_continuity
    c = validate_continuity(ops)
    doc["continuity"] = {"ok": c.ok, "problems": c.problems, "notes": c.notes}
    doc["statistics"] = _metrics(ops, ids[-1] if ids else None)
    from apex.ops.resources import assess
    doc["soak"] = assess(JsonlStore(_pdir(ops) / "resources.jsonl").read_all())
    doc["policy"] = "checkpoint only: collection continues regardless of how the results look"
    doc["limitations"] = list(LIMITATIONS)
    md = _md(doc, f"APEX prospective milestone: {n} completed session(s)", [("Continuity", doc["continuity"]), ("Soak (memory / storage / queues)", doc["soak"]), ("Statistics (only where the sample is sufficient)", doc["statistics"]), ("Policy", doc["policy"])])
    return _write(ops, "milestones", f"milestone_{n:03d}", doc, md)
