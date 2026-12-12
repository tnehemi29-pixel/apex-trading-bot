"""Automated daily evidence package (Phase 10, section 31): one immutable, hash-verified directory per completed session,

    <home>/evidence/<session_id>/
        session_manifest.json  portfolio_snapshot.json  trades.csv  closed_trades.csv  orders.csv  fills.csv  positions.csv  signals.jsonl
        risk_events.json  performance_metrics.json  attribution.json  daily_report.json  daily_report.md  system_health.json
        research_events.json  configuration.json  accounting.json  operational_metrics.json
        MANIFEST.json      <- written LAST and atomically: sha256 of every file + the package hash. A directory without it is incomplete.

Everything is read from persisted records (the session's own provenance-stamped rows, its journal, the audit / health logs), never from memory.
A complete package is never rewritten; `verify_package` re-hashes it.
"""

from __future__ import annotations

import json
import os
import re
import stat
from pathlib import Path
from typing import Any

import pandas as pd

from apex.ops.audit import AuditEventType
from apex.ops.context import SYSTEM_VERSION, OpsContext
from apex.ops.session import SessionStore
from apex.ops.state_codec import decode
from apex.performance.base44_sync import _attr_rows, _metric_dict
from apex.performance.common import jsonable
from apex.research_lab.common import IntegrityError, JsonlStore, canonical_json, hash_of, sha256_hex, to_plain

FILES = ("session_manifest.json", "portfolio_snapshot.json", "trades.csv", "closed_trades.csv", "orders.csv", "fills.csv", "positions.csv", "signals.jsonl", "risk_events.json",
         "performance_metrics.json", "attribution.json", "daily_report.json", "daily_report.md", "system_health.json", "research_events.json", "configuration.json",
         "accounting.json", "operational_metrics.json", "operational_summary.json", "prospective_trades.csv", "release_metadata.json", "model_metadata.json",
         "market_data_metadata.json", "data_quality.json", "benchmark.json", "reconciliation.json", "prospective_daily.json", "incidents.json", "drift.json")
#: added by Phase 17, after real sessions already existed under the ORIGINAL file set above -- never required (a
#: package built before Phase 17 existed legitimately never wrote it, exactly like a session that never attached an
#: integration legitimately writes {"status": "NOT_INTEGRATED"} rather than omitting it); still hash-verified for
#: tampering by the loop below whenever a package's own manifest DOES list it.
OPTIONAL_FILES = ("integration.json",)
RISK_EVENT_TYPES = {"RISK_BLOCKED", "PORTFOLIO_RISK_HALT", "RISK_WARNING", "RECONCILIATION_FAILURE", "RISK_ENGINE_UNAVAILABLE", "ALLOCATION_REJECTED"}


_SID_DATE = re.compile(r"^SES-(\d{4})(\d{2})(\d{2})")


def evidence_dir(ops: OpsContext, session_id: str) -> Path:
    """Permanent chronological layout `evidence/YYYY/MM/YYYY-MM-DD-<session_id>/` (a session id that carries no date keeps the flat legacy name)."""
    m = _SID_DATE.match(session_id)
    if not m:
        return ops.root / "evidence" / session_id
    y, mo, d = m.groups()
    return ops.root / "evidence" / y / mo / f"{y}-{mo}-{d}-{session_id}"


TRADE_COLUMNS = ("entry_session_id", "exit_session_id", "period_type", "strategy_version", "model_version", "timestamp", "market_timestamp", "asset", "asset_class", "direction", "signal",
                 "regime", "forecast_vol", "requested_size", "approved_size", "entry_order_id", "entry_fill_id", "entry_price", "exit_timestamp", "exit_price", "exit_order_id", "exit_fill_id",
                 "exit_reason", "quantity_exited", "fees", "slippage", "realized_pnl", "status", "contract_multiplier", "option_symbol", "underlying", "expiration", "strike", "option_type",
                 "dte_at_entry", "iv_at_entry", "delta_at_entry", "data_quality_flags")


def prospective_trades(stores: Path, session_id: str, dq_flags: dict[str, list[str]] | None = None) -> pd.DataFrame:
    """The trade ledger for prospective evidence: one row per trade TOUCHED by the session (entered or exited in it), joined from the persisted entry ledger, closed
    trades, orders and fills. requested_size is what sizing asked for before the safety caps; approved_size is what was approved."""
    def rd(name: str) -> pd.DataFrame:
        p = stores / name
        return pd.read_csv(p) if p.exists() else pd.DataFrame()
    led, closed, orders, fills = rd("trade_ledger.csv"), rd("closed_trades.csv"), rd("paper_orders.csv"), rd("paper_fills.csv")
    if not len(led):
        return pd.DataFrame(columns=list(TRADE_COLUMNS))
    fill_by_order = fills.groupby("order_id")["fill_id"].first().to_dict() if len(fills) else {}
    order_by_cand = orders.set_index("candidate_id")["order_id"].to_dict() if len(orders) else {}
    rows = []
    exits: dict[str, list] = {}
    if len(closed):
        for _, x in closed.iterrows():
            exits.setdefault(str(x["entry_candidate_id"]), []).append(x)
    for _, e in led.iterrows():
        xs = exits.get(str(e["candidate_id"]), [])
        touched = e.get("prov_session_id") == session_id or any(x.get("prov_session_id") == session_id for x in xs)
        if not touched:
            continue
        x = xs[-1] if xs else None
        eo = order_by_cand.get(e["candidate_id"])
        xo = order_by_cand.get(x["candidate_id"]) if x is not None else None
        rows.append({
            "entry_session_id": e.get("prov_session_id"), "exit_session_id": x.get("prov_session_id") if x is not None else None, "period_type": e.get("prov_period_type"),
            "strategy_version": e["strategy_version"], "model_version": e["model_version"], "timestamp": e["created_at"], "market_timestamp": e["market_timestamp"],
            "asset": e["ticker"], "asset_class": e["asset_class"], "direction": e["direction"], "signal": e["signal"], "regime": e["regime"], "forecast_vol": e["forecast_vol"],
            "requested_size": e.get("requested_size"), "approved_size": e["position_size"], "entry_order_id": eo, "entry_fill_id": fill_by_order.get(eo), "entry_price": e["fill_price"],
            "exit_timestamp": x["created_at"] if x is not None else None, "exit_price": x["exit_price"] if x is not None else None, "exit_order_id": xo, "exit_fill_id": fill_by_order.get(xo),
            "exit_reason": x["exit_reason"] if x is not None else None, "quantity_exited": float(sum(v["quantity_exited"] for v in xs)) if xs else 0.0,
            "fees": float(e["fees"] or 0) + float(sum(v["fees"] for v in xs)), "slippage": float(e["slippage"] or 0) + float(sum(v["slippage"] for v in xs)),
            "realized_pnl": float(sum(v["realized_pnl"] for v in xs)) if xs else None, "status": "CLOSED" if xs else "OPEN", "contract_multiplier": e["contract_multiplier"],
            "option_symbol": e.get("option_symbol"), "underlying": e.get("underlying"), "expiration": e.get("expiration"), "strike": e.get("strike"), "option_type": e.get("option_type"),
            "dte_at_entry": e.get("dte_at_entry"), "iv_at_entry": e.get("iv_at_entry"), "delta_at_entry": e.get("delta_at_entry"),
            "data_quality_flags": ";".join((dq_flags or {}).get(e["ticker"], [])),
        })
    return pd.DataFrame(rows, columns=list(TRADE_COLUMNS))


def finalize_package(ops: OpsContext, d: Path) -> str:
    """FINAL = IMMUTABLE: verify, make every file and the directory read-only, and append a chained finalization record. Idempotent. Returns the package hash."""
    m = verify_package(d)
    log = ops.root / "prospective" / "finalized.jsonl"
    from apex.research_lab.common import JsonlStore as J
    store = J(log)
    rows = store.read_all()
    if not any(r["session_id"] == m["session_id"] for r in rows):
        prev = rows[-1]["hash"] if rows else "0" * 64
        body = {"session_id": m["session_id"], "package_hash": m["package_hash"], "finalized_at": pd.Timestamp(ops.clock()).isoformat(), "path": str(Path(d).relative_to(ops.root)), "prev_hash": prev}
        store.append({**body, "hash": hash_of(body)})
    for p in Path(d).iterdir():
        os.chmod(p, stat.S_IRUSR | stat.S_IRGRP | stat.S_IROTH)
    os.chmod(d, stat.S_IRUSR | stat.S_IXUSR | stat.S_IRGRP | stat.S_IXGRP | stat.S_IROTH | stat.S_IXOTH)
    return m["package_hash"]


def verify_finalized(ops: OpsContext) -> list[str]:
    """Every finalized session's package must still hash to its recorded value and the finalization chain must be intact. Returns problems (empty == fine)."""
    from apex.research_lab.common import JsonlStore as J
    problems: list[str] = []
    prev = "0" * 64
    for r in J(ops.root / "prospective" / "finalized.jsonl").read_all():
        body = {k: v for k, v in r.items() if k != "hash"}
        if body["prev_hash"] != prev or hash_of(body) != r["hash"]:
            problems.append(f"finalization chain broken at {r['session_id']}")
        prev = r["hash"]
        try:
            m = verify_package(ops.root / r["path"])
            if m["package_hash"] != r["package_hash"]:
                problems.append(f"{r['session_id']}: package hash differs from the finalized record")
        except IntegrityError as exc:
            problems.append(f"{r['session_id']}: {exc}")
    return problems


def _session_rows(stores: Path, name: str, sid: str) -> pd.DataFrame:
    p = stores / name
    if not p.exists():
        return pd.DataFrame()
    df = pd.read_csv(p)
    return df[df["prov_session_id"] == sid] if "prov_session_id" in df else df


def _observations(store: SessionStore) -> list[dict]:
    out: list[dict] = []
    for rec in store.journal():
        if rec.get("kind") == "CYCLE_BEGIN":
            inputs = decode(rec["inputs"])
            out += [to_plain(o) for o in inputs["observations"]]
    return out


def build_package(ops: OpsContext, rt: Any, result: Any, accounting: Any, daily: dict, daily_text: str, metrics_summary: dict, availability: dict | None = None,
                  operational: dict | None = None, research_violations: list | None = None, extras: dict[str, Any] | None = None) -> Path:
    sid = rt.session.session_id
    d = evidence_dir(ops, sid)
    if (d / "MANIFEST.json").exists():
        verify_package(d)  # a complete package is immutable; a corrupt one is an error, not something to paper over
        return d
    d.mkdir(parents=True, exist_ok=True)
    stores = rt.stores_dir
    files: dict[str, str] = {}

    def put(name: str, content: str) -> None:
        tmp = d / (name + ".tmp")
        tmp.write_text(content, encoding="utf-8")
        os.replace(tmp, d / name)
        files[name] = sha256_hex((d / name).read_bytes())

    def put_json(name: str, obj: Any) -> None:
        put(name, json.dumps(jsonable(to_plain(obj)), indent=1, sort_keys=True, allow_nan=False, default=str))

    def put_csv(name: str, df: pd.DataFrame) -> None:
        put(name, df.to_csv(index=False))

    store = SessionStore(ops.paper_dir, sid)
    st = store.read_state() or {}
    put_json("session_manifest.json", {"manifest": st.get("manifest"), "counters": st.get("counters"), "state_at_package_time": st.get("state"), "config": st.get("config")})
    states = pd.read_csv(stores / "portfolio_states.csv")
    put_json("portfolio_snapshot.json", states.iloc[-1].to_dict())
    put_csv("trades.csv", _session_rows(stores, "trade_ledger.csv", sid))
    put_csv("closed_trades.csv", _session_rows(stores, "closed_trades.csv", sid))
    put_csv("orders.csv", _session_rows(stores, "paper_orders.csv", sid))
    put_csv("fills.csv", _session_rows(stores, "paper_fills.csv", sid))
    pos = pd.read_csv(stores / "position_snapshots.csv") if (stores / "position_snapshots.csv").exists() else pd.DataFrame()
    put_csv("positions.csv", pos[pos["timestamp"] == pos["timestamp"].max()] if len(pos) else pos)
    put("signals.jsonl", "\n".join(json.dumps(jsonable(o), sort_keys=True, default=str) for o in _observations(store)) + "\n")
    ev = _session_rows(stores, "portfolio_events.csv", sid)
    risk = ev[ev["event_type"].isin(RISK_EVENT_TYPES)].to_dict("records") if len(ev) and "event_type" in ev else []
    audit_risk = [r for r in ops.audit.read() if r["event_type"] in ("RISK_HALT", "RISK_WARNING", "INVARIANT_VIOLATION") and r["ids"].get("session_id") == sid]
    put_json("risk_events.json", {"portfolio_events": risk, "audit": audit_risk})
    put_json("performance_metrics.json", {"metrics": _metric_dict(result), "as_of": result.as_of, "integrity_ok": result.integrity_ok, "reconciliation": result.reconciliation,
                                          "costs": to_plain(result.costs.overall), "reporting_category": "ACTIVE_PAPER"})
    put_json("attribution.json", {dim: _attr_rows(result, dim) for dim in ("strategy", "asset", "asset_class", "regime", "direction", "holding_period", "exit_reason")})
    put_json("daily_report.json", daily)
    put("daily_report.md", daily_text + "\n")
    session_health = [e for e in ops.health.events()]
    put_json("system_health.json", {"components": ops.health.snapshot(), "events_total": len(session_health), "recent_events": session_health[-50:], "availability": availability})
    events_path = ops.gov.root / "research_events.jsonl"
    research = JsonlStore(events_path).read_all() if events_path.exists() else []
    put_json("research_events.json", {"count": len(research), "events": research[-100:], "integrity_violations": research_violations or [], "shadow_versions": [v.model_version for v in ops.gov.versions.all() if v.state.value == "SHADOW"]})
    m = rt.session
    cfg = ops.configs.get(m.config_version)
    put_json("configuration.json", {"strategy_version": m.strategy_version, "model_version": m.model_version, "feature_set_version": m.feature_set_version, "config_version": m.config_version,
                                    "config_hash": cfg.config_hash, "section_hashes": dict(cfg.section_hashes), "active_manifest_hash": m.active_manifest_hash, "code_version": m.code_version,
                                    "working_tree_clean": m.working_tree_clean, "uncommitted_file_hash": m.uncommitted_file_hash, "system_version": SYSTEM_VERSION, "data_provider": m.data_provider,
                                    "bar_frequency": m.bar_frequency})
    put_json("accounting.json", accounting)
    put_json("operational_metrics.json", metrics_summary)
    put_json("operational_summary.json", operational or {})
    ex = extras or {}
    m_ = rt.session
    put_json("release_metadata.json", ex.get("release_metadata") or {"release_version": m_.release_version or None, "git_commit": m_.code_version, "active_manifest_hash": m_.active_manifest_hash,
                                                                    "config_hash": m_.config_hash, "working_tree_clean": m_.working_tree_clean, "uncommitted_file_hash": m_.uncommitted_file_hash,
                                                                    "system_version": m_.system_version, "deployment_id": m_.deployment_id or None, "period_type": m_.period_type})
    put_json("model_metadata.json", ex.get("model_metadata") or {"strategy_id": m_.strategy_id, "strategy_version": m_.strategy_version, "model_version": m_.model_version,
                                                                 "feature_set_version": m_.feature_set_version, "config_version": m_.config_version,
                                                                 "artifact_hash": ops.gov.manifests.load_active(m_.strategy_id).artifact_hash})
    put_json("market_data_metadata.json", ex.get("market_data_metadata") or {"data_provider": m_.data_provider, "bar_frequency": m_.bar_frequency})
    put_json("data_quality.json", ex.get("data_quality") or {"status": "NOT_COLLECTED"})
    put_json("benchmark.json", ex.get("benchmark") or {"status": "NOT_COLLECTED"})
    put_json("reconciliation.json", ex.get("reconciliation") or {"accounting": accounting, "structural_problems": []})
    put_json("prospective_daily.json", ex.get("prospective_daily") or {"period_type": m_.period_type})
    put_json("incidents.json", ex.get("incidents") or [])
    put_json("drift.json", ex.get("drift") or {"status": "NOT_RUN"})
    put_json("integration.json", ex.get("integration") or {"status": "NOT_INTEGRATED"})  # Phase 17: SHADOW/OBSERVE-ONLY -- absent entirely for any session that never attached it
    put_csv("prospective_trades.csv", prospective_trades(stores, sid, ex.get("dq_flags")))
    manifest = {"session_id": sid, "system_version": SYSTEM_VERSION, "created_at": pd.Timestamp(ops.clock()).isoformat(), "files": files, "package_hash": hash_of(files)}
    tmp = d / "MANIFEST.json.tmp"
    tmp.write_text(canonical_json(manifest), encoding="utf-8")
    os.replace(tmp, d / "MANIFEST.json")
    ops.audit.record_once(AuditEventType.EVIDENCE_PACKAGE, "evidence", SYSTEM_VERSION, {"session_id": sid}, {"package_hash": manifest["package_hash"], "files": len(files)})
    return d


def verify_package(d: Path) -> dict:
    """Raises IntegrityError if any file is missing / altered or the package hash does not match. Returns the manifest."""
    mp = Path(d) / "MANIFEST.json"
    if not mp.exists():
        raise IntegrityError(f"evidence package {Path(d).name} is incomplete (no MANIFEST.json)")
    m = json.loads(mp.read_text())
    if hash_of(m["files"]) != m["package_hash"]:
        raise IntegrityError(f"evidence package {Path(d).name}: manifest hash mismatch")
    missing = [f for f in FILES if f not in m["files"]]
    if missing:
        raise IntegrityError(f"evidence package {Path(d).name} lacks required files {missing}")
    for name, h in m["files"].items():
        p = Path(d) / name
        if not p.exists() or sha256_hex(p.read_bytes()) != h:
            raise IntegrityError(f"evidence package {Path(d).name}: {name} is missing or was modified")
    return m
