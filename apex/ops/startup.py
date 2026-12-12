"""Startup safety gate (Phase 10, section 3). The trading loop does not start until every mandatory check passes.

Twelve checks, each with an explicit reason code on failure. Any critical failure -> `STARTUP_BLOCKED`. Nothing here falls back to another
strategy or model: a check that cannot be evaluated FAILS. Partial market-data trouble (some assets unavailable) is reported but is not by
itself a block; NO usable market data at all is.
"""

from __future__ import annotations

import shutil
from dataclasses import dataclass, field
from typing import Any

import pandas as pd

from apex.intraday.execution_model import simulate_fill
from apex.intraday.capital import PaperPortfolioLedger
from apex.intraday.portfolio_state import PortfolioStateTracker
from apex.intraday.position_registry import PositionRegistry
from apex.intraday.reconciliation import reconcile_portfolio
from apex.intraday.risk_engine import RiskEngine, RiskLimits
from apex.ops.audit import AuditEventType
from apex.ops.context import SYSTEM_VERSION, OpsContext
from apex.ops.feed import ValidatedFeed
from apex.ops.invariants import check_orders_fills_positions, check_persisted_stores
from apex.ops.manifest_check import verify_active_manifest
from apex.ops.runtime import RuntimeConfig
from apex.ops.session import SessionCorrupt, SessionStore, read_current_pointer
from apex.ops.state_codec import decode
from apex.ops.timeutil import MARKET_TZ, TimeIntegrityError, is_regular_session, require_aware, session_bounds
from apex.research_lab.common import IntegrityError, to_plain

CHECK_NAMES = ("Active Manifest", "Configuration", "Strategy / Model Compatibility", "Feature Compatibility", "Storage", "Portfolio State", "Position State", "Order State",
               "Market Data", "Clock / Timezone", "Execution Simulator", "Risk Engine")
MIN_FREE_BYTES = 50 * 1024 * 1024


@dataclass(frozen=True)
class GateCheck:
    name: str
    ok: bool
    code: str  # "OK" or a reason code
    detail: str = ""


@dataclass
class StartupReport:
    checks: list[GateCheck] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    recovery_required: bool = False  # an unfinished session exists: the entry point must recover it, not start a new one

    @property
    def status(self) -> str:
        return "READY" if all(c.ok for c in self.checks) else "STARTUP_BLOCKED"

    @property
    def reason_codes(self) -> list[str]:
        return [c.code for c in self.checks if not c.ok]

    def as_dict(self) -> dict:
        return {"status": self.status, "reason_codes": self.reason_codes, "recovery_required": self.recovery_required, "warnings": list(self.warnings),
                "checks": [{"name": c.name, "ok": c.ok, "code": c.code, "detail": c.detail} for c in self.checks]}


def _find(names: dict[str, tuple[bool, str]], *keys: str, required: bool = True) -> list[tuple[str, str]]:
    """Failing (or, when `required`, missing = never evaluated) manifest sub-checks. A check that could not be evaluated FAILS: it never passes vacuously."""
    out = []
    for k in keys:
        if k not in names:
            if required:
                out.append((k, "not evaluated: no verified active manifest to check against"))
        elif not names[k][0]:
            out.append((k, names[k][1]))
    return out


def load_prior_engine(ops: OpsContext) -> tuple[Any | None, dict]:
    """The most recent persisted engine state without side effects: (engine or None, info). Raises SessionCorrupt / IntegrityError if unreadable."""
    sid = read_current_pointer(ops.paper_dir)
    if sid is None:
        return None, {"session_id": None, "state": None}
    store = SessionStore(ops.paper_dir, sid)
    st = store.read_state()
    if st is None:
        raise SessionCorrupt(f"session {sid} has no state file")
    for seq in reversed(store.snapshot_seqs()):
        try:
            enc, _ = store.read_snapshot(seq)
            return decode(enc), {"session_id": sid, "state": st["state"], "snapshot_seq": seq, "pending_cycles": len(store.pending_cycles())}
        except SessionCorrupt:
            continue
    raise SessionCorrupt(f"session {sid}: no valid engine snapshot")


def run_startup_gate(ops: OpsContext, runtime_config: RuntimeConfig, tickers: list[str], feed: ValidatedFeed | None = None, signal_source: Any | None = None,
                     now: pd.Timestamp | None = None, signal_source_error: str | None = None, extra_checks: list[GateCheck] | None = None) -> StartupReport:
    rep = StartupReport()
    add = lambda name, ok, code="OK", detail="": rep.checks.append(GateCheck(name, bool(ok), "OK" if ok else code, detail))  # noqa: E731
    strategy_id = runtime_config.strategy_id

    # ---- manifest-derived checks (one verification, several views of it)
    ver = verify_active_manifest(ops, strategy_id)
    names = {n: (ok, d) for n, ok, d in ver.checks}
    if not ver.ok and "manifest_present" in names and not names["manifest_present"][0]:
        add(CHECK_NAMES[0], False, "ACTIVE_MANIFEST_MISSING", names["manifest_present"][1])
    else:
        bad = _find(names, "activation_log_chain", "manifest_present", "manifest_hash", "schema", "artifact_hash") + _find(names, "dataset_reference", required=False)
        add(CHECK_NAMES[0], not bad, "ACTIVE_MANIFEST_INVALID", "; ".join(f"{k}: {d}" for k, d in bad))
    m = ver.manifest

    # ---- configuration
    cfg_problems: list[str] = [f"{k}: {d}" for k, d in _find(names, "configuration_registered", "configuration_compatibility", "configuration_strategy_section")]
    try:
        ops.configs.all()  # re-hashes every registered version
    except IntegrityError as exc:
        cfg_problems.append(f"registry: {exc}")
    if m is not None and not cfg_problems:
        cfg = ops.configs.get(m.configuration_version)
        effective = to_plain(runtime_config.risk_limits or RiskLimits())
        if cfg.sections["portfolio_risk"].get("risk_limits") != effective:
            cfg_problems.append("runtime risk limits differ from the registered configuration's portfolio_risk section")
        art_universe = set()
        try:
            art_universe = set(cfg.sections["strategy"].get("universe", []))
        except Exception:  # noqa: BLE001
            cfg_problems.append("configuration has no strategy universe")
        extra = sorted(set(tickers) - art_universe)
        if extra or not tickers:
            cfg_problems.append(f"configured tickers {extra or '[]'} are not in the frozen strategy universe" if tickers else "no tickers configured")
    if runtime_config.initial_cash <= 0:
        cfg_problems.append("initial_cash must be positive")
    add(CHECK_NAMES[1], not cfg_problems, "CONFIGURATION_INCONSISTENT", "; ".join(cfg_problems))

    # ---- strategy/model + feature compatibility
    sm = _find(names, "model_registered", "model_state", "single_active_version", "strategy_compatibility") + _find(names, "model_loadable", required=False)
    if signal_source is not None and m is not None and getattr(signal_source, "strategy_version", None) != m.strategy_version:
        sm.append(("signal_source", f"signal source is for {getattr(signal_source, 'strategy_version', None)!r}, manifest says {m.strategy_version!r}"))
    if signal_source is not None and m is not None and getattr(signal_source, "model_version", None) != m.model_version:
        sm.append(("signal_source", f"signal source model {getattr(signal_source, 'model_version', None)!r} != manifest model {m.model_version!r}"))
    if signal_source_error:
        sm.append(("signal_source", signal_source_error))
    add(CHECK_NAMES[2], not sm, "STRATEGY_MODEL_INCOMPATIBLE", "; ".join(f"{k}: {d}" for k, d in sm))
    fc = _find(names, "feature_compatibility")
    add(CHECK_NAMES[3], not fc, "FEATURE_INCOMPATIBLE", "; ".join(f"{k}: {d}" for k, d in fc))

    # ---- storage
    sp: list[str] = []
    try:
        ops.paper_dir.mkdir(parents=True, exist_ok=True)
        probe = ops.paper_dir / ".startup_probe"
        probe.write_text("ok", encoding="utf-8")
        if probe.read_text(encoding="utf-8") != "ok":
            sp.append("write/read-back mismatch")
        probe.unlink()
        if shutil.disk_usage(ops.paper_dir).free < MIN_FREE_BYTES:
            sp.append("less than 50 MB free")
    except OSError as exc:
        sp.append(f"paper directory not writable ({type(exc).__name__})")
    for label, fn in (("audit log", ops.audit.verify_chain), ("activation log", ops.gov.manifests.verify_chain), ("health log", ops.health.events)):
        try:
            fn()
        except (IntegrityError, OSError, ValueError) as exc:
            sp.append(f"{label}: {type(exc).__name__}")
    add(CHECK_NAMES[4], not sp, "STORAGE_UNAVAILABLE_OR_CORRUPT", "; ".join(sp))

    # ---- portfolio / position / order state (from persisted state, if any)
    engine: Any = None
    info: dict = {}
    try:
        engine, info = load_prior_engine(ops)
        rep.recovery_required = info.get("state") not in (None, "CLOSED")
    except (SessionCorrupt, IntegrityError, OSError, ValueError) as exc:
        add(CHECK_NAMES[5], False, "PORTFOLIO_STATE_UNREADABLE", f"{type(exc).__name__}: {exc}"[:200])
        add(CHECK_NAMES[6], False, "POSITION_STATE_UNVERIFIED", "portfolio state unreadable")
        add(CHECK_NAMES[7], False, "ORDER_STATE_UNVERIFIED", "portfolio state unreadable")
    else:
        if engine is None:
            add(CHECK_NAMES[5], True, detail="no prior session: starts from the configured initial cash")
            add(CHECK_NAMES[6], True, detail="no prior positions")
            add(CHECK_NAMES[7], True, detail="no prior orders")
        else:
            rec = reconcile_portfolio(engine.ledger, engine.position_registry, engine.order_history, pd.Timestamp(ops.clock()))
            store_problems = check_persisted_stores(ops.paper_dir / "stores")
            pos_codes = [i.code for i in rec.issues if "POSITION" in i.code.upper() or "QUANTITY" in i.code.upper()]
            add(CHECK_NAMES[5], not [i for i in rec.issues if i.code not in pos_codes] and not store_problems, "PORTFOLIO_STATE_INCONSISTENT",
                f"issues {[i.code for i in rec.issues if i.code not in pos_codes]}, stores {[p.code for p in store_problems]}")
            add(CHECK_NAMES[6], not pos_codes, "POSITION_STATE_INCONSISTENT", f"position issues {pos_codes}")
            oi = check_orders_fills_positions(engine)
            add(CHECK_NAMES[7], not oi, "ORDER_STATE_INCONSISTENT", f"{[v.code for v in oi]}")

    # ---- market data
    if feed is None:
        add(CHECK_NAMES[8], False, "MARKET_DATA_NOT_CONFIGURED", "no data feed supplied")
    else:
        try:
            t = require_aware(now if now is not None else ops.clock(), "now")
            conn = getattr(getattr(feed, "source", None), "connectivity", None)
            if conn is not None and not is_regular_session(t):
                # Outside regular hours no intraday bar is expected: what can be verified is that the provider answers (and is not stale beyond a few days).
                healthy, why = conn()
                add(CHECK_NAMES[8], healthy, "MARKET_DATA_UNAVAILABLE", why)
                if healthy:
                    rep.warnings.append(f"market closed at {t}: provider connectivity verified ({why}); intraday data is verified again when the session starts")
                res = None
            else:
                res = feed.probe(list(tickers), t)
            if res is None:
                pass
            elif not res.slices:
                add(CHECK_NAMES[8], False, "MARKET_DATA_UNAVAILABLE", f"no usable data for any of {len(tickers)} tickers ({sorted({i.code.value for i in res.issues})})")
            else:
                add(CHECK_NAMES[8], True)
                if res.excluded:
                    rep.warnings.append(f"market data unavailable for {sorted(res.excluded)}: those assets will not trade until data validates")
        except Exception as exc:  # noqa: BLE001
            add(CHECK_NAMES[8], False, "MARKET_DATA_PROBE_FAILED", f"{type(exc).__name__}")

    # ---- clock / timezone
    cp: list[str] = []
    try:
        a, b = require_aware(ops.clock(), "clock"), require_aware(ops.clock(), "clock")
        if b < a:
            cp.append("clock went backwards between two reads")
        pd.Timestamp("2024-01-02 15:00", tz="UTC").tz_convert(MARKET_TZ)
        if session_bounds("2024-01-02") is None:
            cp.append("trading calendar has no session for a known trading day")
    except TimeIntegrityError as exc:
        cp.append(str(exc))
    except Exception as exc:  # noqa: BLE001
        cp.append(f"timezone/calendar unavailable ({type(exc).__name__})")
    add(CHECK_NAMES[9], not cp, "CLOCK_OR_TIMEZONE_INVALID", "; ".join(cp))

    # ---- execution simulator
    ep: list[str] = []
    try:
        f = simulate_fill("buy", 10, pd.Timestamp("2024-01-02 15:00", tz="UTC"), 99.9, 100.1, 100.0)
        s = simulate_fill("sell", 10, pd.Timestamp("2024-01-02 15:00", tz="UTC"), 99.9, 100.1, 100.0)
        if not (f.execution_price >= 100.0 - 1e-9 and s.execution_price <= 100.0 + 1e-9 and f.fees >= 0 and s.fees >= 0):
            ep.append("simulated fills are on the wrong side of the mid or fees are negative")
    except Exception as exc:  # noqa: BLE001
        ep.append(f"{type(exc).__name__}")
    add(CHECK_NAMES[10], not ep, "EXECUTION_SIMULATOR_FAILED", "; ".join(ep))

    # ---- risk engine
    rp: list[str] = []
    try:
        limits = runtime_config.risk_limits or RiskLimits()
        if not (0 < limits.max_position_weight_pct <= 1 and limits.max_positions > 0 and limits.risk_halt_enabled):
            rp.append("risk limits are not sane (weight cap, position cap, halt enabled)")
        risk = RiskEngine(limits)  # the risk engine alone: no trading engine (and no manifest opt-out) is needed to probe it
        risk.evaluate_exit(None, True)
        flat = PortfolioStateTracker("startup-probe", runtime_config.initial_cash).build(PaperPortfolioLedger(runtime_config.initial_cash), PositionRegistry(), {},
                                                                                         pd.Timestamp("2024-01-02 15:00", tz="UTC"))
        if risk.check_halt_conditions(flat) is not None:
            rp.append("risk engine halts a flat, untouched portfolio")
    except Exception as exc:  # noqa: BLE001
        rp.append(f"{type(exc).__name__}: {exc}"[:160])
    add(CHECK_NAMES[11], not rp, "RISK_ENGINE_FAILED", "; ".join(rp))
    rep.checks.extend(extra_checks or [])
    return rep


def enforce_startup_gate(ops: OpsContext, report: StartupReport) -> None:
    """Record the outcome (audit + health). Raises `StartupBlocked` when blocked."""
    if report.status == "READY":
        return
    ops.audit.record(AuditEventType.STARTUP_BLOCKED, "startup", SYSTEM_VERSION, {"reason_codes": report.reason_codes},
                     {c.name: c.detail for c in report.checks if not c.ok}, "ERROR")
    raise StartupBlocked(report)


class StartupBlocked(RuntimeError):
    def __init__(self, report: StartupReport) -> None:
        self.report = report
        super().__init__("STARTUP_BLOCKED: " + ", ".join(report.reason_codes))
