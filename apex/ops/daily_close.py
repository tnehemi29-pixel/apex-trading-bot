"""End-to-end accounting reconciliation and the daily close (Phase 10, sections 12-13, 24).

Reconciliation is computed from PERSISTED records and the engine ledger, never from numbers entered by hand:

  Starting equity + gross trading P&L (at mid) - fees - slippage (+/- valid adjustments) = ending equity           (Phase 7 cost waterfall)
  realized P&L + unrealized P&L (+ valid adjustments) = portfolio P&L = ending equity - starting equity           (portfolio snapshot)
  initial cash + sum of cash flows of every recorded fill = ledger cash                                          (independent cash rebuild)
  ledger cash + long exposure - short exposure = equity                                                          (Phase 6 convention)

Any unexplained difference above the documented tolerance (0.05, a cent-scale rounding allowance) fails the session: it is left HALTED, not CLOSED.
There are no "valid adjustments" in the current system (no dividends, borrow or financing model); the field exists so a future one must be explicit.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import pandas as pd

from apex.intraday.reconciliation import reconcile_portfolio
from apex.ops.invariants import TOL, check_orders_fills_positions, check_persisted_stores
from apex.ops.session import S
from apex.performance.common import PerformanceConfig
from apex.performance.daily import build_daily_performance, daily_performance_dict, render_daily_text
from apex.performance.engine import PerformanceEngine, PerformanceResult, load_inputs


@dataclass
class AccountingStatement:
    starting_equity: float
    gross_trading_pnl_mid: float
    fees: float
    slippage: float
    adjustments: dict[str, float]
    ending_equity_ledger: float
    ending_equity_expected: float
    unexplained_equity: float
    realized_pnl: float
    unrealized_pnl: float
    portfolio_pnl: float
    unexplained_pnl: float
    cash_ledger: float
    cash_rebuilt: float
    unexplained_cash: float
    unexplained_equity_composition: float
    checks: list[tuple[str, bool, str]] = field(default_factory=list)
    tolerance: float = TOL

    @property
    def ok(self) -> bool:
        return all(ok for _, ok, _ in self.checks)

    @property
    def failures(self) -> list[str]:
        return [f"{n}: {d}" for n, ok, d in self.checks if not ok]


def _multiplier_map(stores) -> dict[str, float]:
    out: dict[str, float] = {}
    for name in ("trade_ledger.csv", "closed_trades.csv"):
        p = stores / name
        if p.exists():
            df = pd.read_csv(p)
            if "candidate_id" in df and "contract_multiplier" in df:
                out.update(dict(zip(df["candidate_id"].astype(str), df["contract_multiplier"].astype(float))))
    return out


def rebuild_cash(engine: Any, initial_cash: float, stores) -> tuple[float, list[str]]:
    """initial cash + every recorded fill's cash flow (buy: -(qty*mult*price + fees); sell: +(qty*mult*price - fees)), from the order history."""
    mult = _multiplier_map(stores)
    problems: list[str] = []
    cash = initial_cash
    for o in engine.order_history:
        filled = sum(f.quantity for f in o.fills)
        if not o.fills:
            continue
        m = mult.get(str(o.candidate_id))
        if m is None:
            m = 1.0 if o.asset_class == "ETF" else None
        if m is None:
            problems.append(f"order {o.order_id}: contract multiplier for {o.asset_class} cannot be established from the persisted records")
            m = 100.0 if o.asset_class == "OPTION" else 1.0
        gross = sum(f.quantity * m * f.price for f in o.fills)
        cash += (-(gross + o.fees) if o.direction == "buy" else (gross - o.fees))
        if abs(filled - (o.quantity - o.remaining_quantity)) > 1e-6:
            problems.append(f"order {o.order_id}: fills sum to {filled} but quantity - remaining is {o.quantity - o.remaining_quantity}")
    return cash, problems


def compute_performance(stores, portfolio_id: str, initial_equity: float, configuration_version: str = "UNRECORDED", system_version: str = "UNRECORDED",
                        benchmark_closes: dict[str, pd.Series] | None = None, as_of: pd.Timestamp | None = None, config: PerformanceConfig | None = None) -> PerformanceResult:
    cfg = config or PerformanceConfig(configuration_version=configuration_version, system_version=system_version)
    inputs = load_inputs(stores / "portfolio_states.csv", stores / "position_snapshots.csv", stores / "trade_ledger.csv", stores / "closed_trades.csv",
                         benchmark_closes=benchmark_closes or {}, initial_equity=initial_equity, portfolio_id=portfolio_id)
    return PerformanceEngine(cfg).evaluate(inputs, as_of)


def reconcile_accounting(engine: Any, result: PerformanceResult, stores, initial_cash: float, tol: float = TOL) -> AccountingStatement:
    states = pd.read_csv(stores / "portfolio_states.csv")
    last = states.iloc[-1]
    start = float(result.initial_equity if result.initial_equity is not None else initial_cash)
    ending = float(last["equity"])
    c = result.costs.overall
    expected_end = start + c.gross_pnl_mid - c.fees - c.slippage
    rebuilt_cash, cash_problems = rebuild_cash(engine, initial_cash, stores)
    realized, unreal = float(last["realized_pnl"]), float(last["unrealized_pnl"])
    checks: list[tuple[str, bool, str]] = []

    def chk(name: str, ok: bool, detail: str = "") -> None:
        checks.append((name, bool(ok), detail))

    d_eq = ending - expected_end
    chk("equity_waterfall", abs(d_eq) <= tol, f"ending {ending:.4f} vs start + gross - fees - slippage = {expected_end:.4f} (diff {d_eq:+.4f})")
    d_pnl = (realized + unreal) - (ending - start)
    chk("realized_plus_unrealized", abs(d_pnl) <= tol, f"realized {realized:.4f} + unrealized {unreal:.4f} vs equity change {ending - start:.4f} (diff {d_pnl:+.4f})")
    d_cash = float(engine.ledger.cash) - rebuilt_cash
    chk("cash_rebuild", abs(d_cash) <= tol and not cash_problems, f"ledger cash {engine.ledger.cash:.4f} vs rebuilt {rebuilt_cash:.4f} (diff {d_cash:+.4f}) {cash_problems[:2]}")
    chk("snapshot_cash_matches_ledger", abs(float(last["cash"]) - float(engine.ledger.cash)) <= tol, f"snapshot cash {float(last['cash']):.4f} vs ledger {engine.ledger.cash:.4f}")
    d_comp = ending - (float(last["cash"]) + float(last["long_exposure"]) - float(last["short_exposure"]))
    chk("equity_composition", abs(d_comp) <= tol, f"equity vs cash + long - short (diff {d_comp:+.4f})")
    rec = result.reconciliation
    chk("trade_pnl_vs_portfolio", bool(rec.get("reconciles")), f"portfolio {rec.get('portfolio_total_pnl')} vs trades {rec.get('trade_derived_total_pnl')} (diff {rec.get('difference')})")
    chk("performance_integrity", bool(result.integrity_ok), f"{[i.code for i in result.issues if i.severity == 'ERROR'][:3]}")
    return AccountingStatement(start, c.gross_pnl_mid, c.fees, c.slippage, {}, ending, expected_end, d_eq, realized, unreal, ending - start, d_pnl, float(engine.ledger.cash),
                               rebuilt_cash, d_cash, d_comp, checks, tol)


@dataclass
class CloseReport:
    session_id: str
    date: str
    status: str  # CLOSED | FAILED
    steps: list[tuple[str, str, str]] = field(default_factory=list)  # (step, OK|FAILED, detail)
    accounting: AccountingStatement | None = None
    daily_report: dict | None = None
    daily_report_text: str = ""
    performance: PerformanceResult | None = None
    evidence_dir: str | None = None
    sync: dict | None = None
    post_close: dict | None = None  # Phase 11: milestone / weekly / monthly reports produced after the finalization

    @property
    def ok(self) -> bool:
        return self.status == "CLOSED"


def structural_reconciliation(rt) -> list[str]:
    """Orders / fills / positions / reservations / persisted stores. Empty when clean."""
    eng = rt.engine
    problems = [f"{i.code}: {i.detail}" for i in reconcile_portfolio(eng.ledger, eng.position_registry, eng.order_history, pd.Timestamp(rt.ops.clock())).issues]
    problems += [f"{v.code}: {v.detail}" for v in check_orders_fills_positions(eng)]
    problems += [f"{v.code}: {v.detail}" for v in check_persisted_stores(rt.stores_dir)]
    open_res = [r for r in eng.ledger._reservations.values() if r.status.name == "ACTIVE"]
    if open_res:
        problems.append(f"ORPHAN_RESERVATIONS: {len(open_res)} capital reservation(s) still ACTIVE at close")
    return problems


SIMULATED_BANNER = "DATA SOURCE: SIMULATED (synthetic market; not real prices) -- ACTIVE_PAPER portfolio, never historical or shadow data"


def daily_report_bundle(result: PerformanceResult, date: str, data_provider: str = "") -> tuple[dict, str]:
    dp = build_daily_performance(result, date)
    text = render_daily_text(dp)
    structured = daily_performance_dict(dp)
    structured["reporting_category"] = "ACTIVE_PAPER"
    if data_provider == "simulated":
        text = SIMULATED_BANNER + "\n" + text
        structured["data_source"] = "SIMULATED"
    return structured, text


def halted_for(rt) -> bool:
    return rt.state == S.HALTED
