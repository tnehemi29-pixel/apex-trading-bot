"""Portfolio data export layer for APEX-V1 prospective paper trading.

Builds a structured JSON snapshot of the day's portfolio state for an
external consumer (a portfolio-tracking dashboard). This module is
read-only with respect to strategy state -- it only reads already-computed
decisions, ledger rows, and equity history, and never influences sizing,
gating, or order submission.

APEX does not trade options; `options` is always an empty list rather than
a fabricated one. Fields the system genuinely does not track (per-trade
slippage, per-trade realized P&L) are emitted as `null`, never invented.
"""

from typing import Optional

import pandas as pd

from apex.data.loader import load_ohlcv
from apex.execution.broker.base import AccountInfo, Position
from apex.execution.prospective_ledger import load_equity_curve, load_ledger

# APEX does not classify instruments anywhere else in the codebase (the
# strategy itself is asset-class-agnostic); this mapping exists solely to
# label the export payload and has no bearing on sizing or gating.
ASSET_CLASS_MAP = {
    "VEA": "international_equity_etf",
    "XLF": "sector_equity_etf",
    "SPY": "us_equity_etf",
    "IWM": "us_equity_etf",
    "TLT": "long_treasury_etf",
    "IEF": "intermediate_treasury_etf",
    "SHY": "short_treasury_etf",
    "AGG": "aggregate_bond_etf",
}


def _asset_class(ticker: str) -> str:
    return ASSET_CLASS_MAP.get(ticker, "unknown")


def _portfolio_metrics(equity_curve: pd.DataFrame, account: AccountInfo) -> dict:
    total_value = account.equity
    cash = account.cash
    invested_value = total_value - cash

    curve = equity_curve.sort_values("date").drop_duplicates("date", keep="last") if not equity_curve.empty else equity_curve

    if len(curve) >= 1:
        initial_equity = float(curve["equity"].iloc[0])
        total_pnl = total_value - initial_equity
        total_return = (total_value / initial_equity - 1) if initial_equity else None
    else:
        total_pnl = None
        total_return = None

    if len(curve) >= 2:
        prior_equity = float(curve["equity"].iloc[-2])
        daily_pnl = total_value - prior_equity
    else:
        daily_pnl = 0.0  # first observed day -- no prior snapshot to diff against

    if len(curve) >= 1:
        peak = float(curve["equity"].cummax().iloc[-1])
        peak = max(peak, total_value)  # today's live equity may exceed the last *recorded* snapshot
        drawdown = (total_value - peak) / peak if peak else 0.0
    else:
        drawdown = 0.0

    return {
        "total_value": total_value,
        "cash": cash,
        "invested_value": invested_value,
        "daily_pnl": daily_pnl,
        "total_pnl": total_pnl,
        "total_return": total_return,
        "drawdown": drawdown,
    }


def _benchmark_metrics(outcomes: dict, equity_curve: pd.DataFrame, data_provider) -> dict:
    spy_outcome = outcomes.get("SPY")
    spy_return = None
    if spy_outcome is not None and spy_outcome.error is None:
        spy_return = spy_outcome.benchmark_return

    spy_value = None
    curve = equity_curve.sort_values("date").drop_duplicates("date", keep="last") if not equity_curve.empty else equity_curve
    if len(curve) >= 1 and data_provider is not None:
        try:
            inception_date = pd.Timestamp(curve["date"].iloc[0])
            initial_equity = float(curve["equity"].iloc[0])
            start = (inception_date - pd.Timedelta(days=10)).strftime("%Y-%m-%d")
            end = pd.Timestamp.today().strftime("%Y-%m-%d")
            df, _ = load_ohlcv(data_provider, "SPY", start, end)
            inception_price = float(df["close"].asof(inception_date))
            current_price = float(df["close"].iloc[-1])
            if inception_price:
                spy_value = initial_equity * (current_price / inception_price)
        except Exception:
            spy_value = None  # benchmark reconstruction is best-effort, never blocks the export

    return {"spy_value": spy_value, "spy_return": spy_return}


def _position_entries(positions: list[Position], outcomes: dict, total_value: float, strategy_version: str) -> list[dict]:
    entries = []
    for p in positions:
        outcome = outcomes.get(p.symbol)
        signal = None
        regime = None
        if outcome is not None and outcome.error is None and outcome.decision is not None:
            signal = outcome.decision.expected_return
            regime = outcome.decision.regime

        current_price = (p.market_value / p.qty) if p.qty else p.avg_entry_price
        cost_basis = p.avg_entry_price * p.qty
        return_pct = (p.unrealized_pl / abs(cost_basis)) if cost_basis else None
        weight = (p.market_value / total_value) if total_value else None

        entries.append({
            "ticker": p.symbol,
            "asset_class": _asset_class(p.symbol),
            "strategy_id": strategy_version,
            "quantity": p.qty,
            "entry_price": p.avg_entry_price,
            "current_price": current_price,
            "market_value": p.market_value,
            "unrealized_pnl": p.unrealized_pl,
            "return_pct": return_pct,
            "weight": weight,
            "signal": signal,
            "regime": regime,
        })
    return entries


def _trade_entries(ledger_today: pd.DataFrame, run_at: str) -> list[dict]:
    trades = []
    for _, row in ledger_today.iterrows():
        if row.get("action") not in ("buy", "sell"):
            continue
        qty = abs(float(row["delta_qty"])) if pd.notna(row.get("delta_qty")) else None
        price = float(row["execution_price"]) if pd.notna(row.get("execution_price")) else None
        cost_bps = float(row["transaction_cost_bps"]) if pd.notna(row.get("transaction_cost_bps")) else None
        fees = (qty * price * cost_bps / 10_000) if (qty is not None and price is not None and cost_bps is not None) else None
        signal = float(row["signal_expected_return"]) if pd.notna(row.get("signal_expected_return")) else None
        regime = row["regime"] if pd.notna(row.get("regime")) and row.get("regime") else None

        trades.append({
            "trade_id": row["trade_id"],
            "timestamp": run_at,
            "ticker": row["ticker"],
            "asset_class": _asset_class(row["ticker"]),
            "strategy_id": row["strategy_version"],
            "action": row["action"],
            "quantity": qty,
            "price": price,
            "fees": fees,
            "slippage": None,  # not tracked by the execution layer
            "realized_pnl": None,  # broker does not report per-trade realized P&L
            "signal": signal,
            "regime": regime,
        })
    return trades


def _signal_entries(outcomes: dict) -> list[dict]:
    signals = []
    for ticker, outcome in outcomes.items():
        if outcome.error:
            signals.append({
                "ticker": ticker, "regime": None, "signal": None, "confidence": None,
                "action": None, "gated_flat": None, "error": outcome.error,
            })
            continue
        d = outcome.decision
        signals.append({
            "ticker": ticker, "regime": d.regime, "signal": d.expected_return,
            "confidence": d.confidence, "action": d.action, "gated_flat": d.gated_flat,
            "error": None,
        })
    return signals


def _risk_metrics(positions: list[Position], portfolio: dict) -> dict:
    total_value = portfolio["total_value"]
    if not positions or not total_value:
        return {
            "gross_exposure": 0.0,
            "num_active_positions": 0,
            "max_position_weight": 0.0,
            "cash_pct": (portfolio["cash"] / total_value) if total_value else None,
        }
    weights = [abs(p.market_value) / total_value for p in positions]
    return {
        "gross_exposure": sum(weights),
        "num_active_positions": len([p for p in positions if p.qty != 0]),
        "max_position_weight": max(weights),
        "cash_pct": portfolio["cash"] / total_value,
    }


def _system_status(outcomes: dict, git_commit: str, run_at: str, strategy_version: str, account: AccountInfo) -> dict:
    errors = [{"ticker": t, "error": o.error} for t, o in outcomes.items() if o.error]
    return {
        "run_at": run_at,
        "git_commit": git_commit,
        "strategy_version": strategy_version,
        "broker_verified_paper": account.is_paper,
        "n_tickers": len(outcomes),
        "n_errors": len(errors),
        "errors": errors,
        "data_provider": "yfinance",
    }


def build_daily_export(
    outcomes: dict,
    account: AccountInfo,
    positions: list[Position],
    ledger_path,
    equity_curve_path,
    git_commit: str,
    run_date: str,
    run_at: str,
    strategy_version: str,
    data_provider=None,
) -> dict:
    """Assembles the full export payload. Pure function of already-computed
    state -- takes no action against the broker and does not affect sizing,
    gating, or order submission.
    """
    equity_curve = load_equity_curve(equity_curve_path)
    ledger = load_ledger(ledger_path)
    if ledger.empty:
        ledger_today = ledger
    else:
        ledger_today = ledger[ledger["date"].dt.strftime("%Y-%m-%d") == run_date]

    portfolio = _portfolio_metrics(equity_curve, account)

    return {
        "timestamp": run_at,
        "strategy_version": strategy_version,
        "portfolio": portfolio,
        "benchmark": _benchmark_metrics(outcomes, equity_curve, data_provider),
        "positions": _position_entries(positions, outcomes, portfolio["total_value"], strategy_version),
        "trades": _trade_entries(ledger_today, run_at),
        "signals": _signal_entries(outcomes),
        "risk": _risk_metrics(positions, portfolio),
        "options": [],  # APEX does not trade options
        "research_notes": (
            f"{strategy_version} frozen strategy per research/prospective_v1_spec.md. "
            f"Regime-gated, {len(outcomes)}-ticker universe. No manual overrides this run."
        ),
        "system_status": _system_status(outcomes, git_commit, run_at, strategy_version, account),
    }
