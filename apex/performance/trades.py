"""Position/trade-level attribution table (spec sections 5, 29).

One row per POSITION LIFECYCLE (identified by the entry candidate_id, which
is unique per entry fill), built from the intraday engine's persisted
records:

  * TradeLedger (entry_store)        -> entry fill, costs, entry-side context
  * ClosedTrades (exit_store)        -> one row per exit fill (partial or full)
  * position snapshots (portfolio)   -> the still-open remainder, marked at
                                        the latest portfolio snapshot

Nothing is recomputed from prices: every P&L component is either persisted
or derived by an identity that is cross-checked and reported when violated.

Cost/P&L identities (all in dollars, options include the contract multiplier):
    gross_pnl_fill  = sum(closed.gross_pnl)                   (price P&L at simulated fills)
    exit_fees       = sum(closed.fees)
    entry_fee_share = gross_pnl_fill - exit_fees - realized_net (the pro-rata entry fee the registry charged;
                      cross-checked against the ledger's entry fees for fully closed positions)
    realized_net    = sum(closed.realized_pnl)
    slippage        = entry_slippage_share + sum(closed.slippage)      [entry share = ledger slippage * qty_closed/qty_entered]
    gross_pnl_mid   = gross_pnl_fill + slippage                (P&L had every fill happened at the mid/expected price)
    ==> realized_net = gross_pnl_mid - slippage - fees          (exact by construction)
For the open remainder the same holds with unrealized P&L (marked at the
latest snapshot's mark price, which has no exit slippage/fee yet).
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from apex.performance.common import IntegrityIssue, PerformanceConfig
from apex.performance.equity_series import local_date, parse_utc
from apex.performance.provenance import classify

QTY_EPS = 1e-9

POSITION_COLUMNS = [
    "position_key", "position_id", "ticker", "asset_class", "strategy_id", "strategy_version", "model_version", "direction",
    "status", "regime_at_entry", "regime_at_exit", "signal", "signal_strength", "confidence", "forecast_vol",
    "entry_timestamp", "exit_timestamp", "entry_price", "exit_price", "quantity_entered", "quantity_closed", "quantity_open",
    "contract_multiplier", "entry_notional", "closed_notional", "gross_pnl_fill_realized", "gross_pnl_mid_realized",
    "exit_fees", "entry_fee_share_realized", "fees_realized", "slippage_realized", "realized_net", "unrealized_net",
    "unrealized_gross_fill", "remaining_entry_fees", "slippage_open", "gross_pnl_mid_open", "net_pnl", "gross_pnl_mid",
    "fees", "slippage", "return_pct", "holding_seconds", "holding_is_open", "exit_reason", "mfe", "mae", "avg_spread",
    "mark_price", "entry_costs_known", "research_label", "entry_date",
    "underlying", "contract_id", "expiration", "strike", "option_type", "dte_at_entry", "dte_at_exit",
    "iv_at_entry", "iv_at_exit", "delta_at_entry", "delta_at_exit",
]

_LEDGER_TEXT = ["candidate_id", "ticker", "asset_class", "strategy_version", "model_version", "regime", "direction", "option_symbol", "underlying", "option_type", "expiration"]
_LEDGER_NUM = ["signal", "confidence", "position_size", "expected_price", "fill_price", "spread", "slippage", "fees", "contract_multiplier",
               "forecast_vol", "strike", "dte_at_entry", "iv_at_entry", "delta_at_entry"]
_CLOSED_NUM = ["entry_price", "exit_price", "quantity_exited", "remaining_quantity", "spread", "slippage", "fees", "realized_pnl", "gross_pnl",
               "return_pct", "holding_period_seconds", "max_favorable_excursion", "max_adverse_excursion", "contract_multiplier",
               "dte_at_exit", "iv_at_exit", "delta_at_exit"]


def _ensure(df: pd.DataFrame, cols: list[str], numeric: bool) -> pd.DataFrame:
    df = df.copy()
    for c in cols:
        if c not in df.columns:
            df[c] = np.nan if numeric else None
        elif numeric:
            df[c] = pd.to_numeric(df[c], errors="coerce")
    return df


def _pick(L, last, in_ledger: bool, ledger_col: str, closed_col: str):
    """Entry-side value from the ledger row when present, else the exit record's copy, else None."""
    if in_ledger and pd.notna(L[ledger_col]):
        return L[ledger_col]
    if last is not None and pd.notna(last[closed_col]):
        return last[closed_col]
    return None


def build_position_table(
    trade_ledger: pd.DataFrame,
    closed_trades: pd.DataFrame,
    position_snapshots: pd.DataFrame,
    config: PerformanceConfig,
    as_of: pd.Timestamp | None = None,
    snapshot_timestamp: pd.Timestamp | None = None,
) -> tuple[pd.DataFrame, list[IntegrityIssue], pd.DataFrame]:
    """Returns (position table, integrity issues, cleaned exit legs).

    `position_snapshots` are the persisted per-position marks; only rows at
    `snapshot_timestamp` (the last portfolio snapshot used) describe open
    positions. `as_of` excludes any record created after it (no look-ahead)."""
    issues: list[IntegrityIssue] = []
    tol = config.metrics.reconciliation_tolerance

    ledger = pd.DataFrame() if trade_ledger is None else trade_ledger.copy()
    closed = pd.DataFrame() if closed_trades is None else closed_trades.copy()
    snaps = pd.DataFrame() if position_snapshots is None else position_snapshots.copy()

    # ---- ledger -----------------------------------------------------------------
    if len(ledger):
        ledger = _ensure(_ensure(ledger, _LEDGER_TEXT, False), _LEDGER_NUM, True)
        ledger["created_at"] = parse_utc(ledger["created_at"], "trade_ledger.created_at", issues)
        ledger = ledger[ledger["created_at"].notna()]
        if as_of is not None:
            ledger = ledger[ledger["created_at"] <= as_of]
        dup = ledger.duplicated("candidate_id", keep="first")
        if dup.any():
            issues.append(IntegrityIssue("DUPLICATE_TRADE", f"{int(dup.sum())} duplicate entry candidate_id(s) in trade ledger; first kept", "ERROR"))
            ledger = ledger[~dup]
        ledger = ledger.set_index("candidate_id", drop=False)

    # ---- closed legs ------------------------------------------------------------
    if len(closed):
        closed = _ensure(_ensure(closed, ["position_id", "entry_candidate_id", "candidate_id", "ticker", "asset_class", "strategy_version", "model_version",
                                          "entry_signal", "exit_signal", "entry_regime", "exit_regime", "exit_reason", "direction"], False), _CLOSED_NUM, True)
        closed["created_at"] = parse_utc(closed["created_at"], "closed_trades.created_at", issues)
        closed = closed[closed["created_at"].notna()]
        if as_of is not None:
            closed = closed[closed["created_at"] <= as_of]
        dup = closed.duplicated(["position_id", "candidate_id"], keep="first")
        if dup.any():
            issues.append(IntegrityIssue("DUPLICATE_FILL", f"{int(dup.sum())} duplicate closed-trade exit record(s); first kept", "ERROR"))
            closed = closed[~dup]
        closed = closed.sort_values("created_at", kind="stable")
        no_key = closed["entry_candidate_id"].isna()
        if no_key.any():
            issues.append(IntegrityIssue("EXIT_WITHOUT_ENTRY_KEY", f"{int(no_key.sum())} exit record(s) lack entry_candidate_id; excluded", "ERROR"))
            closed = closed[~no_key]

    # ---- open remainder ---------------------------------------------------------
    open_snaps = pd.DataFrame()
    if len(snaps):
        snaps = snaps.copy()
        snaps["timestamp"] = parse_utc(snaps["timestamp"], "position_snapshots.timestamp", issues)
        if snapshot_timestamp is not None:
            open_snaps = snaps[snaps["timestamp"] == snapshot_timestamp]
        for c in ["quantity", "contract_multiplier", "entry_price", "mark_price", "market_value", "unrealized_pnl", "remaining_entry_fees"]:
            if c in open_snaps.columns:
                open_snaps[c] = pd.to_numeric(open_snaps[c], errors="coerce")
        if len(open_snaps):
            d = open_snaps.duplicated("entry_candidate_id", keep="last")
            if d.any():
                issues.append(IntegrityIssue("DUPLICATE_POSITION_SNAPSHOT", f"{int(d.sum())} duplicate open-position snapshot row(s); last kept", "ERROR"))
                open_snaps = open_snaps[~d]
            open_snaps = open_snaps.set_index("entry_candidate_id", drop=False)

    keys = list(dict.fromkeys(
        (list(ledger.index) if len(ledger) else []) + (list(closed["entry_candidate_id"]) if len(closed) else [])
        + (list(open_snaps.index) if len(open_snaps) else [])
    ))
    rows = []
    closed_groups = {k: g for k, g in closed.groupby("entry_candidate_id", sort=False)} if len(closed) else {}

    for key in keys:
        in_ledger = len(ledger) > 0 and key in ledger.index
        L: Any = ledger.loc[key] if in_ledger else None  # guarded everywhere by `in_ledger`
        g = closed_groups.get(key)
        S: Any = open_snaps.loc[key] if (len(open_snaps) and key in open_snaps.index) else None
        if not in_ledger:
            issues.append(IntegrityIssue("MISSING_ENTRY_FILL", f"position {key}: no entry record in the trade ledger; entry-side costs/context unavailable", "WARNING"))

        last: Any = g.iloc[-1] if g is not None else None

        ticker = _pick(L, last, in_ledger, "ticker", "ticker") or (S["ticker"] if S is not None else None)
        asset_class = _pick(L, last, in_ledger, "asset_class", "asset_class") or (S["asset_class"] if S is not None else None)
        strategy_version = _pick(L, last, in_ledger, "strategy_version", "strategy_version") or (S["strategy_version"] if S is not None else None)
        model_version = _pick(L, last, in_ledger, "model_version", "model_version")
        if in_ledger and g is not None and pd.notna(L["model_version"]):
            mism = g[g["model_version"].notna() & (g["model_version"] != L["model_version"])]
            if len(mism):
                issues.append(IntegrityIssue("VERSION_MISMATCH", f"position {key}: exit records carry a different model_version than the entry; entry version kept (no retroactive change)", "WARNING"))
        direction = _pick(L, last, in_ledger, "direction", "direction") or (S["direction"] if S is not None else None) or "UNKNOWN"
        mult = _pick(L, last, in_ledger, "contract_multiplier", "contract_multiplier")
        if mult is None and S is not None and pd.notna(S.get("contract_multiplier")):
            mult = S["contract_multiplier"]
        if mult is None:
            mult = 1.0 if asset_class != "OPTION" else np.nan  # ETF shares are always x1; an option multiplier is never assumed
        qty_entered = float(L["position_size"]) if in_ledger and pd.notna(L["position_size"]) else np.nan
        entry_price = float(L["fill_price"]) if in_ledger and pd.notna(L["fill_price"]) else (
            float(last["entry_price"]) if last is not None and pd.notna(last["entry_price"]) else (float(S["entry_price"]) if S is not None else np.nan))
        entry_ts = L["created_at"] if in_ledger else pd.NaT

        q_closed = float(g["quantity_exited"].sum()) if g is not None else 0.0
        gross_fill = float(g["gross_pnl"].sum()) if g is not None else 0.0
        exit_fees = float(g["fees"].sum()) if g is not None else 0.0
        realized_net = float(g["realized_pnl"].sum()) if g is not None else 0.0
        exit_slip = float(g["slippage"].fillna(0.0).sum()) if g is not None else 0.0
        if g is not None and g["slippage"].isna().any():
            issues.append(IntegrityIssue("MISSING_EXIT_SLIPPAGE", f"position {key}: exit slippage missing on some fills; treated as 0 in the cost split", "WARNING"))
        entry_fee_share = gross_fill - exit_fees - realized_net if g is not None else 0.0
        entry_slip_share = float(L["slippage"]) * q_closed / qty_entered if (in_ledger and qty_entered and pd.notna(L["slippage"]) and g is not None) else 0.0
        entry_costs_known = bool(in_ledger and pd.notna(L["slippage"]) and pd.notna(L["fees"]))
        slippage_realized = entry_slip_share + exit_slip
        gross_mid_realized = gross_fill + slippage_realized
        fees_realized = exit_fees + entry_fee_share

        remaining_qty = float(last["remaining_quantity"]) if last is not None and pd.notna(last["remaining_quantity"]) else None
        if S is not None:
            q_open = float(S["quantity"])
        elif remaining_qty is not None:
            q_open = remaining_qty
        else:
            q_open = 0.0 if g is not None else (qty_entered if in_ledger else 0.0)

        if S is not None and remaining_qty is not None and abs(q_open - remaining_qty) > max(QTY_EPS, 1e-6 * max(1.0, abs(remaining_qty))):
            issues.append(IntegrityIssue("INCONSISTENT_REMAINING_QUANTITY", f"position {key}: snapshot quantity {q_open} != last exit remaining {remaining_qty}", "ERROR"))
        if remaining_qty is not None and remaining_qty > QTY_EPS and S is None:
            issues.append(IntegrityIssue("MISSING_OPEN_SNAPSHOT", f"position {key}: exits leave {remaining_qty} open but no open-position snapshot exists at the last portfolio snapshot", "ERROR"))
        if g is None and S is None and in_ledger:
            issues.append(IntegrityIssue("ORPHAN_ENTRY", f"position {key}: entry fill with neither an exit record nor an open snapshot", "ERROR"))
        if in_ledger and pd.notna(qty_entered) and q_closed > qty_entered + max(QTY_EPS, 1e-6 * qty_entered):
            issues.append(IntegrityIssue("OVER_CLOSED_POSITION", f"position {key}: closed {q_closed} > entered {qty_entered}", "ERROR"))
        eps_q = max(QTY_EPS, 1e-6 * abs(qty_entered)) if pd.notna(qty_entered) else QTY_EPS
        if in_ledger and pd.notna(qty_entered) and (S is not None or remaining_qty is not None) and abs(q_closed + q_open - qty_entered) > eps_q:
            issues.append(IntegrityIssue("QUANTITY_DOES_NOT_ADD_UP", f"position {key}: closed {q_closed} + open {q_open} != entered {qty_entered}", "ERROR"))

        fully_closed = g is not None and (remaining_qty is not None and remaining_qty <= QTY_EPS) and S is None
        if fully_closed and in_ledger and pd.notna(L["fees"]) and abs(entry_fee_share - float(L["fees"])) > tol:
            issues.append(IntegrityIssue("ENTRY_FEE_MISMATCH", f"position {key}: entry fee charged to realized P&L {entry_fee_share:.4f} != ledger entry fee {float(L['fees']):.4f}", "WARNING"))

        unrealized_net = float(S["unrealized_pnl"]) if S is not None and pd.notna(S["unrealized_pnl"]) else 0.0
        remaining_fees = float(S["remaining_entry_fees"]) if S is not None and pd.notna(S["remaining_entry_fees"]) else 0.0
        unrealized_gross_fill = unrealized_net + remaining_fees
        slippage_open = float(L["slippage"]) * q_open / qty_entered if (in_ledger and qty_entered and pd.notna(L["slippage"]) and q_open > QTY_EPS) else 0.0
        gross_mid_open = unrealized_gross_fill + slippage_open

        if fully_closed:
            status = "CLOSED"
        elif g is not None:
            status = "PARTIALLY_CLOSED"
        else:
            status = "OPEN"

        exit_ts = g["created_at"].iloc[-1] if g is not None else pd.NaT
        if last is not None and pd.notna(last["holding_period_seconds"]):
            holding = float(last["holding_period_seconds"]) if status == "CLOSED" else np.nan
        else:
            holding = np.nan
        holding_open = status != "CLOSED"
        if status == "CLOSED" and np.isnan(holding) and pd.notna(entry_ts) and pd.notna(exit_ts):
            holding = float((exit_ts - entry_ts).total_seconds())
        if holding_open and pd.notna(entry_ts):
            ref = snapshot_timestamp if snapshot_timestamp is not None else as_of
            holding = float((ref - entry_ts).total_seconds()) if ref is not None else np.nan

        closed_notional = entry_price * q_closed * mult if pd.notna(entry_price) and pd.notna(mult) else np.nan
        net_pnl = realized_net + unrealized_net
        return_pct = realized_net / closed_notional if status == "CLOSED" and pd.notna(closed_notional) and closed_notional > 0 else np.nan

        signal = float(L["signal"]) if in_ledger and pd.notna(L["signal"]) else (
            float(last["entry_signal"]) if last is not None and pd.notna(last["entry_signal"]) else np.nan)
        avg_exit = (float((g["exit_price"] * g["quantity_exited"]).sum() / q_closed) if g is not None and q_closed > 0 else np.nan)
        spreads = []
        if in_ledger and pd.notna(L["spread"]):
            spreads.append(float(L["spread"]))
        if g is not None:
            spreads += [float(x) for x in g["spread"].dropna()]

        rows.append({
            "position_key": key, "position_id": (last["position_id"] if last is not None else None), "ticker": ticker, "asset_class": asset_class,
            "strategy_id": strategy_version, "strategy_version": strategy_version, "model_version": model_version, "direction": direction,
            "status": status, "regime_at_entry": _pick(L, last, in_ledger, "regime", "entry_regime"), "regime_at_exit": (last["exit_regime"] if last is not None else None),
            "signal": signal, "signal_strength": abs(signal) if pd.notna(signal) else np.nan,
            "confidence": float(L["confidence"]) if in_ledger and pd.notna(L["confidence"]) else np.nan,
            "forecast_vol": float(L["forecast_vol"]) if in_ledger and pd.notna(L["forecast_vol"]) else np.nan,
            "entry_timestamp": entry_ts, "exit_timestamp": exit_ts if status == "CLOSED" else pd.NaT, "entry_price": entry_price, "exit_price": avg_exit,
            "quantity_entered": qty_entered, "quantity_closed": q_closed, "quantity_open": q_open, "contract_multiplier": mult,
            "entry_notional": entry_price * qty_entered * mult if pd.notna(entry_price) and pd.notna(qty_entered) and pd.notna(mult) else np.nan,
            "closed_notional": closed_notional, "gross_pnl_fill_realized": gross_fill, "gross_pnl_mid_realized": gross_mid_realized,
            "exit_fees": exit_fees, "entry_fee_share_realized": entry_fee_share, "fees_realized": fees_realized, "slippage_realized": slippage_realized,
            "realized_net": realized_net, "unrealized_net": unrealized_net, "unrealized_gross_fill": unrealized_gross_fill,
            "remaining_entry_fees": remaining_fees, "slippage_open": slippage_open, "gross_pnl_mid_open": gross_mid_open,
            "net_pnl": net_pnl, "gross_pnl_mid": gross_mid_realized + gross_mid_open,
            "fees": fees_realized + remaining_fees, "slippage": slippage_realized + slippage_open, "return_pct": return_pct,
            "holding_seconds": holding, "holding_is_open": holding_open, "exit_reason": (last["exit_reason"] if last is not None else None),
            "mfe": float(last["max_favorable_excursion"]) if last is not None and pd.notna(last["max_favorable_excursion"]) else np.nan,
            "mae": float(last["max_adverse_excursion"]) if last is not None and pd.notna(last["max_adverse_excursion"]) else np.nan,
            "avg_spread": float(np.mean(spreads)) if spreads else np.nan,
            "mark_price": float(S["mark_price"]) if S is not None and pd.notna(S["mark_price"]) else np.nan,
            "entry_costs_known": entry_costs_known,
            "research_label": classify(entry_ts, config.research_periods).value,
            "entry_date": local_date(pd.Series([entry_ts]), config.market_tz).iloc[0] if pd.notna(entry_ts) else pd.NaT,
            # Option metadata is preserved exactly as persisted; never reconstructed. Old records without it stay null.
            "underlying": L["underlying"] if in_ledger else None, "contract_id": L["option_symbol"] if in_ledger else None,
            "expiration": L["expiration"] if in_ledger and "expiration" in L.index else None,
            "strike": L["strike"] if in_ledger else np.nan, "option_type": L["option_type"] if in_ledger else None,
            "dte_at_entry": L["dte_at_entry"] if in_ledger else np.nan,
            "dte_at_exit": float(last["dte_at_exit"]) if last is not None and pd.notna(last["dte_at_exit"]) else np.nan,
            "iv_at_entry": L["iv_at_entry"] if in_ledger else np.nan,
            "iv_at_exit": float(last["iv_at_exit"]) if last is not None and pd.notna(last["iv_at_exit"]) else np.nan,
            "delta_at_entry": L["delta_at_entry"] if in_ledger else np.nan,
            "delta_at_exit": float(last["delta_at_exit"]) if last is not None and pd.notna(last["delta_at_exit"]) else np.nan,
        })

    table = pd.DataFrame(rows, columns=POSITION_COLUMNS)
    n_unknown = int((~table["entry_costs_known"]).sum()) if len(table) else 0
    if n_unknown:
        issues.append(IntegrityIssue("ENTRY_COSTS_UNKNOWN", f"{n_unknown} position(s) lack entry-side slippage/fees; gross-at-mid figures understate their slippage", "WARNING"))
    unknown_dir = int((table["direction"] == "UNKNOWN").sum()) if len(table) else 0
    if unknown_dir:
        issues.append(IntegrityIssue("DIRECTION_UNKNOWN", f"{unknown_dir} position(s) lack a persisted direction", "WARNING"))
    legs = closed[["entry_candidate_id", "created_at", "realized_pnl"]].reset_index(drop=True) if len(closed) else pd.DataFrame(columns=["entry_candidate_id", "created_at", "realized_pnl"])
    return table, issues, legs
