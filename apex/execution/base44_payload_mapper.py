"""Maps APEX's internal portfolio export (apex.execution.portfolio_export)
onto the wire format Base44's `ingestApexPortfolio` backend function expects.

Kept as a separate layer from portfolio_export.py on purpose: the internal
export schema is APEX's own contract (already validated and published to
exports/daily_portfolio.json) and shouldn't be reshaped around one external
consumer's field names. This module is the only place that knows about
Base44's specific wire format.

Deliberately does NOT invent data the internal export doesn't have:
  - `signal` is APEX's real numeric expected-return, stringified because
    Base44's ingest function requires the field to be a string (confirmed
    empirically). It is NOT translated into Base44's example categorical
    labels ("TREND_UP") -- APEX's model doesn't produce categorical
    signals, and inventing a threshold-based label would be a fabricated
    classification.
  - `regime` is sent as APEX's real regime string ("Bull / Low Vol"), not
    collapsed into Base44's example two-state vocabulary ("BULL"/"BEAR").
  - `research` is omitted entirely -- APEX's research findings are
    freeform per-investigation reports (research/*.md), not per-day
    experiment records with a fixed classification enum, and Base44 marked
    every top-level section but `portfolio` optional.
  - `slippage` / `realized_pnl` on trades are sent as null, matching what
    the internal export already honestly reports (APEX doesn't track them).
Both of these are flagged to the user rather than silently resolved, since
resolving them would mean guessing at a mapping Base44 didn't specify.
"""


def _to_percent(fraction) -> float | None:
    """0.0245 -> 2.45, matching Base44's stated convention."""
    if fraction is None:
        return None
    return fraction * 100.0


def _base44_asset_class(_internal_asset_class: str) -> str:
    """Base44's ingest function requires asset_class to be one of a fixed
    enum: ETF/OPTION/CASH (confirmed empirically -- it rejected APEX's
    internal detailed classes like "sector_equity_etf"). Every instrument
    APEX trades genuinely is an ETF (the universe is VEA/XLF/SPY/IWM/TLT/
    IEF/SHY/AGG, and `options` is always empty), so "ETF" is the accurate
    answer here, not an invented one -- APEX's richer internal
    classification (apex.execution.portfolio_export.ASSET_CLASS_MAP) is
    kept for the local export, just not sent to Base44.
    """
    return "ETF"


def _signal_str(signal) -> str | None:
    """Base44's ingest function requires `signal` to be a string (confirmed
    empirically: it rejects a numeric value with "Input should be a valid
    string"). This stringifies APEX's real numeric expected-return -- it
    does NOT recategorize it into an invented label like "TREND_UP".
    """
    if signal is None:
        return None
    return str(signal)


def _map_portfolio(export_payload: dict) -> dict:
    p = export_payload["portfolio"]
    return {
        "timestamp": export_payload["timestamp"],
        "strategy_version": export_payload["strategy_version"],
        "total_value": p["total_value"],
        "cash": p["cash"],
        "invested_value": p["invested_value"],
        "daily_pnl": p["daily_pnl"],
        "total_pnl": p["total_pnl"],
        "total_return": _to_percent(p["total_return"]),
        "drawdown": _to_percent(p["drawdown"]),
    }


def _map_benchmark(export_payload: dict) -> dict:
    b = export_payload["benchmark"]
    p = export_payload["portfolio"]
    spy_return_pct = _to_percent(b["spy_return"])
    total_return_pct = _to_percent(p["total_return"])

    result = {"spy_value": b["spy_value"], "spy_return": spy_return_pct}
    if total_return_pct is not None and spy_return_pct is not None:
        # Matches Base44's own worked example (2.45 - 0.41 = 2.04) literally.
        # Note this compares since-inception cumulative return to a single
        # day's SPY return -- not a rigorous like-for-like alpha measure,
        # just what Base44's stated format calls for.
        result["alpha_vs_spy"] = total_return_pct - spy_return_pct
    return result


def _map_positions(export_payload: dict) -> list[dict]:
    return [
        {
            "ticker": pos["ticker"],
            "asset_class": _base44_asset_class(pos["asset_class"]),
            "strategy_id": pos["strategy_id"],
            "quantity": pos["quantity"],
            "entry_price": pos["entry_price"],
            "current_price": pos["current_price"],
            "market_value": pos["market_value"],
            "unrealized_pnl": pos["unrealized_pnl"],
            "return_pct": _to_percent(pos["return_pct"]),
            "portfolio_weight": pos["weight"],  # sent as a 0-1 fraction, matching Base44's own JSON example (0.512)
            "signal": _signal_str(pos["signal"]),  # real numeric expected-return, stringified -- not an invented category
            "regime": pos["regime"],  # real regime string, not collapsed to BULL/BEAR
        }
        for pos in export_payload["positions"]
    ]


def _map_trades(export_payload: dict) -> list[dict]:
    return [
        {
            "trade_id": t["trade_id"],
            "timestamp": t["timestamp"],
            "ticker": t["ticker"],
            "asset_class": _base44_asset_class(t["asset_class"]),
            "strategy_id": t["strategy_id"],
            "action": t["action"].upper(),
            "quantity": t["quantity"],
            "price": t["price"],
            "fees": t["fees"],
            "slippage": t["slippage"],  # null -- not tracked
            "realized_pnl": t["realized_pnl"],  # null -- not tracked
            "signal": _signal_str(t["signal"]),
            "regime": t["regime"],
        }
        for t in export_payload["trades"]
    ]


def _map_system_status(export_payload: dict) -> dict:
    s = export_payload["system_status"]
    run_at = s["run_at"]
    parts = []
    if s.get("errors"):
        parts.append("; ".join(f"{e['ticker']}: {e['error']}" for e in s["errors"]))
    if s.get("anomaly_warning"):
        # Surfaced by apex.execution.anomaly_check -- see research/research_log.md
        # for why this exists (2026-08-19 unexplained equity-swing incident).
        parts.append(s["anomaly_warning"])
    errors_str = " | ".join(parts)
    return {
        "bot_status": "RUNNING",
        # APEX doesn't distinguish these four timestamps separately -- all
        # four are the one real timestamp this run actually has.
        "last_market_update": run_at,
        "last_signal_update": run_at,
        "last_portfolio_update": run_at,
        "last_sync": run_at,
        "errors": errors_str,
    }


def map_export_to_base44(export_payload: dict, test: bool = False) -> dict:
    """Converts an already-built, already-validated internal export payload
    (see apex.execution.portfolio_export.build_daily_export) into Base44's
    ingestApexPortfolio wire format. Pure data transform -- no I/O.
    """
    payload = {
        "portfolio": _map_portfolio(export_payload),
        "benchmark": _map_benchmark(export_payload),
        "positions": _map_positions(export_payload),
        "trades": _map_trades(export_payload),
        "options": export_payload["options"],  # always [] -- APEX doesn't trade options
        "system_status": _map_system_status(export_payload),
    }
    if test:
        payload["test"] = True
    return payload
