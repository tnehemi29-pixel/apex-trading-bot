"""Flags implausible day-over-day equity swings before they're published or
synced anywhere. Flag-only, by design: this never blocks a report, export,
email, or Base44 sync -- a real bad trading day must still be visible, not
hidden. It only makes sure an unexplained anomaly (like the 2026-08-19
unexplained ~45% XLF-position loss with zero corresponding order in either
APEX's own ledger or Alpaca's account-activity log -- see
research/research_log.md) can never again pass through silently as if it
were ordinary strategy performance.

The threshold is deliberately generous relative to what the strategy could
plausibly produce on its own: sizing targets 5% *annualized* volatility
(apex.portfolio.sizing.volatility_target_sizing, target_annual_vol=0.05),
which implies a typical daily move on the order of 0.05/sqrt(252) ~= 0.3%.
A single day exceeding DAILY_PNL_PCT_THRESHOLD is already a many-sigma event
under the strategy's own risk model, independent of what the broader market
did that day -- no need to compare against a benchmark to justify flagging.
"""

DAILY_PNL_PCT_THRESHOLD = 0.10  # 10% -- see module docstring


def detect_equity_anomaly(export_payload: dict, threshold: float = DAILY_PNL_PCT_THRESHOLD) -> str | None:
    """Returns a warning string if today's daily_pnl swing is implausibly
    large for this strategy's risk targeting, else None.
    """
    portfolio = export_payload.get("portfolio", {})
    daily_pnl = portfolio.get("daily_pnl")
    total_value = portfolio.get("total_value")
    if daily_pnl is None or not total_value:
        return None

    prior_equity = total_value - daily_pnl
    if not prior_equity:
        return None

    daily_pnl_pct = daily_pnl / prior_equity
    if abs(daily_pnl_pct) < threshold:
        return None

    direction = "loss" if daily_pnl_pct < 0 else "gain"
    return (
        f"ANOMALY: {abs(daily_pnl_pct):.1%} single-day equity {direction} "
        f"(${abs(daily_pnl):,.2f}) exceeds the {threshold:.0%} plausibility threshold "
        f"for this vol-targeted strategy (target_annual_vol=0.05). Flagged, not "
        f"blocked -- verify against broker order/activity history before trusting "
        f"this as real strategy performance."
    )
