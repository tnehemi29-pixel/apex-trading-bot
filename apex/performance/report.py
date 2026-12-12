"""Automated structured research report (spec section 25).

Fifteen fixed sections. Three kinds of evidence are kept apart and never
merged into one headline number:

  * OBSERVED PAPER PERFORMANCE  -- computed here from the intraday engine's
    persisted (simulated) portfolio history, reported per research-period
    label so DISCOVERY / TRAINING / VALIDATION / OUT_OF_SAMPLE /
    PROSPECTIVE_PAPER records are never blended.
  * HISTORICAL BACKTEST RESULTS -- NOT recomputed here; the report points to
    the research documents that hold them.
  * OUT-OF-SAMPLE RESULTS       -- likewise held in their own research
    reports; shown here only for records whose configured label is
    OUT_OF_SAMPLE.

Unavailable metrics render as "n/a (STATUS: reason)" -- never as zero.
"""

from __future__ import annotations

import pandas as pd

from apex.performance.common import MetricResult
from apex.performance.engine import PerformanceResult

SECTIONS = (
    "Executive Summary", "Portfolio Performance", "Benchmark Comparison", "Strategy Attribution", "Asset Attribution",
    "Asset-Class Attribution", "Regime Attribution", "Risk Metrics", "Drawdown Analysis", "Cost Analysis", "Concentration Analysis",
    "Stability Analysis", "Statistical Uncertainty", "Research Provenance", "Current Limitations",
)

BACKTEST_AND_OOS_REFERENCES = (
    "research/2021_2024_oos_validation_report.md", "research/vea_second_oos_report.md", "research/regime_purity_cross_asset_report.md",
    "research/prospective_v1_spec.md",
)


def fmt(r: MetricResult | None, kind: str = "num") -> str:
    if r is None:
        return "n/a"
    if not r.available:
        return f"n/a ({r.status.value}{': ' + r.note if r.note else ''})"
    v = r.value
    assert v is not None  # r.available guarantees a value
    return {"pct": f"{v:+.2%}", "rate": f"{v:.2%}", "usd": f"${v:,.2f}", "num": f"{v:.3f}", "int": f"{int(v)}", "dur": f"{v / 3600:.2f} h"}[kind]


def _opt(x: float | None, kind: str = "pct") -> str:
    if x is None or (isinstance(x, float) and pd.isna(x)):
        return "n/a"
    return {"pct": f"{x:+.2%}", "usd": f"${x:,.2f}", "num": f"{x:.3f}"}[kind]


def _table(header: list[str], rows: list[list[str]]) -> list[str]:
    if not rows:
        return ["_no data_"]
    esc = lambda c: str(c).replace("|", "\\|")  # noqa: E731 -- a literal pipe would break the markdown table
    out = ["| " + " | ".join(header) + " |", "|" + "|".join("---" for _ in header) + "|"]
    out += ["| " + " | ".join(esc(c) for c in r) + " |" for r in rows]
    return out


def _attr_section(result: PerformanceResult, dim: str, title: str) -> list[str]:
    t = result.attribution.get(dim)
    lines = [f"## {title}", ""]
    if t is None or not t.rows:
        return lines + ["_no data_", ""]
    rows = [[r.group, str(r.position_count), str(r.closed_count), _opt(r.net_pnl, "usd"), _opt(r.return_contribution), fmt(r.win_rate, "rate"),
             fmt(r.profit_factor), fmt(r.average_trade, "usd"), _opt(r.exposure, "usd") if r.exposure is not None else "n/a", "low-sample" if r.low_sample and r.closed_count else ""]
            for r in t.rows]
    lines += _table(["group", "positions", "closed", "net P&L", "return contrib.", "win rate", "profit factor", "avg trade", "avg exposure", "flag"], rows)
    lines.append("")
    recon = "reconciles to the portfolio ledger" if t.reconciles else ("does NOT reconcile to the portfolio ledger" if t.reconciles is False else "reconciliation unavailable")
    lines.append(f"_Group P&L sums to ${t.total_net_pnl:,.2f}; {recon} (tolerance ${t.tolerance:.2f})._")
    lines += [f"_Note: {r.group}: {r.note}_" for r in t.rows if r.note]
    return lines + [""]


def render_report(result: PerformanceResult) -> str:
    M = result.metrics
    L: list[str] = [
        "# APEX-INTRADAY Performance & Research Evaluation",
        "",
        f"_Portfolio `{result.portfolio_id}`; as of {result.as_of}; configuration `{result.versions.get('configuration_version')}`, "
        f"system `{result.versions.get('system_version')}`._",
        "",
        "> **OBSERVED PAPER PERFORMANCE** of the SIMULATED intraday engine only. Historical backtest and out-of-sample results are "
        "**not** combined with it (see Research Provenance). Nothing here is a forecast or evidence of future profitability.",
        "",
    ]
    # 1
    L += ["## 1. Executive Summary", ""]
    status = "reconciled to the portfolio ledger" if result.reconciled else "NOT reconciled — see integrity issues"
    L += [
        f"- Observation days: {len(result.equity.daily)}; closed trades: {fmt(M.get('trade_count'), 'int')}; data integrity: "
        f"{'no errors' if result.integrity_ok else 'ERRORS PRESENT'}; trade records {status}.",
        f"- Equity: {_opt(result.initial_equity, 'usd')} → {_opt(result.ending_equity, 'usd')}; total return {fmt(M.get('total_return'), 'pct')}; "
        f"max drawdown {fmt(M.get('maximum_drawdown'), 'pct')}.",
        f"- Sharpe {fmt(M.get('sharpe_ratio'))}, Sortino {fmt(M.get('sortino_ratio'))} (both need ≥{result.config.metrics.min_obs_risk_adjusted} daily observations).",
        f"- Net P&L ${result.costs.overall.net_pnl:,.2f} vs. gross-at-mid ${result.costs.overall.gross_pnl_mid:,.2f}; costs ${result.costs.overall.transaction_costs:,.2f}.",
        "",
    ]
    # 2
    L += ["## 2. Portfolio Performance", "", "**Observed paper performance** — daily-series metrics (annualization only from the daily series; risk-free 0).", ""]
    rows = [[k, fmt(M.get(k), kind), M[k].methodology if k in M else ""] for k, kind in (
        ("total_return", "pct"), ("mean_daily_return", "pct"), ("annualized_return", "pct"), ("volatility", "pct"), ("annualized_volatility", "pct"),
        ("sharpe_ratio", "num"), ("sortino_ratio", "num"), ("maximum_drawdown", "pct"), ("calmar_ratio", "num"),
        ("win_rate", "rate"), ("profit_factor", "num"), ("average_win", "usd"), ("average_loss", "usd"), ("largest_win", "usd"),
        ("largest_loss", "usd"), ("trade_count", "int"), ("average_holding_period", "dur"))]
    L += _table(["metric", "value", "methodology"], rows) + [""]
    # 3
    L += ["## 3. Benchmark Comparison", "", "Absolute, benchmark-relative and risk-adjusted performance are reported separately. Alpha is not computed.", ""]
    for name, b in result.benchmarks.items():
        L.append(f"**{name}** — aligned days {b.aligned_days} of {b.portfolio_days} (coverage {_opt(b.coverage) if b.coverage is not None else 'n/a'})")
        L += _table(["metric", "value"], [[k, fmt(v, "num" if k in ("beta", "correlation") else "pct")] for k, v in b.metrics.items()]) + [""]
    # 4-7
    L += _attr_section(result, "strategy", "4. Strategy Attribution")
    L += _attr_section(result, "asset", "5. Asset Attribution")
    L += _attr_section(result, "asset_class", "6. Asset-Class Attribution")
    L += _attr_section(result, "regime", "7. Regime Attribution")
    # 8
    L += ["## 8. Risk Metrics", ""]
    snaps = result.equity.snapshots
    L += _table(["metric", "value"], [
        ["annualized volatility", fmt(M.get("annualized_volatility"), "pct")], ["max drawdown", fmt(M.get("maximum_drawdown"), "pct")],
        ["current gross exposure", _opt(float(snaps["gross_exposure"].iloc[-1]), "usd") if len(snaps) else "n/a"],
        ["current net exposure", _opt(float(snaps["net_exposure"].iloc[-1]), "usd") if len(snaps) else "n/a"],
    ] + [[f"efficiency: {k}", fmt(v, "usd" if "capital" in k and "utilization" not in k else "num")] for k, v in result.efficiency.metrics.items()]) + [""]
    # 9
    dd = result.drawdowns
    L += ["## 9. Drawdown Analysis", ""]
    L += [f"- Episodes: {dd.episode_count}; recovered: {dd.recovered_count}; recovery rate: {_opt(dd.recovery_rate) if dd.recovery_rate is not None else 'n/a'}; "
          f"current drawdown: {_opt(dd.current_drawdown)}; largest: {_opt(dd.largest.drawdown) if dd.largest else 'n/a'}."]
    L += _table(["peak", "trough", "depth", "recovered", "duration (obs)", "recovery (obs)"], [[
        str(e.peak_timestamp.date()) if e.peak_timestamp is not None else "initial equity", str(pd.Timestamp(e.trough_timestamp).date()), _opt(e.drawdown),
        str(pd.Timestamp(e.recovery_timestamp).date()) if e.recovery_timestamp is not None else "ongoing", str(e.drawdown_duration_observations),
        str(e.recovery_duration_observations) if e.recovery_duration_observations is not None else "n/a"] for e in dd.episodes]) + [""]
    # 10
    c = result.costs
    L += ["## 10. Cost Analysis", "", "Costs are the persisted simulator values (unchanged by this phase). Slippage under AGGRESSOR already includes the half-spread.", ""]
    L += _table(["scope", "gross P&L (mid)", "slippage", "fees", "net P&L", "cost drag (share of gross)", "cost drag (return pts)", "edge survives costs"], [[
        r.group, _opt(r.gross_pnl_mid, "usd"), _opt(r.slippage, "usd"), _opt(r.fees, "usd"), _opt(r.net_pnl, "usd"), fmt(r.cost_drag_share_of_gross, "pct"),
        _opt(r.cost_drag_return), "n/a" if r.edge_survives_costs is None else str(r.edge_survives_costs)] for r in [c.overall] + c.by_strategy + c.by_asset_class]) + [""]
    w = result.waterfall
    L += ["**P&L waterfall**", ""]
    L += _table(["component", "amount"], [
        ["Starting equity", _opt(w.starting_equity, "usd")], ["+ Trading P&L (gross, at mid)", _opt(w.trading_pnl, "usd")], ["− Slippage", _opt(w.slippage, "usd")],
        ["− Fees", _opt(w.fees, "usd")], ["± Other adjustments (residual)", _opt(w.other_adjustments, "usd")], ["= Ending equity", _opt(w.ending_equity, "usd")],
    ]) + [f"_Reconciliation: {'PASS' if w.reconciles else 'FAIL' if w.reconciles is False else 'n/a'} (residual within ${w.tolerance:.2f})._", ""]
    # 11
    L += ["## 11. Concentration Analysis", "", "Reported objectively; concentration is not classified as good or bad.", ""]
    L += _table(["dimension", "groups", "top-1", "top-1 share of total P&L", "top-1 share of gross profit", "top-5 share of total P&L"], [[
        k, str(v.group_count), v.top1.key if v.top1 else "n/a", _opt(v.top1.share_of_total_pnl) if v.top1 and v.top1.share_of_total_pnl is not None else "n/a",
        _opt(v.top1.share_of_gross_profit) if v.top1 and v.top1.share_of_gross_profit is not None else "n/a",
        _opt(v.top5_share_of_total_pnl) if v.top5_share_of_total_pnl is not None else "n/a"] for k, v in result.concentration.items()]) + [""]
    # 12
    s = result.stability
    L += ["## 12. Stability Analysis", "", s.note, ""]
    for title, periods in (("Monthly", s.monthly), ("Quarterly", s.quarterly), ("Yearly", s.yearly)):
        L.append(f"**{title}**")
        L += _table(["period", "complete", "days", "return", "trades", "win rate", "Sharpe", "max DD"], [[
            p.period, str(p.complete), str(p.observation_days), _opt(p.period_return) if p.period_return is not None else "n/a", str(p.trade_count),
            fmt(p.win_rate, "rate"), fmt(p.sharpe), _opt(p.max_drawdown)] for p in periods]) + [""]
    # 13
    L += ["## 13. Statistical Uncertainty", "", "Bootstrap percentile intervals — **statistical estimates, not proof of future profitability.** Deterministic seeds.", ""]
    L += _table(["metric", "estimate", "lower", "upper", "confidence", "n", "status / note"], [[
        k, _opt(u.estimate, "num"), _opt(u.lower, "num"), _opt(u.upper, "num"), f"{u.confidence:.0%}", str(u.observation_count),
        f"{u.status.value}{': ' + u.note if u.note else ''} ({u.method}; seed {u.seed})"] for k, u in result.uncertainty.items()]) + [""]
    # 14
    L += ["## 14. Research Provenance", ""]
    L += ["Labels come only from configured research periods; unmatched records are UNCLASSIFIED. Groups below are never combined."]
    L += _table(["label", "days", "closed trades", "total return", "Sharpe", "win rate"], [[
        lab, str(d["observation_days"]), str(d["closed_trades"]), fmt(d["metrics"].get("total_return"), "pct"), fmt(d["metrics"].get("sharpe_ratio")),
        fmt(d["metrics"].get("win_rate"), "rate")] for lab, d in sorted(result.metrics_by_research_label.items())]) + [""]
    if result.config.research_periods:
        L += _table(["label", "start", "end", "source"], [[p.label.value, str(p.start), str(p.end) if p.end is not None else "open", p.source] for p in result.config.research_periods]) + [""]
    L += ["**HISTORICAL BACKTEST RESULTS** and **OUT-OF-SAMPLE RESULTS** are not recomputed or merged here; they remain in: "
          + ", ".join(f"`{r}`" for r in BACKTEST_AND_OOS_REFERENCES) + ".", ""]
    L += [f"Versions: strategies {result.versions.get('strategy_versions')}, models {result.versions.get('model_versions')}; "
          f"configuration `{result.versions.get('configuration_version')}`, system `{result.versions.get('system_version')}`."]
    vt = result.attribution.get("version")
    if vt and vt.rows:
        L += _table(["strategy / model", "closed", "net P&L", "win rate"], [[r.group, str(r.closed_count), _opt(r.net_pnl, "usd"), fmt(r.win_rate, "rate")] for r in vt.rows])
    L.append("")
    # 15
    L += ["## 15. Current Limitations", ""]
    lim = [
        "All figures are from a SIMULATED paper engine (modeled fills, fees and slippage); nothing was traded.",
        "The engine has not yet accumulated a prospective history; metrics needing ≥30 daily observations report INSUFFICIENT_DATA until it has.",
        "Configuration and system versions are evaluation-level labels; per-trade configuration version is not persisted by the engine.",
        "Regime probability is not persisted with entries, so attribution by regime probability is UNAVAILABLE. Signal/confidence/forecast-vol buckets exist only if edges are configured.",
        "Cash yield is not modeled (CASH P&L is 0 by construction). No financing cost for shorts is modeled.",
        "Sleeve Sharpe/volatility are contribution returns on portfolio equity, not returns on sleeve-specific capital.",
        "Benchmark comparison needs benchmark daily closes to be supplied; without them it is UNAVAILABLE.",
        "Option Greeks/IV exist only on records created after Phase 7's schema addition; older records report them as unavailable.",
    ]
    L += [f"- {x}" for x in lim]
    L += [f"- Integrity issue [{i.severity}] {i.code}: {i.detail}" for i in result.issues if i.severity != "INFO"]
    return "\n".join(L) + "\n"
