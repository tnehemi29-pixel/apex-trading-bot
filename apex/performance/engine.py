"""Performance engine: derives every Phase 7 analytic from the intraday
engine's PERSISTED records (portfolio snapshots, position snapshots, trade
ledger, closed trades) -- it never re-implements portfolio accounting. The
portfolio ledger (snapshots) is the source of truth for equity and total
P&L; trade-derived figures are reconciled against it and any disagreement
is reported as a data-integrity issue rather than smoothed over.

`evaluate(inputs, as_of=...)` uses only records created at or before
`as_of` (no future information), so a historical evaluation is exactly
reproducible from the persisted files.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from apex.performance import analysis, attribution, benchmark, efficiency, events, metrics
from apex.performance import costs as costs_mod
from apex.performance import uncertainty as uncertainty_mod
from apex.performance.common import IntegrityIssue, MetricResult, PerformanceConfig, jsonable
from apex.performance.drawdown import DrawdownAnalysis, analyze_drawdowns
from apex.performance.equity_series import EquitySeries, build_equity_series, parse_utc
from apex.performance.provenance import classify, validate_periods
from apex.performance.trades import build_position_table

DEFAULT_EXPECTED_ASSETS = ("SPY", "IWM", "VEA", "XLF", "TLT", "IEF", "SHY", "AGG")
EXPECTED_ASSET_CLASSES = ("ETF", "OPTION", "CASH")

# (dimension name, position-table column). Order = report order.
ATTRIBUTION_DIMENSIONS: tuple[tuple[str, str], ...] = (
    ("strategy", "strategy_version"), ("asset", "ticker"), ("asset_class", "asset_class"), ("regime", "regime_at_entry"),
    ("direction", "direction"), ("signal_strength", "signal_bucket"), ("confidence", "confidence_bucket"),
    ("forecast_volatility", "forecast_vol_bucket"), ("holding_period", "holding_bucket"), ("research_period", "research_label"),
    ("version", "version"), ("exit_reason", "exit_reason"), ("regime_by_asset", "regime|asset"), ("regime_by_strategy", "regime|strategy"),
)


@dataclass
class PerformanceInputs:
    portfolio_states: pd.DataFrame
    position_snapshots: pd.DataFrame = field(default_factory=pd.DataFrame)
    trade_ledger: pd.DataFrame = field(default_factory=pd.DataFrame)
    closed_trades: pd.DataFrame = field(default_factory=pd.DataFrame)
    benchmark_closes: dict[str, pd.Series] = field(default_factory=dict)  # name -> daily close indexed by market-local date
    initial_equity: float | None = None
    portfolio_id: str | None = None


def load_inputs(
    portfolio_state_path: Path, position_snapshot_path: Path, trade_ledger_path: Path, closed_trades_path: Path,
    benchmark_closes: dict[str, pd.Series] | None = None, initial_equity: float | None = None, portfolio_id: str | None = None,
) -> PerformanceInputs:
    """Reads the intraday engine's persisted CSVs through their own loaders."""
    from apex.intraday.entry_store import load_trade_ledger
    from apex.intraday.exit_store import load_closed_trades
    from apex.intraday.portfolio_store import load_portfolio_states, load_position_snapshots

    return PerformanceInputs(
        portfolio_states=load_portfolio_states(portfolio_state_path), position_snapshots=load_position_snapshots(position_snapshot_path),
        trade_ledger=load_trade_ledger(trade_ledger_path), closed_trades=load_closed_trades(closed_trades_path),
        benchmark_closes=benchmark_closes or {}, initial_equity=initial_equity, portfolio_id=portfolio_id,
    )


@dataclass
class PerformanceResult:
    config: PerformanceConfig
    as_of: pd.Timestamp | None
    portfolio_id: str | None
    initial_equity: float | None
    ending_equity: float | None
    equity: EquitySeries
    positions: pd.DataFrame
    legs: pd.DataFrame
    metrics: dict[str, MetricResult]  # return + trade metrics, whole evaluated window
    metrics_by_research_label: dict[str, dict]
    drawdowns: DrawdownAnalysis
    benchmarks: dict[str, benchmark.BenchmarkComparison]
    benchmark_returns: dict[str, pd.Series]
    marks: pd.DataFrame
    attribution: dict[str, attribution.AttributionTable]
    group_paths: dict[str, pd.DataFrame]
    distribution: dict[str, analysis.DistributionStats]
    concentration: dict[str, analysis.ConcentrationView]
    stability: analysis.StabilityView
    uncertainty: dict[str, uncertainty_mod.ConfidenceInterval]
    costs: costs_mod.CostAnalysis
    waterfall: costs_mod.Waterfall
    efficiency: efficiency.Efficiency
    events: list[events.PerformanceEvent]
    issues: list[IntegrityIssue]
    versions: dict
    reconciliation: dict

    @property
    def integrity_ok(self) -> bool:
        return not any(i.severity == "ERROR" for i in self.issues)

    @property
    def reconciled(self) -> bool:
        return bool(self.reconciliation.get("reconciles"))


def _empty_daily_metrics(cfg: PerformanceConfig) -> dict[str, MetricResult]:
    return {**metrics.return_metrics(pd.Series(dtype=float), cfg.metrics), **metrics.trade_metrics(pd.Series(dtype=float), None, cfg.metrics)}


def _clean_marks(position_snapshots: pd.DataFrame, valid_ts: set, issues: list[IntegrityIssue]) -> pd.DataFrame:
    if position_snapshots is None or len(position_snapshots) == 0:
        return pd.DataFrame(columns=["timestamp", "entry_candidate_id", "unrealized_pnl"])
    mk = position_snapshots.copy()
    mk["timestamp"] = parse_utc(mk["timestamp"], "position_snapshots.timestamp", issues)
    mk["unrealized_pnl"] = pd.to_numeric(mk["unrealized_pnl"], errors="coerce")
    mk = mk[mk["timestamp"].isin(valid_ts)]
    dup = mk.duplicated(["timestamp", "entry_candidate_id"], keep="last")
    if dup.any():
        issues.append(IntegrityIssue("DUPLICATE_POSITION_SNAPSHOT", f"{int(dup.sum())} duplicate position snapshot row(s) in history; last kept", "ERROR"))
        mk = mk[~dup]
    return mk


class PerformanceEngine:
    def __init__(self, config: PerformanceConfig | None = None, expected_assets: tuple[str, ...] = DEFAULT_EXPECTED_ASSETS) -> None:
        self.config = config or PerformanceConfig()
        self.expected_assets = expected_assets

    def evaluate(self, inputs: PerformanceInputs, as_of: pd.Timestamp | None = None) -> PerformanceResult:
        cfg = self.config
        mc = cfg.metrics
        issues: list[IntegrityIssue] = list(validate_periods(cfg.research_periods))
        if as_of is not None and as_of.tzinfo is None:
            issues.append(IntegrityIssue("NAIVE_AS_OF", "as_of must be tz-aware; assumed UTC", "WARNING"))
            as_of = as_of.tz_localize("UTC")

        eq = build_equity_series(inputs.portfolio_states, cfg, inputs.initial_equity, inputs.portfolio_id, as_of)
        issues += eq.issues
        daily, snaps = eq.daily, eq.snapshots
        initial = eq.initial_equity
        ending = float(snaps["equity"].iloc[-1]) if len(snaps) else None
        snap_ts = snaps["timestamp"].iloc[-1] if len(snaps) else None
        effective_as_of = snap_ts if snap_ts is not None else as_of
        valid_ts = set(snaps["timestamp"]) if len(snaps) else set()

        positions, tissues, legs = build_position_table(
            inputs.trade_ledger, inputs.closed_trades, inputs.position_snapshots, cfg, as_of=effective_as_of, snapshot_timestamp=snap_ts,
        )
        issues += tissues
        positions = attribution.add_dimension_columns(positions, cfg)
        marks = _clean_marks(inputs.position_snapshots, valid_ts, issues)

        # ---- reconcile trade-derived P&L to the portfolio ledger ------------------------------
        portfolio_total = (ending - initial) if (ending is not None and initial is not None) else None
        trade_total = float(positions["net_pnl"].sum()) if len(positions) else 0.0
        n_open = int((positions["quantity_open"] > 0).sum()) if len(positions) else 0
        tol = mc.reconciliation_tolerance + 0.005 * n_open
        recon = {"portfolio_total_pnl": portfolio_total, "trade_derived_total_pnl": trade_total, "tolerance": tol}
        if portfolio_total is not None:
            recon["difference"] = portfolio_total - trade_total
            recon["reconciles"] = abs(portfolio_total - trade_total) <= tol
            if not recon["reconciles"]:
                issues.append(IntegrityIssue(
                    "TRADE_LEDGER_PORTFOLIO_MISMATCH",
                    f"trade-derived P&L {trade_total:.2f} != portfolio ledger P&L {portfolio_total:.2f} (diff {portfolio_total - trade_total:.2f}, tol {tol:.2f})",
                    "ERROR",
                ))
        else:
            recon["difference"], recon["reconciles"] = None, None
        if len(snaps) and pd.notna(snaps["total_pnl"].iloc[-1]) and portfolio_total is not None and abs(float(snaps["total_pnl"].iloc[-1]) - portfolio_total) > tol:
            issues.append(IntegrityIssue("LEDGER_TOTAL_PNL_INCONSISTENT", "last snapshot total_pnl disagrees with equity - initial equity", "ERROR"))

        # ---- headline metrics --------------------------------------------------------------------
        rets = eq.daily_returns
        closed = positions[positions["status"] == "CLOSED"] if len(positions) else positions
        all_metrics = {**metrics.return_metrics(rets, mc), **metrics.trade_metrics(
            closed["realized_net"] if len(closed) else pd.Series(dtype=float), closed["holding_seconds"] if len(closed) else None, mc)} if len(daily) or len(closed) else _empty_daily_metrics(cfg)

        by_label = self._metrics_by_label(daily, positions)

        # ---- drawdowns -----------------------------------------------------------------------------
        dd = analyze_drawdowns(daily["equity"], initial) if len(daily) else DrawdownAnalysis()
        dd_window = (dd.largest.peak_timestamp, dd.largest.trough_timestamp) if dd.largest is not None else None

        # ---- benchmarks ----------------------------------------------------------------------------
        bench = {name: benchmark.compare(name, rets, inputs.benchmark_closes.get(name), cfg) for name in cfg.benchmark_names}
        for name, series in inputs.benchmark_closes.items():
            if name not in bench:
                bench[name] = benchmark.compare(name, rets, series, cfg)

        bench_returns = {name: benchmark.interval_returns(rets.index, s) for name, s in inputs.benchmark_closes.items()}

        # ---- attribution ---------------------------------------------------------------------------
        exposure = {}
        if len(snaps):
            exposure = {"ETF": float(snaps["etf_exposure"].mean()), "OPTION": float(snaps["options_exposure"].mean()), "CASH": float(snaps["cash"].mean())}
        tables: dict[str, attribution.AttributionTable] = {}
        paths: dict[str, pd.DataFrame] = {}
        for dim, col in ATTRIBUTION_DIMENSIONS:
            expected: tuple[str, ...] = ()
            if dim == "asset":
                expected = self.expected_assets
            elif dim == "asset_class":
                expected = EXPECTED_ASSET_CLASSES
            p = attribution.group_pnl_paths(positions, legs, marks, daily, col, cfg.market_tz) if len(positions) and len(daily) else None
            if p is not None:
                paths[dim] = p
            tables[dim] = attribution.attribute(
                positions if len(positions) else positions, dim, col, daily, initial, portfolio_total, cfg, paths=p, expected_groups=expected,
                dd_window=dd_window, exposure=exposure if dim == "asset_class" else None,
            ) if len(positions) or expected else attribution.AttributionTable(dim, [], portfolio_total, 0.0, portfolio_total, None, tol)
        if "asset_class" in tables:
            for r in tables["asset_class"].rows:
                if r.group == "CASH":
                    r.note = "cash yield/interest is not modeled by the paper simulator, so CASH P&L is 0 by construction; exposure = average cash balance"

        # ---- distribution, concentration, stability, uncertainty ---------------------------------
        dist: dict[str, analysis.DistributionStats] = {}
        dist["ALL:return_pct"] = analysis.trade_distribution(closed["return_pct"] if len(closed) else pd.Series(dtype=float), "ALL", cfg, "net return fraction")
        dist["ALL:net_pnl"] = analysis.trade_distribution(closed["realized_net"] if len(closed) else pd.Series(dtype=float), "ALL", cfg, "net P&L $")
        if len(closed):
            for strat, g in closed.groupby("strategy_version"):
                dist[f"{strat}:return_pct"] = analysis.trade_distribution(g["return_pct"], str(strat), cfg, "net return fraction")
                dist[f"{strat}:net_pnl"] = analysis.trade_distribution(g["realized_net"], str(strat), cfg, "net P&L $")
        conc = analysis.concentration(positions, daily)
        stab = analysis.stability(positions, daily, cfg, initial)
        unc = uncertainty_mod.uncertainty_suite(closed["return_pct"] if len(closed) else pd.Series(dtype=float), rets, cfg)

        # ---- costs, waterfall, efficiency ------------------------------------------------------------
        cost = costs_mod.cost_analysis(positions, initial)
        wf = costs_mod.build_waterfall(positions, initial, ending, cfg, n_open)
        traded = None
        if len(positions):
            entry_notional = float(positions["entry_notional"].sum())
            exit_notional = float((positions["exit_price"].fillna(0) * positions["quantity_closed"] * positions["contract_multiplier"]).sum())
            traded = entry_notional + exit_notional if not (np.isnan(entry_notional) or np.isnan(exit_notional)) else None
        eff = efficiency.efficiency(snaps, positions, portfolio_total, traded)

        versions: dict[str, Any] = {
            "configuration_version": cfg.configuration_version, "system_version": cfg.system_version,
            "strategy_versions": sorted(positions["strategy_version"].dropna().astype(str).unique()) if len(positions) else [],
            "model_versions": sorted(positions["model_version"].dropna().astype(str).unique()) if len(positions) else [],
        }
        if len(positions):
            ordered = positions.sort_values("entry_timestamp", kind="stable")
            seq = [v for v in ordered["version"]]
            changes = sum(1 for a, b in zip(seq, seq[1:]) if a != b)
            versions["version_change_count"] = changes
            if changes:
                issues.append(IntegrityIssue("VERSION_CHANGE", f"{changes} strategy/model version change(s) across entries; each trade keeps the version it entered under (no retroactive rewrite)", "INFO"))

        evts = events.derive_events(daily, positions, dd, issues, cfg, eq.portfolio_id, initial)
        return PerformanceResult(
            config=cfg, as_of=effective_as_of, portfolio_id=eq.portfolio_id, initial_equity=initial, ending_equity=ending, equity=eq,
            positions=positions, legs=legs, metrics=all_metrics, metrics_by_research_label=by_label, drawdowns=dd, benchmarks=bench, benchmark_returns=bench_returns, marks=marks,
            attribution=tables, group_paths=paths, distribution=dist, concentration=conc, stability=stab, uncertainty=unc, costs=cost,
            waterfall=wf, efficiency=eff, events=evts, issues=issues, versions=versions, reconciliation=recon,
        )

    def _metrics_by_label(self, daily: pd.DataFrame, positions: pd.DataFrame) -> dict[str, dict]:
        cfg = self.config
        out: dict[str, dict] = {}
        if len(daily) == 0 and len(positions) == 0:
            return out
        day_labels = pd.Series([classify(ts, cfg.research_periods).value for ts in daily["last_timestamp"]], index=daily.index) if len(daily) else pd.Series(dtype=object)
        labels = sorted(set(day_labels) | (set(positions["research_label"]) if len(positions) else set()))
        for label in labels:
            r = daily.loc[day_labels == label, "daily_return"] if len(daily) else pd.Series(dtype=float)
            cl = positions[(positions["status"] == "CLOSED") & (positions["research_label"] == label)] if len(positions) else positions
            out[label] = {
                "observation_days": int(len(r)), "closed_trades": int(len(cl)),
                "metrics": {**metrics.return_metrics(r, cfg.metrics), **metrics.trade_metrics(
                    cl["realized_net"] if len(cl) else pd.Series(dtype=float), cl["holding_seconds"] if len(cl) else None, cfg.metrics, f"label={label}")},
            }
        return out


def result_to_dict(result: PerformanceResult) -> dict:
    """JSON-safe structured summary (no fabricated values: unavailable metrics stay null with a status)."""
    def att(t: attribution.AttributionTable) -> dict:
        return jsonable(t)

    return jsonable({
        "portfolio_id": result.portfolio_id, "as_of": result.as_of, "initial_equity": result.initial_equity, "ending_equity": result.ending_equity,
        "metrics": result.metrics, "metrics_by_research_label": result.metrics_by_research_label,
        "drawdowns": {"max_drawdown": result.drawdowns.max_drawdown, "current_drawdown": result.drawdowns.current_drawdown,
                      "episode_count": result.drawdowns.episode_count, "recovery_rate": result.drawdowns.recovery_rate,
                      "largest": result.drawdowns.largest, "longest": result.drawdowns.longest, "episodes": result.drawdowns.episodes},
        "benchmarks": result.benchmarks, "attribution": {k: att(v) for k, v in result.attribution.items()},
        "distribution": result.distribution, "concentration": result.concentration, "uncertainty": result.uncertainty,
        "costs": result.costs, "waterfall": result.waterfall, "efficiency": result.efficiency.metrics,
        "versions": result.versions, "reconciliation": result.reconciliation, "integrity_ok": result.integrity_ok,
        "issues": result.issues, "event_count": len(result.events),
    })
