"""Shared types for the Phase 7 performance/attribution layer.

Design rules (spec sections 29-30), enforced here rather than left to each
caller: a metric that cannot be computed from the data at hand is reported
as `value=None` with an explicit `MetricStatus` -- never as zero, never as
NaN/inf (which would leak into JSON/CSV/reports as a misleading number).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from enum import Enum
from typing import Any

from apex.execution.anomaly_check import DAILY_PNL_PCT_THRESHOLD
from apex.execution.prospective_evaluation import MILESTONES
from apex.research.metrics import TRADING_DAYS_PER_YEAR


class MetricStatus(str, Enum):
    OK = "OK"
    INSUFFICIENT_DATA = "INSUFFICIENT_DATA"
    UNDEFINED = "UNDEFINED"  # enough data, but the quantity is mathematically undefined (e.g. zero variance)
    NOT_MEANINGFUL = "NOT_MEANINGFUL"  # computable but misleading (e.g. share of a non-positive total)
    UNAVAILABLE = "UNAVAILABLE"  # the source data does not contain what this metric needs


@dataclass(frozen=True)
class MetricResult:
    """Spec section 2: value, period, observation count, methodology, and
    an availability status. `value` is None unless status is OK.
    """
    value: float | None
    period: str
    observation_count: int
    methodology: str
    status: MetricStatus = MetricStatus.OK
    note: str = ""

    @property
    def available(self) -> bool:
        return self.status == MetricStatus.OK and self.value is not None


def ok(value: float, period: str, n: int, methodology: str, note: str = "") -> MetricResult:
    if value is None or (isinstance(value, float) and (math.isnan(value) or math.isinf(value))):
        return MetricResult(None, period, n, methodology, MetricStatus.UNDEFINED, note or "non-finite result")
    return MetricResult(float(value), period, n, methodology, MetricStatus.OK, note)


def insufficient(period: str, n: int, methodology: str, needed: int) -> MetricResult:
    return MetricResult(None, period, n, methodology, MetricStatus.INSUFFICIENT_DATA, f"needs >= {needed} observations, have {n}")


def undefined(period: str, n: int, methodology: str, note: str) -> MetricResult:
    return MetricResult(None, period, n, methodology, MetricStatus.UNDEFINED, note)


def unavailable(period: str, methodology: str, note: str) -> MetricResult:
    return MetricResult(None, period, 0, methodology, MetricStatus.UNAVAILABLE, note)


@dataclass(frozen=True)
class IntegrityIssue:
    code: str
    detail: str
    severity: str = "WARNING"  # "ERROR" issues mean the affected records were excluded from results


@dataclass(frozen=True)
class MetricConfig:
    """Sufficiency thresholds and conventions. These are statistical
    data-sufficiency rules, NOT performance-tuned parameters.

    `min_obs_risk_adjusted` and `min_obs_annualized` reuse the first
    prospective evaluation milestone already defined for APEX-V1
    (apex.execution.prospective_evaluation.MILESTONES[0] = 30 trading
    days) -- an existing research definition, not a new number.
    """
    periods_per_year: int = TRADING_DAYS_PER_YEAR  # applies ONLY to daily-frequency series
    risk_free_rate: float = 0.0  # annual; APEX's research metrics have always assumed 0
    min_obs_return_stats: int = 2
    min_obs_volatility: int = 5
    min_obs_risk_adjusted: int = MILESTONES[0]
    min_obs_annualized: int = MILESTONES[0]
    min_obs_beta: int = MILESTONES[0]
    min_trades_distribution: int = 10
    min_trades_bootstrap: int = 10
    reconciliation_tolerance: float = 0.05  # dollars; portfolio money fields are rounded to the cent


@dataclass(frozen=True)
class PerformanceConfig:
    metrics: MetricConfig = field(default_factory=MetricConfig)
    market_tz: str = "America/New_York"  # explicit tz for day/month bucketing; timestamps themselves stay UTC
    configuration_version: str = "UNRECORDED"  # evaluation-level label; per-trade config version is not persisted anywhere
    system_version: str = "UNRECORDED"
    bootstrap_resamples: int = 1000
    bootstrap_seed: int = 20260918
    bootstrap_confidence: float = 0.95
    benchmark_names: tuple[str, ...] = ("SPY",)
    anomaly_return_threshold: float = DAILY_PNL_PCT_THRESHOLD  # reuses the existing V1 anomaly threshold
    # Explicit research-period labels (tuple of apex.performance.provenance.ResearchPeriod). Empty by default:
    # records then report UNCLASSIFIED rather than an assumed label.
    research_periods: tuple = ()
    # Entry-signal bucket edges. Spec section 10: boundaries must come from existing configuration or research
    # definitions, never from observed paper performance -- so there are NO defaults; empty means "not bucketed".
    signal_strength_edges: tuple[float, ...] = ()
    confidence_edges: tuple[float, ...] = ()
    forecast_vol_edges: tuple[float, ...] = ()
    # Descriptive presentation windows for stability analysis (not tuned to results).
    rolling_trade_window: int = 20
    rolling_day_window: int = 21
    period_completeness_slack_days: int = 4  # weekend/holiday slack when deciding whether a calendar period is fully covered


def jsonable(obj: Any) -> Any:
    """Recursively convert dataclasses/enums/timestamps/NaN into plain JSON
    types (NaN/inf become None -- never a number)."""
    import dataclasses

    import pandas as pd

    if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
        return {f.name: jsonable(getattr(obj, f.name)) for f in dataclasses.fields(obj)}
    if isinstance(obj, Enum):
        return obj.value
    if isinstance(obj, dict):
        return {str(k): jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple, set)):
        return [jsonable(v) for v in obj]
    if isinstance(obj, pd.Timestamp):
        return obj.isoformat()
    if isinstance(obj, pd.Timedelta):
        return obj.total_seconds()
    if isinstance(obj, float):
        return None if (math.isnan(obj) or math.isinf(obj)) else obj
    if obj is pd.NaT:
        return None
    if hasattr(obj, "item") and not isinstance(obj, (str, bytes)):  # numpy scalar
        try:
            return jsonable(obj.item())
        except Exception:
            return str(obj)
    return obj
