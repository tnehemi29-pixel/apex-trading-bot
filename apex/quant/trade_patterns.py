"""Phase 18 -- pattern detection (sections 14-19). A `TradePattern` groups completed trades that share an
explanatory factor (from `apex.quant.trade_diagnosis.TradeDiagnosis`) and a dimension ALREADY recorded on the
trade itself -- entry regime, asset class -- never a regime or grouping invented by clustering trade outcomes
(that would risk defining "what happened" in terms of "what I want to be true"). A pattern is `actionable`
only once it clears every configured minimum-evidence threshold in `LearningWindowConfig`: enough observations,
spread across enough distinct sessions, distinct trades and distinct assets, so a real pattern cannot be
manufactured from one lucky (or unlucky) afternoon on one ticker.

Stationarity across recent/medium/long windows reuses Phase 8's own statistical drift primitive
(`apex.research_lab.drift.continuous_drift`, the same PSI+KS test the market-drift monitor already uses) rather
than inventing a second statistical test. Per that module's own established habit, a window pair with too few
observations is reported `INSUFFICIENT_DATA`, never forced into a verdict -- and, consistent with the rest of
Phase 18, a non-stationary reading is recorded as evidence to consider, NOT a hard gate on `actionable`: whether
a pattern has enough evidence to research and whether that evidence looks stable over time are two different
questions, and conflating them would let a stability finding silently override an explicit, configured threshold.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pandas as pd

from apex.quant.trade_diagnosis import TradeDiagnosis
from apex.quant.trade_learning import EXPLANATORY_CATEGORIES, TradeLearningRecord
from apex.research_lab.common import JsonlStore, TriggerType, hash_of, to_plain
from apex.research_lab.drift import DEFAULT_DRIFT_CONFIG, DriftConfig, continuous_drift


class TradePatternError(ValueError):
    pass


@dataclass(frozen=True)
class LearningWindowConfig:
    """Window sizes are in COMPLETED TRADES matching a given pattern's own condition, not raw session count --
    a rarely-triggered pattern's "recent 20" may span far more calendar time than a frequent one's. All three
    windows look back from that pattern's own most recent matching trade."""
    recent_n: int = 20
    medium_n: int = 60
    long_n: int = 200
    min_pattern_observations: int = 5
    min_unique_sessions: int = 3
    min_unique_trades: int = 5
    min_unique_assets: int = 2


DEFAULT_WINDOW_CONFIG = LearningWindowConfig()

#: dimensions a pattern's condition may combine, beyond the explanatory category itself -- each one is a field
#: ALREADY present on TradeLearningRecord at entry time, never derived from the outcome being explained
PATTERN_DIMENSIONS = ("entry_regime", "asset_class")


@dataclass(frozen=True)
class TradePattern:
    pattern_id: str
    dimension: str  # human-readable label, e.g. "category=REGIME_MISMATCH" or "category=EXECUTION_COST+asset_class=ETF"
    condition: tuple[tuple[str, str], ...]  # ordered (key, value) pairs; always includes ("explanatory_category", <cat>)
    trade_ids: tuple[str, ...]
    session_ids: tuple[str, ...]
    assets: tuple[str, ...]
    n_observations: int
    n_unique_sessions: int
    n_unique_trades: int
    n_unique_assets: int
    win_rate: float
    avg_net_pnl: float
    actionable: bool  # meets every configured minimum-evidence threshold -- nothing more, nothing less
    stationarity_status: str  # OK | INSUFFICIENT_DATA
    stationarity: dict = field(default_factory=dict)  # per-window-pair PSI+KS detail from apex.research_lab.drift

    def __post_init__(self) -> None:
        if not self.condition or any(len(kv) != 2 for kv in self.condition):
            raise TradePatternError("condition must be a non-empty tuple of (key, value) pairs")
        if self.condition[0][0] != "explanatory_category" or self.condition[0][1] not in EXPLANATORY_CATEGORIES:
            raise TradePatternError("a pattern's condition must lead with a valid explanatory_category")
        if not (0.0 <= self.win_rate <= 1.0):
            raise TradePatternError(f"win_rate must be in [0, 1], got {self.win_rate}")
        if self.n_unique_sessions > self.n_observations or self.n_unique_trades > self.n_observations or self.n_unique_assets > self.n_observations:
            raise TradePatternError("unique counts cannot exceed the total observation count")
        if self.stationarity_status not in ("OK", "INSUFFICIENT_DATA"):
            raise TradePatternError(f"stationarity_status must be OK or INSUFFICIENT_DATA, got {self.stationarity_status!r}")

    def as_dict(self) -> dict:
        return to_plain(self)


def _window_slices(ordered: list, cfg: LearningWindowConfig) -> tuple[list, list, list]:
    n = len(ordered)
    recent = ordered[max(0, n - cfg.recent_n):]
    medium = ordered[max(0, n - cfg.medium_n): max(0, n - cfg.recent_n)]
    long_ = ordered[max(0, n - cfg.long_n): max(0, n - cfg.medium_n)]
    return recent, medium, long_


class PatternDetector:
    """Entirely deterministic and rule-based -- no model, no randomness. Reads only already-computed
    `TradeLearningRecord`/`TradeDiagnosis` pairs; produces no side effects."""

    def __init__(self, config: LearningWindowConfig = DEFAULT_WINDOW_CONFIG, drift_config: DriftConfig = DEFAULT_DRIFT_CONFIG) -> None:
        self.config = config
        self.drift_config = drift_config

    def detect(self, records: list[TradeLearningRecord], diagnoses: list[TradeDiagnosis]) -> list[TradePattern]:
        by_id = {d.learning_id: d for d in diagnoses}
        pairs = [(r, by_id[r.learning_id]) for r in records if r.learning_id in by_id]
        pairs.sort(key=lambda p: p[0].outcome.exit_timestamp)  # enforced here, not merely assumed of the caller

        patterns: list[TradePattern] = []
        for cat in EXPLANATORY_CATEGORIES:
            in_cat = [(r, d) for r, d in pairs if cat in d.primary_factors or cat in d.secondary_factors]
            p = self._build(f"category={cat}", (("explanatory_category", cat),), in_cat)
            if p is not None:
                patterns.append(p)
            for dim in PATTERN_DIMENSIONS:
                values = sorted({self._dim_value(r, dim) for r, _ in in_cat} - {None})
                for v in values:
                    sub = [(r, d) for r, d in in_cat if self._dim_value(r, dim) == v]
                    p = self._build(f"category={cat}+{dim}={v}", (("explanatory_category", cat), (dim, v)), sub)
                    if p is not None:
                        patterns.append(p)
        return patterns

    @staticmethod
    def _dim_value(record: TradeLearningRecord, dim: str) -> Any:
        return record.entry.entry_regime if dim == "entry_regime" else record.asset_class if dim == "asset_class" else None

    def _build(self, dimension: str, condition: tuple[tuple[str, str], ...], matches: list) -> TradePattern | None:
        if not matches:
            return None
        recs = [r for r, _ in matches]
        n_obs = len(recs)
        sessions = sorted({r.session_id for r in recs})
        trade_ids = sorted({r.trade_id for r in recs})
        assets = sorted({r.asset for r in recs})
        wins = sum(1 for r in recs if r.analysis.trade_outcome == "WIN")
        actionable = (n_obs >= self.config.min_pattern_observations and len(sessions) >= self.config.min_unique_sessions
                     and len(trade_ids) >= self.config.min_unique_trades and len(assets) >= self.config.min_unique_assets)
        status, stationarity = self._stationarity(recs)
        pid = "PAT-" + hash_of({"dimension": dimension, "condition": condition})[:16]
        return TradePattern(pattern_id=pid, dimension=dimension, condition=condition, trade_ids=tuple(trade_ids), session_ids=tuple(sessions),
                            assets=tuple(assets), n_observations=n_obs, n_unique_sessions=len(sessions), n_unique_trades=len(trade_ids),
                            n_unique_assets=len(assets), win_rate=wins / n_obs, avg_net_pnl=sum(r.outcome.net_pnl for r in recs) / n_obs,
                            actionable=actionable, stationarity_status=status, stationarity=stationarity)

    def _stationarity(self, matching_recs: list[TradeLearningRecord]) -> tuple[str, dict]:
        ordered = sorted(matching_recs, key=lambda r: r.outcome.exit_timestamp)
        recent, medium, long_ = _window_slices(ordered, self.config)
        checks: dict[str, dict] = {}
        for name, cur, ref in (("recent_vs_medium", recent, medium), ("medium_vs_long", medium, long_)):
            if len(cur) < self.drift_config.min_obs or len(ref) < self.drift_config.min_obs:
                checks[name] = {"status": "INSUFFICIENT_DATA", "n_current": len(cur), "n_reference": len(ref)}
                continue
            results = continuous_drift("pattern_pnl", name, pd.Series([r.outcome.net_pnl for r in ref]), pd.Series([r.outcome.net_pnl for r in cur]),
                                       self.drift_config, TriggerType.TRADE_FREQUENCY_DRIFT)
            checks[name] = {"status": "OK", "drifted": any(bool(x.drifted) for x in results if x.drifted is not None), "n_current": len(cur),
                            "n_reference": len(ref), "detail": [to_plain(x) for x in results]}
        overall = "OK" if any(c["status"] == "OK" for c in checks.values()) else "INSUFFICIENT_DATA"
        return overall, checks


class TradePatternStore:
    """JsonlStore-backed, idempotent by pattern_id -- the same append-only, hash-addressed discipline as every
    other Phase 18 store."""

    def __init__(self, path: Path) -> None:
        self._store = JsonlStore(path)

    def record(self, pattern: TradePattern) -> bool:
        if any(r["pattern_id"] == pattern.pattern_id for r in self._store.read_all()):
            return False
        self._store.append(pattern.as_dict())
        return True

    def all(self) -> list[dict]:
        return self._store.read_all()

    def actionable(self) -> list[dict]:
        return [r for r in self.all() if r.get("actionable")]
