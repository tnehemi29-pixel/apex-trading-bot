"""Quant pipeline abstractions (Phase 12, section 12.4).

These are `typing.Protocol` interfaces -- structural, not nominal, so an existing APEX class satisfies one of them simply
by having the right methods; nothing here requires a single existing class to change its base class or be rewritten
(matching Phase 12's "do not duplicate existing APEX implementations" / "avoid rewriting stable code" rules). Where a
structural fit needs a few lines of glue (an existing function-based API rather than a matching method name), a small
adapter class is provided; adapters DELEGATE to the existing implementation, they do not reimplement it.

Existing -> protocol mapping:
    Dataset              apex.research_lab.spec.DatasetDefinition (+ apex.research_lab.datasets.DatasetRegistry for slices)
    FeatureSet           apex.research_lab.spec.FeatureSetSpec
    LabelSet             apex.research_lab.spec.LabelSpec
    Model                apex.research_lab.models.ModelAdapter (EnsembleModel, MomentumModel, MeanReversionModel)
    SignalModel           apex.ops.signals.FrozenV1SignalSource                          (adapter: `SignalModelAdapter` is a no-op passthrough -- it already fits)
    Strategy             apex.research_lab.spec.ArmSpec (signal + sizing + regime gate + cost assumption, one arm)
    PortfolioConstructor  apex.quant.target_weights.TargetWeightTranslator                (new in this phase; nothing pre-existing built this)
    RiskModel            apex.intraday.risk_engine.RiskEngine                             (adapter: `RiskModelAdapter`, read-only)
    ExecutionModel        apex.intraday.execution_model.simulate_fill                      (adapter: `ExecutionModelAdapter`)
    Evaluator             apex.performance.metrics (return_metrics / trade_metrics)        (adapter: `Phase7Evaluator`)
    Experiment            apex.research_lab.spec.ExperimentSpec (+ apex.research_lab.registry for lifecycle)
"""

from __future__ import annotations

from typing import Any, Protocol, runtime_checkable

import pandas as pd


@runtime_checkable
class Dataset(Protocol):
    """Matches `apex.research_lab.spec.DatasetDefinition` exactly (its real field names, not invented ones)."""
    dataset_id: str
    asset_universe: tuple
    bar_frequency: str
    data_provider: str


@runtime_checkable
class FeatureSet(Protocol):
    """Matches `apex.research_lab.spec.FeatureSetSpec`."""
    feature_set_version: str
    feature_names: tuple


@runtime_checkable
class LabelSet(Protocol):
    """Matches `apex.research_lab.spec.LabelSpec`."""
    label_version: str
    horizon: int


@runtime_checkable
class Model(Protocol):
    family: str

    def fit(self, features: pd.DataFrame, close: pd.Series) -> Any: ...
    def predict(self, features: pd.DataFrame, close: pd.Series) -> Any: ...


@runtime_checkable
class SignalModel(Protocol):
    def observations(self, now: pd.Timestamp, slices: dict) -> list: ...


@runtime_checkable
class Strategy(Protocol):
    """Matches `apex.research_lab.spec.ArmSpec`: a named finite model search space, feature set, sizing and cost."""
    name: str
    models: tuple
    feature_set: Any
    sizing: Any
    cost_bps: float


@runtime_checkable
class PortfolioConstructor(Protocol):
    def translate(self, target: Any, current_prices: dict, current_quantities: dict, equity: float) -> list: ...


@runtime_checkable
class RiskModel(Protocol):
    def evaluate(self, *args: Any, **kwargs: Any) -> Any: ...


@runtime_checkable
class ExecutionModel(Protocol):
    def simulate(self, *args: Any, **kwargs: Any) -> Any: ...


@runtime_checkable
class Evaluator(Protocol):
    def evaluate(self, returns: pd.Series, trades: pd.DataFrame | None = None) -> dict: ...


@runtime_checkable
class Experiment(Protocol):
    hypothesis: str
    strategy_id: str


# ---------------------------------------------------------------------------------------------------------- adapters
class RiskModelAdapter:
    """Wraps `apex.intraday.risk_engine.RiskEngine` read-only: `evaluate` calls the engine's own decision function and
    returns its `RiskDecision` unchanged. It never calls anything that mutates engine state (no fills, no reservations)."""

    def __init__(self, engine: Any) -> None:
        self._engine = engine

    def evaluate(self, ticker: str, asset_class: str, direction: str, requested_notional: float, portfolio_state: Any, open_positions: list,
                 data_age_seconds: float | None, **kw: Any) -> Any:
        return self._engine.evaluate_entry(ticker, asset_class, direction, requested_notional, portfolio_state, open_positions, data_age_seconds, **kw)


class ExecutionModelAdapter:
    """Wraps `apex.intraday.execution_model.simulate_fill`; delegates entirely, adds nothing."""

    def __init__(self, config: Any) -> None:
        self._config = config

    def simulate(self, *, direction: str, quantity: float, quote_timestamp: pd.Timestamp, bid: float | None, ask: float | None, last: float | None,
                 contract_multiplier: float = 1.0) -> Any:
        from apex.intraday.execution_model import simulate_fill
        return simulate_fill(direction=direction, quantity=quantity, quote_timestamp=quote_timestamp, bid=bid, ask=ask, last=last, config=self._config,
                             contract_multiplier=contract_multiplier)


class Phase7Evaluator:
    """Wraps `apex.performance.metrics.return_metrics` / `trade_metrics`; delegates entirely."""

    def __init__(self, config: Any) -> None:
        self._config = config

    def evaluate(self, returns: pd.Series, trades: pd.DataFrame | None = None) -> dict:
        from apex.performance.metrics import return_metrics, trade_metrics
        out = dict(return_metrics(returns, self._config))
        if trades is not None and "net_pnl" in trades:
            out.update(trade_metrics(trades["net_pnl"], trades.get("holding_seconds"), self._config))
        return out
