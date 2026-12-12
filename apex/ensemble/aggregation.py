"""Module 5 — Signal aggregation.

Weights are computed once, from training-precision only, and frozen —
never re-optimized after the model sees test-period data (Volume II, Module 5;
Volume IV Chapter 6 "Dynamic Weighting" — adjustments happen on long-run
evidence between full refits, not by peeking at the test window itself).
"""

from dataclasses import dataclass, field

import pandas as pd

from apex.models.base import AlphaModel, AlphaOutput


@dataclass
class EnsembleOutput:
    expected_return: pd.Series
    probability_positive: pd.Series
    confidence: pd.Series
    expected_volatility: pd.Series
    contributions: dict[str, pd.Series] = field(default_factory=dict)  # each model's own expected_return


class EnsembleModel:
    def __init__(self, models: list[AlphaModel]):
        if not models:
            raise ValueError("EnsembleModel requires at least one model")
        self.models = models
        self.weights: dict[str, float] = {}

    def fit(self, features: pd.DataFrame, close: pd.Series) -> "EnsembleModel":
        for model in self.models:
            model.fit(features, close)

        precisions = {m.name: (m.training_precision() or 1.0) for m in self.models}
        total = sum(precisions.values())
        self.weights = {name: p / total for name, p in precisions.items()}
        return self

    def predict(self, features: pd.DataFrame, close: pd.Series) -> EnsembleOutput:
        if not self.weights:
            raise RuntimeError("EnsembleModel.fit() must be called before predict()")

        outputs: dict[str, AlphaOutput] = {m.name: m.predict(features, close) for m in self.models}

        expected_return = sum(self.weights[name] * out.expected_return for name, out in outputs.items())
        probability_positive = sum(self.weights[name] * out.probability_positive for name, out in outputs.items())
        confidence = sum(self.weights[name] * out.confidence for name, out in outputs.items())
        expected_volatility = sum(self.weights[name] * out.expected_volatility for name, out in outputs.items())
        contributions = {name: out.expected_return for name, out in outputs.items()}

        return EnsembleOutput(
            expected_return=expected_return,
            probability_positive=probability_positive,
            confidence=confidence,
            expected_volatility=expected_volatility,
            contributions=contributions,
        )
