"""Shared implementation for simple, interpretable single-indicator alpha
models (momentum, mean-reversion): fit a linear map from a causal indicator to
forward return on training data only, calibrate a Gaussian residual model for
probability/confidence, and freeze both for prediction.

This is deliberately not a black box — Volume IV's own philosophy prefers the
simpler model until a more complex one demonstrates a measurable edge, and we
don't have that evidence yet (see Volume IV Chapter 2 and the Research
Principles section of the skill).
"""

from typing import Callable

import numpy as np
import pandas as pd
from scipy.stats import norm

from .base import AlphaModel, AlphaOutput

MIN_TRAIN_OBSERVATIONS = 60


class InsufficientTrainingDataError(ValueError):
    pass


class LinearAlphaModel(AlphaModel):
    def __init__(self, name: str, indicator_fn: Callable[[pd.Series], pd.Series], horizon: int = 5):
        self.name = name
        self.horizon = horizon
        self._indicator_fn = indicator_fn
        self._slope: float | None = None
        self._intercept: float | None = None
        self._resid_std: float | None = None

    def fit(self, features: pd.DataFrame, close: pd.Series) -> "LinearAlphaModel":
        indicator = self._indicator_fn(close)
        # forward_return at t uses close[t+horizon], which is only valid to
        # use here because `close` passed in must already be a training-only
        # slice — the backtest engine is responsible for that boundary.
        forward_return = close.shift(-self.horizon) / close - 1

        train = pd.DataFrame({"x": indicator, "y": forward_return}).dropna()
        if len(train) < MIN_TRAIN_OBSERVATIONS:
            raise InsufficientTrainingDataError(
                f"{self.name}: only {len(train)} usable training rows, need >= {MIN_TRAIN_OBSERVATIONS}"
            )

        slope, intercept = np.polyfit(train["x"], train["y"], 1)
        residuals = train["y"] - (slope * train["x"] + intercept)
        resid_std = float(residuals.std())

        self._slope = float(slope)
        self._intercept = float(intercept)
        self._resid_std = max(resid_std, 1e-8)  # guard against a degenerate zero-variance fit
        return self

    @property
    def residual_std(self) -> float:
        if self._resid_std is None:
            raise RuntimeError(f"{self.name}: fit() must be called before accessing residual_std")
        return self._resid_std

    def training_precision(self) -> float | None:
        if self._resid_std is None:
            return None
        return 1 / (self._resid_std ** 2)

    def predict(self, features: pd.DataFrame, close: pd.Series) -> AlphaOutput:
        if self._slope is None:
            raise RuntimeError(f"{self.name}: fit() must be called before predict()")

        indicator = self._indicator_fn(close)
        expected_return = self._slope * indicator + self._intercept
        z = expected_return / self._resid_std

        probability_positive = pd.Series(norm.cdf(z), index=close.index)
        confidence = pd.Series(2 * norm.cdf(z.abs()) - 1, index=close.index)  # |z| squashed to [0, 1)

        log_returns = np.log(close / close.shift(1))
        expected_volatility = log_returns.rolling(20).std() * np.sqrt(252)

        return AlphaOutput(
            expected_return=expected_return,
            probability_positive=probability_positive,
            confidence=confidence,
            expected_volatility=expected_volatility,
        )
