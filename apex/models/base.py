"""Module 4 — Alpha model interface.

Every model outputs expected return, direction probability, confidence, and
expected volatility for a fixed forward horizon — never a bare direction
(Volume II, Module 4 / Volume IV, Chapter 5).
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass

import pandas as pd


@dataclass
class AlphaOutput:
    expected_return: pd.Series
    probability_positive: pd.Series
    confidence: pd.Series
    expected_volatility: pd.Series


class AlphaModel(ABC):
    name: str
    horizon: int

    @abstractmethod
    def fit(self, features: pd.DataFrame, close: pd.Series) -> "AlphaModel":
        """Fit using only the rows provided — caller is responsible for
        passing a training-only slice; the model has no notion of "future"
        data beyond what's in `close`/`features`.
        """
        raise NotImplementedError

    @abstractmethod
    def predict(self, features: pd.DataFrame, close: pd.Series) -> AlphaOutput:
        raise NotImplementedError

    def training_precision(self) -> float | None:
        """Optional reliability signal used for ensemble weighting (higher =
        more trustworthy). Returns None if a model doesn't expose one, in
        which case the ensemble falls back to equal weighting for it.
        """
        return None
