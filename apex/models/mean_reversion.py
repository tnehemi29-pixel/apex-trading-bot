import numpy as np
import pandas as pd

from .linear_alpha import LinearAlphaModel


def mean_reversion_indicator(close: pd.Series, window: int = 20) -> pd.Series:
    """Negative distance from a trailing SMA, in units of trailing std
    (price below its average -> positive indicator -> reversion-up
    expectation). Purely causal.
    """
    sma = close.rolling(window).mean()
    std = close.rolling(window).std()
    return -(close - sma) / std.replace(0, np.nan)


class MeanReversionModel(LinearAlphaModel):
    def __init__(self, window: int = 20, horizon: int = 5):
        super().__init__(
            name="mean_reversion", indicator_fn=lambda c: mean_reversion_indicator(c, window), horizon=horizon
        )
        self.window = window
