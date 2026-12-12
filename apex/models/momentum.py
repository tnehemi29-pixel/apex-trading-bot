import pandas as pd

from .linear_alpha import LinearAlphaModel


def momentum_indicator(close: pd.Series, lookback: int = 20) -> pd.Series:
    """Trailing return over `lookback` days — purely causal, uses only data
    up to and including the current row.
    """
    return close.pct_change(lookback)


class MomentumModel(LinearAlphaModel):
    def __init__(self, lookback: int = 20, horizon: int = 5):
        super().__init__(name="momentum", indicator_fn=lambda c: momentum_indicator(c, lookback), horizon=horizon)
        self.lookback = lookback
