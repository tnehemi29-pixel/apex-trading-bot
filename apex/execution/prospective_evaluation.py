"""Weekly/monthly/milestone evaluation logic for APEX-V1 prospective
trading, built on the equity curve. Every function here refuses to compute
a real statistic on insufficient data -- it reports INSUFFICIENT DATA
explicitly rather than producing a misleadingly precise number from a
handful of observations (Section 13 of the V1 request: distinguish observed
performance from statistically meaningful evidence).
"""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from apex.execution.prospective_ledger import load_equity_curve
from apex.research.metrics import max_drawdown, sharpe_ratio

MILESTONES = [30, 60, 90, 180, 252]


@dataclass
class PeriodEvaluation:
    n_days: int
    sufficient: bool
    total_return: float | None = None
    sharpe: float | None = None
    max_dd: float | None = None
    win_rate: float | None = None
    start_equity: float | None = None
    end_equity: float | None = None


def trading_days_observed(equity_curve_path: Path) -> int:
    df = load_equity_curve(equity_curve_path)
    return df["date"].nunique() if not df.empty else 0


def evaluate_period(equity_curve_path: Path, min_days: int, window_days: int | None = None) -> PeriodEvaluation:
    """`window_days=None` means "since inception"; otherwise the trailing N
    trading days of equity history.
    """
    df = load_equity_curve(equity_curve_path).sort_values("date").drop_duplicates("date", keep="last")
    n_days = len(df)

    if n_days < min_days:
        return PeriodEvaluation(n_days=n_days, sufficient=False)

    sub = df.tail(window_days) if window_days else df
    equity = sub["equity"].to_numpy()
    daily_returns = pd.Series(equity).pct_change().dropna()

    total_return = float(equity[-1] / equity[0] - 1) if equity[0] else float("nan")
    sharpe = sharpe_ratio(daily_returns) if len(daily_returns) > 1 else float("nan")
    dd = max_drawdown(daily_returns) if len(daily_returns) > 1 else float("nan")
    win_rate = float((daily_returns > 0).mean()) if len(daily_returns) > 0 else float("nan")

    return PeriodEvaluation(
        n_days=n_days, sufficient=True, total_return=total_return, sharpe=sharpe, max_dd=dd,
        win_rate=win_rate, start_equity=float(equity[0]), end_equity=float(equity[-1]),
    )


def milestone_status(equity_curve_path: Path) -> dict[int, str]:
    n_days = trading_days_observed(equity_curve_path)
    status = {}
    for milestone in MILESTONES:
        if n_days >= milestone:
            status[milestone] = "REACHED"
        else:
            status[milestone] = f"NOT YET REACHED ({n_days} of {milestone} trading days observed)"
    return status
