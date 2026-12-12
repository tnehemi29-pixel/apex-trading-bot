"""Deterministic drawdown engine (spec section 12).

Definitions (all on the DAILY end-of-day equity series):
  * The running peak starts at the initial equity (if known) and rises to
    each new equity high. Drawdown_t = equity_t / peak_t - 1 (<= 0).
  * A drawdown EPISODE begins at the last peak before equity first drops
    below it and ends at the first observation with equity >= that peak
    (the recovery). An episode with no such observation is ONGOING.
  * `peak_timestamp` is None when the peak is the initial equity itself
    (i.e. the account never exceeded its starting capital before the
    drawdown started).
  * drawdown_duration = observations (and calendar days) from the peak to
    the recovery (or to the last observation if ongoing);
    recovery_duration = trough to recovery (None while ongoing).
  * recovery_rate = recovered episodes / total episodes (None if none).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class DrawdownEpisode:
    peak_timestamp: pd.Timestamp | None
    peak_equity: float
    trough_timestamp: pd.Timestamp
    trough_equity: float
    drawdown: float  # negative fraction at the trough
    recovery_timestamp: pd.Timestamp | None
    recovered: bool
    drawdown_duration_observations: int
    drawdown_duration_days: int | None
    recovery_duration_observations: int | None
    recovery_duration_days: int | None


@dataclass
class DrawdownAnalysis:
    episodes: list[DrawdownEpisode] = field(default_factory=list)
    series: pd.DataFrame = field(default_factory=pd.DataFrame)  # equity, peak, drawdown per observation
    max_drawdown: float | None = None
    largest: DrawdownEpisode | None = None
    longest: DrawdownEpisode | None = None
    current_drawdown: float | None = None
    episode_count: int = 0
    recovered_count: int = 0
    recovery_rate: float | None = None
    observation_count: int = 0


def analyze_drawdowns(equity: pd.Series, initial_equity: float | None = None) -> DrawdownAnalysis:
    """`equity` must be indexed by monotonically increasing timestamps/dates."""
    eq = equity.dropna()
    n = len(eq)
    if n == 0:
        return DrawdownAnalysis()
    values = eq.to_numpy(dtype=float)
    idx = eq.index

    peak = initial_equity if initial_equity is not None else values[0]
    peak_pos: int | None = None if initial_equity is not None else 0  # None = initial equity (before the first observation)
    peaks = np.empty(n)
    episodes: list[DrawdownEpisode] = []
    in_dd = False
    trough_pos = 0
    ep_peak, ep_peak_pos = peak, peak_pos

    def days_between(a, b) -> int | None:
        if a is None or b is None:
            return None
        return int((pd.Timestamp(b) - pd.Timestamp(a)).days)

    def close_episode(recovery_pos: int | None) -> None:
        peak_ts = idx[ep_peak_pos] if ep_peak_pos is not None else None
        end_pos = recovery_pos if recovery_pos is not None else n - 1
        first_obs_after_peak = ep_peak_pos if ep_peak_pos is not None else -1
        rec_ts = idx[recovery_pos] if recovery_pos is not None else None
        episodes.append(DrawdownEpisode(
            peak_timestamp=peak_ts, peak_equity=float(ep_peak), trough_timestamp=idx[trough_pos],
            trough_equity=float(values[trough_pos]), drawdown=float(values[trough_pos] / ep_peak - 1),
            recovery_timestamp=rec_ts, recovered=recovery_pos is not None,
            drawdown_duration_observations=int(end_pos - first_obs_after_peak),
            drawdown_duration_days=days_between(peak_ts, rec_ts if rec_ts is not None else idx[n - 1]),
            recovery_duration_observations=int(recovery_pos - trough_pos) if recovery_pos is not None else None,
            recovery_duration_days=days_between(idx[trough_pos], rec_ts) if rec_ts is not None else None,
        ))

    for i in range(n):
        v = values[i]
        if v >= peak:
            if in_dd:
                close_episode(i)
                in_dd = False
            peak, peak_pos = v, i
        else:
            if not in_dd:
                in_dd = True
                ep_peak, ep_peak_pos = peak, peak_pos
                trough_pos = i
            elif v < values[trough_pos]:
                trough_pos = i
        peaks[i] = peak
    if in_dd:
        close_episode(None)

    dd = values / peaks - 1
    series = pd.DataFrame({"equity": values, "peak": peaks, "drawdown": dd}, index=idx)
    largest = min(episodes, key=lambda e: e.drawdown) if episodes else None
    longest = max(episodes, key=lambda e: e.drawdown_duration_observations) if episodes else None
    recovered = sum(1 for e in episodes if e.recovered)
    return DrawdownAnalysis(
        episodes=episodes, series=series, max_drawdown=float(dd.min()) if len(dd) else None, largest=largest, longest=longest,
        current_drawdown=float(dd[-1]), episode_count=len(episodes), recovered_count=recovered,
        recovery_rate=(recovered / len(episodes)) if episodes else None, observation_count=n,
    )
