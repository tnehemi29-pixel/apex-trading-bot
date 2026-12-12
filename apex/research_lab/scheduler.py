"""When research may run (spec sections 33-34): after market close, on explicit research
windows, when enough new data exists, or after a drift event -- never during market hours
and never every intraday cycle. Pure decision function; it runs nothing itself. The
market engine and the research worker are separate processes.
"""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd


@dataclass(frozen=True)
class ResearchScheduleConfig:
    market_tz: str = "America/New_York"
    market_close_hour: int = 16
    market_close_minute: int = 0
    after_close_buffer_minutes: int = 30
    min_new_observations: int = 5  # new daily bars since the last run before a routine run is worthwhile
    min_seconds_between_runs: int = 6 * 3600
    explicit_windows: tuple[tuple[str, str], ...] = ()  # ISO (start, end) UTC intervals the operator scheduled


@dataclass(frozen=True)
class ScheduleDecision:
    run: bool
    reason: str


def _during_market_hours(now_local: pd.Timestamp, cfg: ResearchScheduleConfig) -> bool:
    if now_local.weekday() >= 5:
        return False
    open_ = now_local.replace(hour=9, minute=30, second=0, microsecond=0)
    close = now_local.replace(hour=cfg.market_close_hour, minute=cfg.market_close_minute, second=0, microsecond=0)
    return open_ <= now_local < close + pd.Timedelta(minutes=cfg.after_close_buffer_minutes)


def should_run_research(now: pd.Timestamp, cfg: ResearchScheduleConfig, last_run: pd.Timestamp | None, new_observations: int, pending_drift_events: int,
                        queued_tasks: int) -> ScheduleDecision:
    if now.tzinfo is None:
        return ScheduleDecision(False, "now must be timezone-aware")
    if queued_tasks <= 0 and pending_drift_events <= 0 and new_observations < cfg.min_new_observations:
        return ScheduleDecision(False, "nothing to do: no queued tasks, no drift events, too little new data")
    if last_run is not None and (now - last_run).total_seconds() < cfg.min_seconds_between_runs:
        return ScheduleDecision(False, "ran too recently (min_seconds_between_runs)")
    for s, e in cfg.explicit_windows:
        if pd.Timestamp(s, tz="UTC") <= now < pd.Timestamp(e, tz="UTC"):
            return ScheduleDecision(True, "inside an explicitly scheduled research window")
    local = now.tz_convert(cfg.market_tz)
    if _during_market_hours(local, cfg):
        return ScheduleDecision(False, "market hours: research never competes with the live paper engine")
    if pending_drift_events > 0:
        return ScheduleDecision(True, "drift event pending (outside market hours)")
    if queued_tasks > 0:
        return ScheduleDecision(True, "queued research task (outside market hours)")
    return ScheduleDecision(True, "sufficient new data after market close")
