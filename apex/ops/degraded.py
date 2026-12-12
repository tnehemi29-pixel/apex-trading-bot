"""Documented, deterministic degraded-mode policy (Phase 9, section 14).

Component            Non-healthy effect on the PAPER engine
-------------------  ---------------------------------------------------------------------------------------------
active_manifest      DO NOT START. (If it fails mid-session the session HALTS: no further cycles.)
portfolio_engine     HALT: no further cycles.
storage              HALT: no further cycles (nothing can be persisted, so nothing may be executed).
data_feed            Block NEW ENTRIES; exits proceed under the existing exit logic. Session DEGRADED.
signal_engine        Block new entries; exits proceed.
execution_simulator  Block new entries; exits proceed.
(reconciliation)     The engine itself halts new entries on a reconciliation failure (Phase 6); the session goes HALTED.
research_worker      No effect. Paper continues with the frozen active model. Session shows DEGRADED.
research_queue       No effect. (as above)
performance_engine   No effect on trading; performance reporting is skipped and flagged.
reporting            No effect on trading.
base44_sync          No effect. Local operation continues; payloads are spooled to an outbox by the syncer.
feature_engine       Block new entries (signals depend on it); exits proceed.
risk_engine          Block new entries (risk decisions are safety-critical); safe exits proceed. (Phase 10)
entry_engine/exit_engine  entry_engine failure blocks entries; exit_engine failure HALTS (positions could not be de-risked safely).
"""

from __future__ import annotations

from apex.ops.health import ComponentStatus, HealthRegistry

STOP_TRADING = ("active_manifest", "portfolio_engine", "storage", "exit_engine")
BLOCK_ENTRIES = ("data_feed", "signal_engine", "execution_simulator", "feature_engine", "entry_engine", "risk_engine")
NO_TRADING_EFFECT = ("research_worker", "research_queue", "performance_engine", "reporting", "base44_sync")
_NON_HEALTHY = (ComponentStatus.DEGRADED, ComponentStatus.STALE, ComponentStatus.FAILED)


def _bad(health: HealthRegistry, names: tuple[str, ...]) -> list[str]:
    return [n for n in names if health.status_of(n) in _NON_HEALTHY]


def must_stop_trading(health: HealthRegistry) -> list[str]:
    return _bad(health, STOP_TRADING)


def entries_blocked_by(health: HealthRegistry) -> list[str]:
    return _bad(health, BLOCK_ENTRIES)


def degraded_view(health: HealthRegistry) -> list[str]:
    """Every non-healthy, non-disabled component (what the operator sees), regardless of its effect on trading."""
    return health.degraded_components()
