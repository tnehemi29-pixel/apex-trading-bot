"""One handle for everything operational under a single root directory.

    <root>/lab/      research & governance stores (apex.research_lab.context)
    <root>/ops/      audit.jsonl, health.jsonl, configs.jsonl, worker/, shadow_sessions/
    <root>/paper/    session_state.json, session_events.jsonl, journal.jsonl, snapshots/, stores/*.csv

The paper engine and the research worker share NOTHING mutable: the paper runtime reads the
activation log (read-only) and writes only under paper/ and ops/; the research worker writes
only under lab/ and ops/worker. They may share read-only market/research data.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Mapping

from apex.ops.audit import OperationalAuditLog
from apex.ops.config_registry import ConfigRegistry
from apex.ops.health import COMPONENTS, HealthRegistry
from apex.ops.repo_state import RepoState, get_repo_state
from apex.research_lab.common import Clock, utc_now
from apex.research_lab.context import GovernanceContext

SYSTEM_VERSION = "APEX-INTRADAY-V1-PHASE11"
DEFAULT_HEARTBEAT_TIMEOUTS = {"data_feed": 900.0, "research_worker": 3600.0, "portfolio_engine": 900.0}


@dataclass
class OpsContext:
    root: Path
    clock: Clock
    gov: GovernanceContext
    configs: ConfigRegistry
    audit: OperationalAuditLog
    health: HealthRegistry
    env: Mapping[str, str]
    repo_state_provider: Callable[[], RepoState]

    @property
    def paper_dir(self) -> Path:
        return self.root / "paper"

    @property
    def ops_dir(self) -> Path:
        return self.root / "ops"

    @staticmethod
    def open(root: Path, clock: Clock = utc_now, repo_state_provider: Callable[[], RepoState] | None = None, env: Mapping[str, str] | None = None,
             allow_dirty_activation: bool = False, heartbeat_timeouts: Mapping[str, float] | None = None) -> "OpsContext":
        root = Path(root)
        provider = repo_state_provider or get_repo_state
        env = os.environ if env is None else env
        gov = GovernanceContext.open(root / "lab", clock, repo_state_provider=provider, allow_dirty_activation=allow_dirty_activation)
        health = HealthRegistry(root / "ops" / "health.jsonl", clock, versions={c: SYSTEM_VERSION for c in COMPONENTS},
                                heartbeat_timeouts=heartbeat_timeouts or DEFAULT_HEARTBEAT_TIMEOUTS, env=env)
        return OpsContext(root, clock, gov, ConfigRegistry(root / "ops" / "configs.jsonl", clock), OperationalAuditLog(root / "ops" / "audit.jsonl", clock, env), health,
                          env, provider)
