"""One object wiring every research/governance store under a single directory.

    <root>/experiments.jsonl      preregistrations, statuses, results
    <root>/datasets.jsonl         dataset definitions
    <root>/oos_locks.jsonl        OOS locks + access log
    <root>/features.jsonl         feature-set registry
    <root>/model_versions.jsonl   model lifecycle + lineage
    <root>/activations.jsonl      hash-chained active-model manifests
    <root>/research_events.jsonl  drift / research events
    <root>/research_queue.jsonl   research task queue
    <root>/artifacts/  runs/  shadow/  reports/

The paper-trading engine never opens this directory except to read the
activation log (through `ManifestStore`).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable
from pathlib import Path

from apex.ops.repo_state import RepoState, get_repo_state
from apex.research_lab.common import Clock, utc_now
from apex.research_lab.datasets import DatasetRegistry, OOSLockRegistry
from apex.research_lab.features import FeatureSetRegistry
from apex.research_lab.lifecycle import ModelVersionRegistry
from apex.research_lab.manifest import ManifestStore
from apex.research_lab.models import ArtifactStore
from apex.research_lab.registry import ExperimentRegistry
from apex.research_lab.shadow import ShadowStore


@dataclass
class GovernanceContext:
    root: Path
    oos_locks: OOSLockRegistry
    experiments: ExperimentRegistry
    datasets: DatasetRegistry
    features: FeatureSetRegistry
    versions: ModelVersionRegistry
    manifests: ManifestStore
    artifacts: ArtifactStore
    shadow: ShadowStore
    clock: Clock
    repo_state_provider: Callable[[], RepoState] = field(default=get_repo_state)
    allow_dirty_activation: bool = False  # activation of a paper version requires a clean working tree unless this is set explicitly

    @property
    def runs_dir(self) -> Path:
        return self.root / "runs"

    @property
    def reports_dir(self) -> Path:
        return self.root / "reports"

    @staticmethod
    def open(root: Path, clock: Clock = utc_now, repo_state_provider: Callable[[], RepoState] | None = None,
             allow_dirty_activation: bool = False) -> "GovernanceContext":
        root = Path(root)
        locks = OOSLockRegistry(root / "oos_locks.jsonl", clock)
        return GovernanceContext(
            root=root, oos_locks=locks, experiments=ExperimentRegistry(root / "experiments.jsonl", oos_locks=locks, clock=clock),
            datasets=DatasetRegistry(root / "datasets.jsonl", clock), features=FeatureSetRegistry(root / "features.jsonl", clock),
            versions=ModelVersionRegistry(root / "model_versions.jsonl", clock), manifests=ManifestStore(root / "activations.jsonl", clock),
            artifacts=ArtifactStore(root / "artifacts"), shadow=ShadowStore(root / "shadow"), clock=clock,
            repo_state_provider=repo_state_provider or get_repo_state, allow_dirty_activation=allow_dirty_activation,
        )
