"""Cross-phase versioning (the request's CROSS-PHASE VERSIONING section): every new research artifact from Phase 12 on
stamps the same six-field version tuple, so a hypothesis, an experiment, an event or a research case can always be traced
back to the exact code and configuration that produced it.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass


@dataclass(frozen=True)
class VersionStamp:
    code_version: str  # git commit (or "dirty:<hash>" -- never silently blank)
    system_version: str  # apex.ops.context.SYSTEM_VERSION
    strategy_version: str | None = None
    model_version: str | None = None
    feature_version: str | None = None
    config_version: str | None = None
    experiment_id: str | None = None
    research_case_id: str | None = None

    def as_dict(self) -> dict:
        return asdict(self)


def from_repo_state(rs, system_version: str, **extra) -> VersionStamp:
    """`rs` is an `apex.ops.repo_state.RepoState` (or anything with `.git_commit` / `.working_tree_clean`)."""
    code = rs.git_commit if rs.working_tree_clean else f"dirty:{rs.git_commit}"
    return VersionStamp(code_version=code, system_version=system_version, **extra)
