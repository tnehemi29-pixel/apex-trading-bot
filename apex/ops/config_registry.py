"""Versioned configuration registry (Phase 9, sections 16-17).

A configuration version is IMMUTABLE and split into seven sections:
    strategy, portfolio_risk, execution_simulation, data, research, reporting, system
Each section is hashed separately, so a change in one section can never silently appear as a
change in another -- in particular, a change to the `strategy` section is detected, flagged, and
refused unless it is explicitly acknowledged (strategy changes belong to the research /
promotion process, not to configuration edits).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

from apex.research_lab.common import Clock, GovernanceError, IntegrityError, JsonlStore, hash_of, to_plain, utc_now

SECTIONS = ("strategy", "portfolio_risk", "execution_simulation", "data", "research", "reporting", "system")


class ConfigError(GovernanceError):
    pass


@dataclass(frozen=True)
class ConfigVersion:
    config_version: str
    created_at: str
    config_hash: str
    parent_version: str | None
    description: str
    sections: Mapping[str, Mapping[str, Any]]
    section_hashes: Mapping[str, str]
    strategy_changed: bool  # vs the parent (False for a root version)


def section_hashes(sections: Mapping[str, Mapping[str, Any]]) -> dict[str, str]:
    return {name: hash_of(sections[name]) for name in SECTIONS}


def config_hash(sections: Mapping[str, Mapping[str, Any]]) -> str:
    return hash_of(section_hashes(sections))


class ConfigRegistry:
    def __init__(self, path: Path, clock: Clock = utc_now) -> None:
        self._store = JsonlStore(path)
        self._clock = clock

    def _versions(self) -> dict[str, ConfigVersion]:
        out: dict[str, ConfigVersion] = {}
        for r in self._store.read_all():
            v = ConfigVersion(r["config_version"], r["created_at"], r["config_hash"], r["parent_version"], r["description"], r["sections"], r["section_hashes"],
                              r["strategy_changed"])
            if config_hash(v.sections) != v.config_hash or section_hashes(v.sections) != dict(v.section_hashes):
                raise IntegrityError(f"configuration {v.config_version!r} no longer matches its recorded hash (tampered)")
            out[v.config_version] = v
        return out

    def register(self, config_version: str, sections: Mapping[str, Mapping[str, Any]], description: str, parent_version: str | None = None,
                 acknowledge_strategy_change: bool = False) -> ConfigVersion:
        missing = [s for s in SECTIONS if s not in sections]
        extra = [s for s in sections if s not in SECTIONS]
        if missing or extra:
            raise ConfigError(f"configuration sections must be exactly {SECTIONS}; missing {missing}, unexpected {extra}")
        plain = {s: to_plain(sections[s]) for s in SECTIONS}
        h = config_hash(plain)
        existing = self._versions()
        if config_version in existing:
            if existing[config_version].config_hash != h:
                raise ConfigError(f"configuration {config_version!r} already exists with different content (versions are immutable)")
            return existing[config_version]
        strategy_changed = False
        if parent_version is not None:
            if parent_version not in existing:
                raise ConfigError(f"unknown parent configuration {parent_version!r}")
            strategy_changed = section_hashes(plain)["strategy"] != existing[parent_version].section_hashes["strategy"]
            if strategy_changed and not acknowledge_strategy_change:
                raise ConfigError("the `strategy` section differs from the parent version: strategy changes must go through the research/promotion process; "
                                  "pass acknowledge_strategy_change=True only when registering a version for an already-approved new strategy")
        self._store.append({"config_version": config_version, "created_at": self._clock().isoformat(), "config_hash": h, "parent_version": parent_version,
                            "description": description, "sections": plain, "section_hashes": section_hashes(plain), "strategy_changed": strategy_changed})
        return self._versions()[config_version]

    def get(self, config_version: str) -> ConfigVersion:
        v = self._versions().get(config_version)
        if v is None:
            raise ConfigError(f"unknown configuration version {config_version!r}")
        return v

    def exists(self, config_version: str) -> bool:
        return config_version in self._versions()

    def all(self) -> list[ConfigVersion]:
        return list(self._versions().values())

    def diff(self, a: str, b: str) -> list[str]:
        """Names of the sections that differ between two versions."""
        va, vb = self.get(a), self.get(b)
        return [s for s in SECTIONS if va.section_hashes[s] != vb.section_hashes[s]]
