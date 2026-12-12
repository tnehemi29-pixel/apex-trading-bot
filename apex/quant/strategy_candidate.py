"""Phase 18 -- a proposed change to the active strategy, expressed as ONE atomic, machine-readable diff (sections
24-27). `StrategyCandidate` is a thin wrapper around Phase 8's OWN model lifecycle
(`apex.research_lab.lifecycle.ModelVersionRegistry`) -- it never invents a parallel state machine. This module can
create a new `ModelVersion` (which lands in `ModelState.RESEARCH`, the same starting state any hand-drafted model
version starts in) and can point at one by id, but it has NO import of, and NO path to,
`apex.research_lab.promotion` -- the ONLY module that can move a version to `SHADOW`, `PROMOTION_PENDING` or
`FROZEN_ACTIVE`. A candidate born from an observed trading loss goes through the exact same untouched walk-forward /
OOS-lock / shadow / explicit-human-approval chain as anything a human proposed by hand; nothing here shortens it.

RETRAINING and STRATEGY_CHANGE are structurally distinct, not just a label a caller could set inconsistently: a
RETRAINING candidate's diff must be `RETRAIN_ONLY` (same model family, same features, same thresholds -- only
re-fit on more data); a STRATEGY_CHANGE candidate's diff must be anything else (a genuine change to a
decision-relevant rule). `CandidateDiff` is a single dataclass, not a list -- atomicity ("one change per candidate")
is enforced by the type itself, not a convention a caller has to remember.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from apex.research_lab.common import Clock, JsonlStore, hash_of, to_plain, utc_now
from apex.research_lab.lifecycle import ModelVersion, ModelVersionRegistry

DIFF_KINDS = ("ADDED_FEATURE", "REMOVED_FEATURE", "THRESHOLD_CHANGE", "MODEL_SWAP", "SIZING_RULE_CHANGE", "REGIME_RULE_CHANGE", "EXECUTION_RULE_CHANGE",
             "DATA_SOURCE_CHANGE", "RETRAIN_ONLY")
CANDIDATE_KINDS = ("RETRAINING", "STRATEGY_CHANGE")
RISK_LEVELS = ("LOW", "MODERATE", "HIGH")


class StrategyCandidateError(ValueError):
    pass


@dataclass(frozen=True)
class CandidateDiff:
    """Exactly one change. `previous_value`/`new_value` are plain, loggable values (a number, a name, a short
    string) -- never an executable object -- so a diff can be read, diffed and audited without importing any
    strategy code."""
    kind: str
    target: str  # the specific parameter, feature, threshold or component name being changed
    previous_value: Any
    new_value: Any

    def __post_init__(self) -> None:
        if self.kind not in DIFF_KINDS:
            raise StrategyCandidateError(f"diff kind must be one of {DIFF_KINDS}, got {self.kind!r}")
        if not self.target.strip():
            raise StrategyCandidateError("a diff must name a target")
        if self.previous_value == self.new_value:
            raise StrategyCandidateError("a diff whose previous and new value are identical is not a change")


@dataclass(frozen=True)
class StrategyCandidate:
    candidate_id: str
    hypothesis_id: str  # a candidate must trace to a Phase 14 StructuredHypothesis -- never invented from nowhere
    parent_strategy_version: str  # the model_version this candidate proposes to change, e.g. ModelVersionRegistry.active_version(...).model_version
    kind: str  # RETRAINING | STRATEGY_CHANGE
    diff: CandidateDiff
    expected_mechanism: str
    affected_components: tuple[str, ...]
    risk_of_change: str  # LOW | MODERATE | HIGH
    model_version: str | None = None  # set once a real ModelVersion has been created for this candidate
    created_at: str = ""

    def __post_init__(self) -> None:
        if self.kind not in CANDIDATE_KINDS:
            raise StrategyCandidateError(f"kind must be one of {CANDIDATE_KINDS}, got {self.kind!r}")
        if self.kind == "RETRAINING" and self.diff.kind != "RETRAIN_ONLY":
            raise StrategyCandidateError("a RETRAINING candidate's diff must be RETRAIN_ONLY -- anything else is a STRATEGY_CHANGE")
        if self.kind == "STRATEGY_CHANGE" and self.diff.kind == "RETRAIN_ONLY":
            raise StrategyCandidateError("RETRAIN_ONLY names no decision-relevant change; it cannot back a STRATEGY_CHANGE candidate")
        if self.risk_of_change not in RISK_LEVELS:
            raise StrategyCandidateError(f"risk_of_change must be one of {RISK_LEVELS}, got {self.risk_of_change!r}")
        if not self.hypothesis_id or not self.parent_strategy_version:
            raise StrategyCandidateError("a candidate must name the hypothesis it came from and the version it proposes to change")
        if not self.affected_components:
            raise StrategyCandidateError("a candidate must name at least one affected component")

    def as_dict(self) -> dict:
        return to_plain({"candidate_id": self.candidate_id, "hypothesis_id": self.hypothesis_id, "parent_strategy_version": self.parent_strategy_version,
                         "kind": self.kind, "diff": to_plain(self.diff), "expected_mechanism": self.expected_mechanism,
                         "affected_components": list(self.affected_components), "risk_of_change": self.risk_of_change, "model_version": self.model_version,
                         "created_at": self.created_at})


class StrategyCandidateStore:
    """Append-only, replay-reconstructed, idempotent by candidate content -- the same discipline as every other
    Phase 18 store. `link_model_version` is the ONLY mutation this store allows after opening; nothing here ever
    changes `kind`, `diff` or `hypothesis_id` once set."""

    def __init__(self, path: Path, clock: Clock = utc_now) -> None:
        self._store = JsonlStore(Path(path))
        self._clock = clock

    def _replay(self) -> dict[str, StrategyCandidate]:
        out: dict[str, StrategyCandidate] = {}
        for r in self._store.read_all():
            if r["event"] == "OPENED":
                diff = CandidateDiff(r["diff"]["kind"], r["diff"]["target"], r["diff"]["previous_value"], r["diff"]["new_value"])
                out[r["candidate_id"]] = StrategyCandidate(r["candidate_id"], r["hypothesis_id"], r["parent_strategy_version"], r["kind"], diff,
                                                           r["expected_mechanism"], tuple(r["affected_components"]), r["risk_of_change"], created_at=r["at"])
            elif r["event"] == "LINKED_MODEL_VERSION":
                c = out[r["candidate_id"]]
                out[r["candidate_id"]] = StrategyCandidate(c.candidate_id, c.hypothesis_id, c.parent_strategy_version, c.kind, c.diff, c.expected_mechanism,
                                                           c.affected_components, c.risk_of_change, r["model_version"], c.created_at)
        return out

    def open_candidate(self, hypothesis_id: str, parent_strategy_version: str, kind: str, diff: CandidateDiff, expected_mechanism: str,
                       affected_components: list[str] | tuple[str, ...], risk_of_change: str) -> StrategyCandidate:
        """Idempotent by content: proposing the identical change twice returns the same candidate rather than a
        second copy of it."""
        key = {"hypothesis_id": hypothesis_id, "parent": parent_strategy_version, "kind": kind, "diff": to_plain(diff)}
        cid = "CAND-" + hash_of(key)[:16]
        existing = self._replay()
        if cid in existing:
            return existing[cid]
        cand = StrategyCandidate(cid, hypothesis_id, parent_strategy_version, kind, diff, expected_mechanism, tuple(affected_components), risk_of_change,
                                 created_at=self._clock().isoformat())
        self._store.append({"event": "OPENED", "candidate_id": cid, "hypothesis_id": hypothesis_id, "parent_strategy_version": parent_strategy_version,
                            "kind": kind, "diff": to_plain(diff), "expected_mechanism": expected_mechanism, "affected_components": list(affected_components),
                            "risk_of_change": risk_of_change, "at": cand.created_at})
        return cand

    def link_model_version(self, candidate_id: str, model_version: str) -> StrategyCandidate:
        current = self._replay().get(candidate_id)
        if current is None:
            raise StrategyCandidateError(f"no such candidate {candidate_id!r}")
        if current.model_version is not None and current.model_version != model_version:
            raise StrategyCandidateError(f"candidate {candidate_id!r} already names model_version {current.model_version!r}")
        self._store.append({"event": "LINKED_MODEL_VERSION", "candidate_id": candidate_id, "model_version": model_version, "at": self._clock().isoformat()})
        return self._replay()[candidate_id]

    def get(self, candidate_id: str) -> StrategyCandidate | None:
        return self._replay().get(candidate_id)

    def all(self) -> list[StrategyCandidate]:
        return list(self._replay().values())


def materialize_research_version(registry: ModelVersionRegistry, candidate: StrategyCandidate, strategy_id: str, model_version: str, model_id: str,
                                 feature_set_version: str, artifact_hash: str, config_version: str, experiment_id: str | None = None) -> ModelVersion:
    """Creates the real `ModelVersion` a candidate proposes to become -- lands in `ModelState.RESEARCH`, the exact
    same starting state every model version starts in (`ModelVersionRegistry.create`, untouched). `strategy_id` is
    never guessed from `parent_strategy_version` (a model_version string) -- exactly like every other caller of
    `create()` in this codebase (e.g. `apex.research_lab.promotion.bootstrap_baseline`), it is supplied explicitly.
    This function cannot advance the version any further: it has no import of `apex.research_lab.promotion`, so a
    candidate, however it was generated, still needs the same walk-forward / OOS / shadow / explicit-approval chain
    as anything a human drafted by hand."""
    return registry.create(model_version=model_version, strategy_id=strategy_id, model_id=model_id, feature_set_version=feature_set_version,
                           artifact_hash=artifact_hash, config_version=config_version, parent_version=candidate.parent_strategy_version,
                           experiment_id=experiment_id, derived_from=candidate.candidate_id)
