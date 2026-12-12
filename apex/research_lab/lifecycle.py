"""Model lifecycle and version lineage (spec sections 2, 24, 26, 31).

    RESEARCH -> CANDIDATE -> VALIDATED -> SHADOW -> PROMOTION_PENDING -> FROZEN_ACTIVE
    rejection states: REJECTED, INVALID, FAILED_VALIDATION, SUPERSEDED

Only a FROZEN_ACTIVE version may affect paper trading (enforced where the paper
engine consumes signals: see apex.research_lab.manifest.ManifestGuard).
`transition()` can never enter FROZEN_ACTIVE: that requires an
`ApprovalGrant`, which only `apex.research_lab.promotion` creates after an
explicit human approval (or an explicit rollback). Every change is an
append-only event; nothing is ever deleted or rewritten.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

from apex.research_lab.common import (
    Clock, IllegalTransition, IntegrityError, JsonlStore, ModelState, utc_now,
)

S = ModelState
_AUTOMATED_ACTORS = {"system", "auto", "automatic", "research_runner", "scheduler", "runner", "queue", "cron", "bot", ""}

_ALLOWED: dict[ModelState, set[ModelState]] = {
    S.RESEARCH: {S.CANDIDATE, S.INVALID, S.REJECTED},
    S.CANDIDATE: {S.VALIDATED, S.FAILED_VALIDATION, S.REJECTED, S.INVALID},
    S.VALIDATED: {S.SHADOW, S.REJECTED, S.SUPERSEDED},
    S.SHADOW: {S.PROMOTION_PENDING, S.FAILED_VALIDATION, S.REJECTED, S.SUPERSEDED},
    S.PROMOTION_PENDING: {S.SHADOW, S.REJECTED, S.SUPERSEDED},  # -> FROZEN_ACTIVE only through an ApprovalGrant
    S.FROZEN_ACTIVE: {S.SUPERSEDED},
    S.SUPERSEDED: set(),  # -> FROZEN_ACTIVE only through a rollback grant
    S.REJECTED: set(),
    S.INVALID: set(),
    S.FAILED_VALIDATION: set(),
}


def is_human_actor(actor: str) -> bool:
    a = actor.strip().lower()
    return bool(a) and a not in _AUTOMATED_ACTORS


@dataclass(frozen=True)
class ApprovalGrant:
    """Proof that an explicit approval (or rollback) action happened. Created by
    apex.research_lab.promotion only."""
    kind: str  # "PROMOTION" | "ROLLBACK" | "BASELINE"
    model_version: str
    approver: str
    reason: str
    activation_id: str


@dataclass
class ModelVersion:
    model_version: str
    strategy_id: str
    model_id: str
    feature_set_version: str
    artifact_hash: str
    config_version: str
    parent_version: str | None
    experiment_id: str | None
    derived_from: str | None
    supersedes: str | None
    state: ModelState
    created_at: str
    history: list[dict] = field(default_factory=list)  # every transition, oldest first

    def was_ever(self, state: ModelState) -> bool:
        return self.state == state or any(h["to"] == state.value for h in self.history)


class ModelVersionRegistry:
    def __init__(self, path: Path, clock: Clock = utc_now) -> None:
        self._store = JsonlStore(path)
        self._clock = clock

    # ------------------------------------------------------------------ writes
    def create(self, model_version: str, strategy_id: str, model_id: str, feature_set_version: str, artifact_hash: str, config_version: str,
               parent_version: str | None = None, experiment_id: str | None = None, derived_from: str | None = None, supersedes: str | None = None) -> ModelVersion:
        if any(r["event"] == "CREATED" and r["model_version"] == model_version for r in self._store.read_all()):
            raise IntegrityError(f"model version {model_version!r} already exists (versions are immutable and unique)")
        self._store.append({
            "event": "CREATED", "model_version": model_version, "strategy_id": strategy_id, "model_id": model_id, "feature_set_version": feature_set_version,
            "artifact_hash": artifact_hash, "config_version": config_version, "parent_version": parent_version, "experiment_id": experiment_id,
            "derived_from": derived_from, "supersedes": supersedes, "at": self._clock().isoformat(),
        })
        return self.get(model_version)

    def transition(self, model_version: str, to: ModelState, actor: str, reason: str, evidence: dict | None = None) -> ModelVersion:
        if to in (S.FROZEN_ACTIVE,):
            raise IllegalTransition("FROZEN_ACTIVE can only be entered through an explicit approval (apex.research_lab.promotion.approve) or rollback")
        cur = self.get(model_version)
        if to not in _ALLOWED[cur.state]:
            raise IllegalTransition(f"{model_version}: {cur.state.value} -> {to.value} is not an allowed lifecycle transition")
        if not actor.strip() or not reason.strip():
            raise IllegalTransition("every lifecycle transition needs an actor and a reason")
        self._append_transition(model_version, cur.state, to, actor, reason, evidence)
        return self.get(model_version)

    def _append_transition(self, model_version: str, frm: ModelState, to: ModelState, actor: str, reason: str, evidence: dict | None,
                           grant: ApprovalGrant | None = None) -> None:
        self._store.append({
            "event": "TRANSITION", "model_version": model_version, "from": frm.value, "to": to.value, "actor": actor, "reason": reason,
            "evidence": evidence or {}, "at": self._clock().isoformat(), "activation_id": grant.activation_id if grant else None,
        })

    def _activate(self, model_version: str, grant: ApprovalGrant) -> None:
        """Only for apex.research_lab.promotion."""
        if grant.model_version != model_version or not is_human_actor(grant.approver):
            raise IllegalTransition("activation requires a grant issued to a named human approver for this exact version")
        cur = self.get(model_version)
        ok_from = {"PROMOTION": S.PROMOTION_PENDING, "ROLLBACK": S.SUPERSEDED, "BASELINE": S.RESEARCH}[grant.kind]
        if cur.state != ok_from:
            raise IllegalTransition(f"{model_version}: {grant.kind} activation requires state {ok_from.value}, found {cur.state.value}")
        if grant.kind == "ROLLBACK" and not cur.was_ever(S.FROZEN_ACTIVE):
            raise IllegalTransition(f"{model_version} was never FROZEN_ACTIVE; it cannot be a rollback target")
        self._append_transition(model_version, cur.state, S.FROZEN_ACTIVE, grant.approver, grant.reason, {"kind": grant.kind}, grant)

    def _supersede(self, model_version: str, actor: str, reason: str, grant: ApprovalGrant) -> None:
        cur = self.get(model_version)
        if cur.state != S.FROZEN_ACTIVE:
            raise IllegalTransition(f"{model_version} is not FROZEN_ACTIVE; cannot supersede")
        self._append_transition(model_version, cur.state, S.SUPERSEDED, actor, reason, {"activation_id": grant.activation_id}, grant)

    # ------------------------------------------------------------------ reads
    def _replay(self) -> dict[str, ModelVersion]:
        out: dict[str, ModelVersion] = {}
        for r in self._store.read_all():
            if r["event"] == "CREATED":
                out[r["model_version"]] = ModelVersion(
                    model_version=r["model_version"], strategy_id=r["strategy_id"], model_id=r["model_id"], feature_set_version=r["feature_set_version"],
                    artifact_hash=r["artifact_hash"], config_version=r["config_version"], parent_version=r["parent_version"], experiment_id=r["experiment_id"],
                    derived_from=r["derived_from"], supersedes=r["supersedes"], state=S.RESEARCH, created_at=r["at"])
            elif r["event"] == "TRANSITION":
                v = out[r["model_version"]]
                v.history.append({"from": r["from"], "to": r["to"], "actor": r["actor"], "reason": r["reason"], "at": r["at"], "evidence": r["evidence"],
                                  "activation_id": r.get("activation_id")})
                v.state = ModelState(r["to"])
        return out

    def get(self, model_version: str) -> ModelVersion:
        vs = self._replay()
        if model_version not in vs:
            raise IntegrityError(f"unknown model version {model_version!r}")
        return vs[model_version]

    def exists(self, model_version: str) -> bool:
        return model_version in self._replay()

    def all(self) -> list[ModelVersion]:
        return list(self._replay().values())

    def active_version(self, strategy_id: str) -> ModelVersion | None:
        act = [v for v in self._replay().values() if v.strategy_id == strategy_id and v.state == S.FROZEN_ACTIVE]
        if len(act) > 1:
            raise IntegrityError(f"{len(act)} FROZEN_ACTIVE versions for {strategy_id}; exactly one is allowed")
        return act[0] if act else None

    def in_state(self, state: ModelState, strategy_id: str | None = None) -> list[ModelVersion]:
        return [v for v in self._replay().values() if v.state == state and (strategy_id is None or v.strategy_id == strategy_id)]
