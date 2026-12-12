"""Research-integrity invariants (Phase 9, section 31), checkable at any time over the governance stores:

  * OOS_LOCKED cannot enter training data           -> OOS_IN_TRAINING
  * ACTIVE model cannot be mutated in place          -> ACTIVE_MODEL_MUTATED   (manifest + artifact + lifecycle verification)
  * preregistration cannot be modified               -> PREREGISTRATION_TAMPERED
  * historical results cannot be overwritten         -> RESULT_OVERWRITTEN / REPORT_OVERWRITTEN
  * shadow cannot alter the active portfolio         -> SHADOW_RECORD_TYPE (+ `state_fingerprint` for before/after comparison)
  * a rejected model cannot become active            -> REJECTED_MODEL_ACTIVE
"""

from __future__ import annotations

from apex.ops.context import OpsContext
from apex.ops.invariants import InvariantViolation
from apex.ops.manifest_check import verify_active_manifest
from apex.ops.state_codec import encode
from apex.research_lab import run_store as rs
from apex.research_lab.common import ExperimentStatus, GovernanceError, ModelState, hash_of
from apex.research_lab.spec import PeriodSpec

_REJECTED = (ModelState.REJECTED, ModelState.INVALID, ModelState.FAILED_VALIDATION)


def state_fingerprint(engine) -> str:
    """Hash of the paper engine's complete in-memory state. Equal before/after a research or shadow operation == it did not touch the portfolio."""
    return hash_of(encode(engine))


def check_research_integrity(ops: OpsContext, strategy_ids: tuple[str, ...] = ("APEX-V1",)) -> list[InvariantViolation]:
    gov = ops.gov
    v: list[InvariantViolation] = []
    locks = gov.oos_locks.locks()
    for e_id in [e for e in _experiment_ids(ops)]:
        try:
            e = gov.experiments.get(e_id)  # re-verifies the preregistration hash
        except GovernanceError as exc:
            v.append(InvariantViolation("PREREGISTRATION_TAMPERED", f"{e_id}: {exc}"))
            continue
        started = gov.experiments.started_at(e_id)
        for lock in locks:
            if started is not None and lock["at"] > started:
                continue  # a lock placed after the experiment ran cannot have been violated by it
            lp = PeriodSpec(lock["start"], lock["end"])
            if set(e.asset_universe) & set(lock["universe"]) and (lp.overlaps(e.spec.research_period) or lp.overlaps(e.spec.validation_period)):
                v.append(InvariantViolation("OOS_IN_TRAINING", f"{e_id}: research/validation period overlaps locked OOS {lock['lock_id']}"))
        if e.status == ExperimentStatus.COMPLETED and e.decision is not None:
            store = rs.ExperimentRunStore(gov.runs_dir, e_id)
            rh = gov.experiments.result_hash(e_id)
            from apex.research_lab.runner import ResearchRunner
            if e.decision.value != "INVALID" and ResearchRunner.result_hash(store) != rh:
                v.append(InvariantViolation("RESULT_OVERWRITTEN", f"{e_id}: stored stage outputs no longer match the recorded result hash"))
            rep, stage = store.read_text("report.md"), store.try_read(rs.STAGE_REPORT)
            if stage and rep is not None and hash_of(rep) != stage.get("report_text_hash"):
                v.append(InvariantViolation("REPORT_OVERWRITTEN", f"{e_id}: report.md does not match its recorded hash"))
    for sid in strategy_ids:
        if gov.manifests.history(sid):
            res = verify_active_manifest(ops, sid)
            if not res.ok:
                v.append(InvariantViolation("ACTIVE_MODEL_MUTATED", "; ".join(res.failures)[:300]))
            for r in gov.manifests.history(sid):
                mv = gov.versions.get(r.manifest.model_version) if gov.versions.exists(r.manifest.model_version) else None
                if mv is not None and any(h["to"] in {s.value for s in _REJECTED} for h in mv.history):
                    v.append(InvariantViolation("REJECTED_MODEL_ACTIVE", f"{mv.model_version} was activated but its history contains a rejection state"))
    for rec in gov.shadow.load_records():
        if rec.get("portfolio_type") != "SHADOW":
            v.append(InvariantViolation("SHADOW_RECORD_TYPE", f"shadow record for {rec.get('shadow_model_version')} is typed {rec.get('portfolio_type')}"))
    return v


def _experiment_ids(ops: OpsContext) -> list[str]:
    from apex.research_lab.common import JsonlStore
    return [r["experiment_id"] for r in JsonlStore(ops.gov.root / "experiments.jsonl").read_all() if r.get("event") == "PREREGISTERED"]
