"""Reproducibility verification (spec section 27).

Integrity hash over: code_version, dataset content hash, feature-set snapshots,
label versions, config_version, random seed, the preregistered spec hash and the
model artifact bundle. Verdict:

    REPRODUCIBLE      every stored input still verifies AND (deep) an independent
                      re-execution in a scratch directory yields the SAME result hash
    NON_REPRODUCIBLE  with explicit reasons (dataset changed, artifact missing/corrupt,
                      spec hash mismatch, result mismatch, code version differs and the
                      result could not be re-confirmed, ...)

The re-execution never touches the registry, lifecycle, OOS access log or the
experiment's own stage checkpoints.
"""

from __future__ import annotations

import tempfile
from dataclasses import dataclass, field
from pathlib import Path

from apex.research_lab import run_store as rs
from apex.research_lab.common import DecisionState, ExperimentStatus, PreregistrationViolation, hash_of
from apex.research_lab.datasets import build_dataset
from apex.research_lab.resources import Budget
from apex.research_lab.spec import ExperimentSpec


@dataclass
class ReproducibilityReport:
    experiment_id: str
    verdict: str  # REPRODUCIBLE | NON_REPRODUCIBLE
    reasons: list[str] = field(default_factory=list)
    integrity_hash: str | None = None
    result_hash: str | None = None
    rerun_result_hash: str | None = None
    deep: bool = False
    executed_on_clean_tree: bool | None = None


def integrity_hash(spec: ExperimentSpec, data_hash: str | None, artifact_bundle_hash: str | None) -> str:
    return hash_of({
        "code_version": spec.code_version, "data_hash": data_hash, "feature_sets": [spec.baseline.feature_set, spec.challenger.feature_set],
        "label_versions": [spec.baseline.label, spec.challenger.label], "config_version": spec.config_version, "random_seed": spec.random_seed,
        "spec_hash": spec.preregistration_hash(), "artifact_bundle_hash": artifact_bundle_hash,
    })


def check_reproducibility(runner, experiment_id: str, deep: bool = True, require_clean_tree: bool = True) -> ReproducibilityReport:
    ctx = runner.ctx
    rep = ReproducibilityReport(experiment_id, "NON_REPRODUCIBLE", deep=deep)
    try:
        exp = ctx.experiments.get(experiment_id)
    except PreregistrationViolation as exc:
        rep.reasons.append(f"SPEC_HASH_MISMATCH: {exc}")
        return rep
    if exp.status not in (ExperimentStatus.COMPLETED, ExperimentStatus.INVALID):
        rep.reasons.append(f"EXPERIMENT_NOT_FINISHED: status {exp.status.value}")
        return rep
    spec = exp.spec
    store = rs.ExperimentRunStore(ctx.runs_dir, experiment_id)
    rep.result_hash = ctx.experiments.result_hash(experiment_id)
    prereg = store.try_read(rs.STAGE_PREREG) or {}
    rep.executed_on_clean_tree = prereg.get("executed_on_clean_working_tree")
    if require_clean_tree:
        if rep.executed_on_clean_tree is None:
            rep.reasons.append("REPO_STATE_UNRECORDED: the experiment did not record its working-tree state")
        elif rep.executed_on_clean_tree is False:
            rep.reasons.append("DIRTY_WORKING_TREE: the experiment ran with uncommitted changes "
                               f"(uncommitted_file_hash {(prereg.get('repo_state') or {}).get('uncommitted_file_hash', '?')[:16]}); it cannot be called fully reproducible from a commit")
    stored = runner.result_hash(store)
    if exp.decision != DecisionState.INVALID and stored != rep.result_hash:
        rep.reasons.append("STORED_STAGES_MODIFIED: checkpoint outputs no longer match the recorded result hash")
    ds_stage = store.try_read(rs.STAGE_DATASET)
    ff = store.try_read(rs.STAGE_FINAL_FIT)
    bundle = (ff or {}).get("challenger_bundle_hash")
    if ds_stage is None:
        rep.reasons.append("MISSING_DATASET_RECORD")
    else:
        try:
            ds = build_dataset(spec.dataset, runner.source, spec.resources.max_dataset_rows, validate=runner.validate_data)
            if ds.data_hash != ds_stage["data_hash"]:
                rep.reasons.append("DATASET_CHANGED: rebuilt data hash differs from the recorded one")
        except Exception as exc:
            rep.reasons.append(f"DATASET_UNAVAILABLE: {type(exc).__name__}: {exc}")
    if exp.decision != DecisionState.INVALID:
        if bundle is None:
            rep.reasons.append("MISSING_ARTIFACT_RECORD")
        elif not ctx.artifacts.verify_bundle(bundle):
            rep.reasons.append("ARTIFACT_MISSING_OR_CORRUPT")
    code_differs = spec.code_version != runner.code_version
    rep.integrity_hash = integrity_hash(spec, (ds_stage or {}).get("data_hash"), bundle)
    if deep and not rep.reasons and exp.decision != DecisionState.INVALID:
        with tempfile.TemporaryDirectory() as tmp:
            scratch = rs.ExperimentRunStore(Path(tmp), experiment_id)
            handler = runner.handlers[spec.experiment_type]
            try:
                handler(exp, scratch, Budget(spec.resources), mutate=False)
                rep.rerun_result_hash = runner.result_hash(scratch)
            except Exception as exc:
                rep.reasons.append(f"RERUN_FAILED: {type(exc).__name__}: {exc}")
        if rep.rerun_result_hash is not None and rep.rerun_result_hash != rep.result_hash:
            rep.reasons.append("RESULT_MISMATCH: re-execution produced a different result hash" + (f" (code_version differs: {spec.code_version} -> {runner.code_version})" if code_differs else ""))
    elif code_differs and not deep:
        rep.reasons.append(f"CODE_VERSION_DIFFERS: {spec.code_version} vs {runner.code_version}; not re-executed, so the result cannot be re-confirmed")
    if not rep.reasons:
        rep.verdict = "REPRODUCIBLE"
        if code_differs:
            rep.reasons.append(f"note: code_version differs ({spec.code_version} -> {runner.code_version}) but the re-execution result hash is identical")
    store.write_stage(rs.STAGE_REPRODUCIBILITY, {"verdict": rep.verdict, "reasons": rep.reasons, "result_hash": rep.result_hash, "integrity_hash": rep.integrity_hash,
                                                  "deep": deep, "verified_code_version": runner.code_version})
    return rep
