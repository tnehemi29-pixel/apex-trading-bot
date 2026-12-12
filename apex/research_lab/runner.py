"""Deterministic research runner (spec sections 20, 27, 33-35).

Flow (each stage checkpointed, hash-verified, restart-safe):

    verify preregistration -> OOS-lock check -> build dataset -> leakage checks
    -> baseline walk-forward -> challenger walk-forward -> freeze selection
    -> final fit + artifacts -> OOS evaluation (frozen models, evaluation-only)
    -> robustness -> statistics (+ multiple-testing correction) -> comparison
    -> decision -> report -> store

Failures never disappear: leakage marks the experiment INVALID (no result is
labeled valid); every other failure (resource limit, unsupported type, error) writes a
structured failure record with the stages that DID complete and marks it FAILED.

Isolation: this module runs the research pipeline only. It imports no order /
execution / broker / portfolio-engine code, and never calls approve / activate /
rollback (the promotion functions) -- both enforced by tests. Fitting, selection
and thresholds see only the research + validation periods; the OOS window is read
once, after the model configuration is frozen, purpose='EVALUATION'.
"""

from __future__ import annotations

import traceback
from dataclasses import dataclass
from typing import Any, Callable

import pandas as pd

from apex.regime.labeling import threshold_regime
from apex.research_lab import run_store as rs
from apex.research_lab.common import (
    DecisionState, ExperimentStatus, ExperimentType, GovernanceError, IntegrityError, LeakageDetected, ModelState, ResourceLimitExceeded,
    SpecError, hash_of, to_plain,
)
from apex.research_lab.comparison import ArmEvaluation, assemble, compare_arms
from apex.research_lab.context import GovernanceContext
from apex.research_lab.datasets import DataSource, ResearchDataset, build_dataset
from apex.research_lab.drift import DEFAULT_DRIFT_CONFIG, DriftConfig, ResearchEventStore, event_from_drift, run_market_drift
from apex.research_lab.features import build_feature_matrix
from apex.research_lab.leakage import (
    LeakageCheck, LeakageViolation, check_causality, check_folds, check_label_in_features, cut_points, run_dataset_checks, run_static_checks,
)
from apex.research_lab.models import create_adapter
from apex.research_lab.multiple_testing import correct
from apex.research_lab.registry import Experiment
from apex.research_lab.report import render_report
from apex.research_lab.resources import Budget
from apex.research_lab.run_store import ExperimentRunStore
from apex.research_lab.spec import ArmSpec, ExperimentSpec
from apex.research_lab.stats_tests import (
    bootstrap_test, concentration_checks, cost_sensitivity, distribution_checks, permutation_test_portfolio, placebo_test, portfolio_series,
)
from apex.research_lab.walkforward import (
    AssetWalkForward, FoldResult, count_trades, generate_folds, make_positions, modal_config, run_asset_walk_forward, summarize_net, window_returns,
)

RESEARCH_ACTOR = "research_runner"
_REGIME_CODE = {"Bull / Low Vol": 0.0, "Bull / High Vol": 1.0, "Bear / Low Vol": 2.0, "Bear / High Vol": 3.0}  # fixed codes: a label's number never depends on which labels are present
_RESULT_STAGES = (rs.STAGE_BASELINE, rs.STAGE_CHALLENGER, rs.STAGE_SELECTION, rs.STAGE_FINAL_FIT, rs.STAGE_OOS, rs.STAGE_ROBUSTNESS, rs.STAGE_STATISTICS,
                  rs.STAGE_COMPARISON, rs.STAGE_DECISION)


class UnsupportedExperimentType(GovernanceError):
    pass


@dataclass
class RunOutcome:
    experiment_id: str
    status: ExperimentStatus
    decision: DecisionState | None
    result_hash: str | None
    failure: dict | None = None
    completed_stages: tuple[str, ...] = ()


# ------------------------------------------------------------------ (de)serialization of walk-forward results
def _series_dump(s: pd.Series) -> dict:
    return {"index": [pd.Timestamp(i).isoformat() for i in s.index], "values": [float(v) for v in s.to_numpy()]}


def _series_load(d: dict) -> pd.Series:
    return pd.Series(d["values"], index=pd.DatetimeIndex(pd.to_datetime(d["index"])), dtype=float)


def dump_arm(per_asset: dict[str, AssetWalkForward]) -> dict:
    out: dict[str, Any] = {}
    for t, a in per_asset.items():
        out[t] = {
            "folds": [to_plain(f) for f in a.folds], "selected_counts": dict(a.selected_counts),
            "frames": {str(i): {c: _series_dump(fr[c]) for c in fr.columns} for i, fr in a.test_frames.items()},
            "positions": {str(i): _series_dump(p) for i, p in a.test_positions.items()},
        }
    return out


def load_arm(d: dict) -> dict[str, AssetWalkForward]:
    out: dict[str, AssetWalkForward] = {}
    for t, a in d.items():
        w = AssetWalkForward(t)
        w.folds = [FoldResult(**f) for f in a["folds"]]
        w.selected_counts = dict(a["selected_counts"])
        for i, cols in a["frames"].items():
            w.test_frames[int(i)] = pd.DataFrame({c: _series_load(s) for c, s in cols.items()})
        for i, p in a["positions"].items():
            w.test_positions[int(i)] = _series_load(p)
        out[t] = w
    return out


def _summary_for_report(dumped: dict) -> dict:
    return {t: {"folds": a["folds"], "selected_counts": a["selected_counts"]} for t, a in dumped.items()}


class ResearchRunner:
    def __init__(self, ctx: GovernanceContext, source: DataSource, code_version: str, drift_cfg: DriftConfig = DEFAULT_DRIFT_CONFIG,
                 handlers: dict[ExperimentType, Callable[..., Any]] | None = None, validate_data: bool = True) -> None:
        self.ctx = ctx
        self.source = source
        self.code_version = code_version
        self.drift_cfg = drift_cfg
        self.validate_data = validate_data
        self.on_stage: Callable[[str, str], None] | None = None  # (experiment_id, stage) progress callback (Phase 9 worker heartbeat)
        self.events = ResearchEventStore(ctx.root / "research_events.jsonl", ctx.clock)
        self.handlers: dict[ExperimentType, Callable[..., Any]] = {
            **{t: self._model_comparison for t in (ExperimentType.FEATURE_TEST, ExperimentType.MODEL_TEST, ExperimentType.LABEL_TEST, ExperimentType.REGIME_TEST,
                                                    ExperimentType.COST_SENSITIVITY, ExperimentType.ROBUSTNESS_TEST, ExperimentType.ASSET_EXTENSION)},
            ExperimentType.DRIFT_ANALYSIS: self._drift_analysis,
        }
        if handlers:
            self.handlers.update(handlers)

    # ================================================================== public
    def run(self, experiment_id: str) -> RunOutcome:
        ctx = self.ctx
        exp = ctx.experiments.get(experiment_id)  # verifies the preregistration hash; a tampered spec raises here
        store = ExperimentRunStore(ctx.runs_dir, experiment_id)
        if exp.status in (ExperimentStatus.COMPLETED, ExperimentStatus.INVALID, ExperimentStatus.SUPERSEDED):
            return self._existing(exp, store)
        if exp.status in (ExperimentStatus.PREREGISTERED, ExperimentStatus.FAILED):
            ctx.experiments.set_status(experiment_id, ExperimentStatus.RUNNING, "run started" if exp.status == ExperimentStatus.PREREGISTERED else "retry after failure")
        spec = exp.spec
        budget = Budget(spec.resources)
        try:
            handler = self.handlers.get(spec.experiment_type)
            if handler is None:
                raise UnsupportedExperimentType(f"no research handler is registered for {spec.experiment_type.value}")
            outputs = handler(exp, store, budget, mutate=True)
            return self._finish(exp, store, outputs)
        except LeakageDetected as exc:
            return self._invalid(exp, store, str(exc))
        except Exception as exc:  # every failure becomes a structured record; nothing is swallowed silently
            return self._fail(exp, store, exc)

    def _existing(self, exp: Experiment, store: ExperimentRunStore) -> RunOutcome:
        return RunOutcome(exp.experiment_id, exp.status, exp.decision, self.ctx.experiments.result_hash(exp.experiment_id) if exp.decision else None,
                          completed_stages=tuple(store.completed_stages()))

    # ------------------------------------------------------------------ terminal handling
    def _fail(self, exp: Experiment, store: ExperimentRunStore, exc: Exception) -> RunOutcome:
        record: dict[str, Any] = {"failed_stage_hint": type(exc).__name__, "error_type": type(exc).__name__, "message": str(exc)[:2000],
                  "traceback_tail": traceback.format_exc().splitlines()[-6:], "completed_stages": store.completed_stages(), "partial": True,
                  "code": getattr(exc, "failure_code", None) or "NO_HANDLER" if isinstance(exc, UnsupportedExperimentType) else "RESOURCE_LIMIT" if isinstance(exc, ResourceLimitExceeded) else "ERROR"}
        store.write_stage("failure", record)
        self.ctx.experiments.set_status(exp.experiment_id, ExperimentStatus.FAILED, f"{record['code']}: {record['message'][:200]}")
        return RunOutcome(exp.experiment_id, ExperimentStatus.FAILED, None, None, record, tuple(store.completed_stages()))

    def _invalid(self, exp: Experiment, store: ExperimentRunStore, reason: str) -> RunOutcome:
        summary = {"decision": DecisionState.INVALID.value, "reason": reason, "note": "no performance result from this experiment may be labeled valid"}
        store.write_stage(rs.STAGE_DECISION, {"decision": DecisionState.INVALID.value, "reason": reason, "criteria": [], "sufficiency": {"ok": False}})
        rh = hash_of(summary)
        self.ctx.experiments.record_result(exp.experiment_id, summary, DecisionState.INVALID, rh)
        self.ctx.experiments.set_status(exp.experiment_id, ExperimentStatus.INVALID, reason[:300])
        self._version_after_decision(exp, DecisionState.INVALID)
        text = render_report(exp, {rs.STAGE_LEAKAGE: store.try_read(rs.STAGE_LEAKAGE), rs.STAGE_DECISION: store.try_read(rs.STAGE_DECISION)}, self.ctx)
        store.write_text("report.md", text)
        store.write_stage(rs.STAGE_REPORT, {"report_text_hash": hash_of(text)})
        return RunOutcome(exp.experiment_id, ExperimentStatus.INVALID, DecisionState.INVALID, rh, None, tuple(store.completed_stages()))

    def _finish(self, exp: Experiment, store: ExperimentRunStore, outputs: dict) -> RunOutcome:
        decision = DecisionState(outputs[rs.STAGE_DECISION]["decision"])
        result_hash = self.result_hash(store)
        summary = self._summary(outputs, decision, result_hash)
        self.ctx.experiments.record_result(exp.experiment_id, summary, decision, result_hash)
        self.ctx.experiments.set_status(exp.experiment_id, ExperimentStatus.COMPLETED, f"decision {decision.value}")
        self._version_after_decision(exp, decision)
        return RunOutcome(exp.experiment_id, ExperimentStatus.COMPLETED, decision, result_hash, None, tuple(store.completed_stages()))

    @staticmethod
    def result_hash(store: ExperimentRunStore) -> str:
        return hash_of({s: store.stage_hash(s) for s in _RESULT_STAGES if store.stage_hash(s) is not None})

    @staticmethod
    def _summary(outputs: dict, decision: DecisionState, result_hash: str) -> dict:
        dec = outputs[rs.STAGE_DECISION]
        stats = outputs.get(rs.STAGE_STATISTICS) or {}
        oos = outputs.get(rs.STAGE_OOS) or {}
        return {"decision": decision.value, "result_hash": result_hash, "criteria": dec.get("criteria"), "sufficiency": dec.get("sufficiency"),
                "primary_p_value": (stats.get("permutation") or {}).get("values", {}).get("p_value"), "corrected": stats.get("correction"),
                "challenger_bundle_hash": (outputs.get(rs.STAGE_FINAL_FIT) or {}).get("challenger_bundle_hash"),
                "oos": {k: (oos.get(k) or {}).get("net_return") for k in ("baseline", "challenger")} if oos else None,
                "note": "describes the preregistered research question; not a trading decision"}

    def _version_after_decision(self, exp: Experiment, decision: DecisionState) -> None:
        """Automatic REJECTION of weak/invalid candidates (spec goal); never an automatic activation."""
        v = exp.spec.candidate_model_version
        if exp.spec.experiment_type == ExperimentType.DRIFT_ANALYSIS or not self.ctx.versions.exists(v):
            return
        cur = self.ctx.versions.get(v).state
        target = {DecisionState.SUPPORTED: ModelState.VALIDATED, DecisionState.REJECTED: ModelState.FAILED_VALIDATION, DecisionState.INVALID: ModelState.INVALID}.get(decision)
        if target is not None and cur in (ModelState.CANDIDATE, ModelState.RESEARCH):
            if cur == ModelState.RESEARCH and target != ModelState.INVALID:
                self.ctx.versions.transition(v, ModelState.CANDIDATE, RESEARCH_ACTOR, "experiment run produced a candidate")
            self.ctx.versions.transition(v, target, RESEARCH_ACTOR, f"research decision {decision.value}", {"experiment_id": exp.experiment_id})

    # ================================================================== staged execution helpers
    def _stage(self, store: ExperimentRunStore, name: str, fn: Callable[[], Any], budget: Budget) -> Any:
        if self.on_stage is not None:
            self.on_stage(store.dir.name, name)
        cached = store.try_read(name)
        if cached is not None:
            return cached
        budget.check(name)
        out = fn()
        store.write_stage(name, out)
        return store.read_stage(name)

    def _prereg_record(self, exp: Experiment) -> dict:
        """Verified preregistration + the repository state the experiment ran under (Phase 9: a dirty tree is recorded, never hidden)."""
        st = self.ctx.repo_state_provider()
        return {"preregistration_hash": exp.preregistration_hash, "verified": True, "repo_state": to_plain(st),
                "executed_on_clean_working_tree": bool(st.working_tree_clean)}

    def _build(self, spec: ExperimentSpec, budget: Budget) -> ResearchDataset:
        self.ctx.datasets.register(spec.dataset)
        ds = build_dataset(spec.dataset, self.source, spec.resources.max_dataset_rows, validate=self.validate_data)
        budget.check_rows(ds.rows)
        return ds

    # ================================================================== model comparison pipeline
    def _model_comparison(self, exp: Experiment, store: ExperimentRunStore, budget: Budget, mutate: bool) -> dict:
        spec, ctx = exp.spec, self.ctx
        S: dict[str, Any] = {}
        S[rs.STAGE_PREREG] = self._stage(store, rs.STAGE_PREREG, lambda: self._prereg_record(exp), budget)

        def oos_lock_check() -> dict:
            for p in (spec.research_period, spec.validation_period):
                ctx.oos_locks.assert_period_usable(p, spec.asset_universe, "FITTING", exp.experiment_id)
            return {"ok": True, "locks": [l["lock_id"] for l in ctx.oos_locks.locks()]}
        S[rs.STAGE_OOS_LOCK] = self._stage(store, rs.STAGE_OOS_LOCK, oos_lock_check, budget)

        ds = self._build(spec, budget)
        prior = store.try_read(rs.STAGE_DATASET)
        S[rs.STAGE_DATASET] = self._stage(store, rs.STAGE_DATASET, lambda: {"dataset_id": ds.definition.dataset_id, "data_hash": ds.data_hash, "rows": ds.rows,
                                                                            "warnings": ds.warnings, "validation_errors": []}, budget)
        if prior is not None and prior["data_hash"] != ds.data_hash:
            raise IntegrityError("dataset content changed since the checkpoint (data_hash differs): the experiment is not reproducible from stored inputs")

        S[rs.STAGE_LEAKAGE] = self._stage(store, rs.STAGE_LEAKAGE, lambda: to_plain(self._leakage(spec, ds, budget)), budget)
        if not S[rs.STAGE_LEAKAGE]["passed"]:
            raise LeakageDetected("; ".join(f"{v['code']}: {v['detail']}" for v in S[rs.STAGE_LEAKAGE]["violations"]))

        domain_end = {t: int(ds.frames[t].index.searchsorted(spec.validation_period.end_ts + pd.Timedelta(days=1))) for t in spec.asset_universe}
        domain_start = {t: int(ds.frames[t].index.searchsorted(spec.research_period.start_ts)) for t in spec.asset_universe}

        def walk(arm: ArmSpec) -> dict:
            per_asset = {}
            for t in spec.asset_universe:
                frame = ds.frames[t].iloc[domain_start[t]:domain_end[t]]
                per_asset[t] = run_asset_walk_forward(t, frame, arm, spec.walk_forward, spec.random_seed, spec.code_version, budget)
            return dump_arm(per_asset)

        S[rs.STAGE_BASELINE] = self._stage(store, rs.STAGE_BASELINE, lambda: walk(spec.baseline), budget)
        S[rs.STAGE_CHALLENGER] = self._stage(store, rs.STAGE_CHALLENGER, lambda: walk(spec.challenger), budget)
        base_eval = assemble("baseline", load_arm(S[rs.STAGE_BASELINE]))
        chal_eval = assemble("challenger", load_arm(S[rs.STAGE_CHALLENGER]))

        def freeze() -> dict:
            sel: dict[str, Any] = {arm_name: {t: modal_config(ev.per_asset[t].selected_counts, arm).config_id() for t in spec.asset_universe}
                   for arm_name, ev, arm in (("baseline", base_eval, spec.baseline), ("challenger", chal_eval, spec.challenger))}
            sel["frozen_hash"] = hash_of(sel)
            sel["selected_from"] = "walk-forward VALIDATION windows only (research+validation periods); OOS not accessed"
            return sel
        S[rs.STAGE_SELECTION] = self._stage(store, rs.STAGE_SELECTION, freeze, budget)

        fitted: dict[str, dict[str, Any]] = {}

        def final_fit() -> dict:
            out: dict[str, Any] = {}
            for arm_name, arm in (("baseline", spec.baseline), ("challenger", spec.challenger)):
                members: dict[str, str] = {}
                for t in spec.asset_universe:
                    cfg = next(m for m in arm.models if m.config_id() == S[rs.STAGE_SELECTION][arm_name][t])
                    frame = ds.frames[t].iloc[domain_start[t]:domain_end[t]]  # research+validation rows only
                    feats = build_feature_matrix(arm.feature_set, frame)
                    ad = create_adapter(cfg.family, cfg.hyperparameters, arm.feature_set.feature_set_version, spec.random_seed, spec.code_version)
                    ad.fit(feats, frame["close"], {"start": str(frame.index[0].date()), "end": str(frame.index[-1].date())})
                    fitted.setdefault(arm_name, {})[t] = ad
                    members[t] = ctx.artifacts.save(ad)
                out[f"{arm_name}_artifacts"] = members
                out[f"{arm_name}_bundle_hash"] = ctx.artifacts.save_bundle(members, {"arm": arm_name, "experiment": exp.preregistration_hash})
            return out
        S[rs.STAGE_FINAL_FIT] = self._stage(store, rs.STAGE_FINAL_FIT, final_fit, budget)
        if not fitted:  # resumed from checkpoint: reload the frozen models from the artifact store (hash-verified)
            for arm_name in ("baseline", "challenger"):
                fitted[arm_name] = ctx.artifacts.load_bundle(S[rs.STAGE_FINAL_FIT][f"{arm_name}_bundle_hash"])
        if mutate:
            self._register_candidate(exp, S[rs.STAGE_FINAL_FIT]["challenger_bundle_hash"])

        S[rs.STAGE_OOS] = self._stage(store, rs.STAGE_OOS, lambda: self._oos(exp, ds, fitted, domain_end, mutate, budget), budget)
        S[rs.STAGE_ROBUSTNESS] = self._stage(store, rs.STAGE_ROBUSTNESS, lambda: self._robustness(spec, ds, chal_eval), budget)
        S[rs.STAGE_STATISTICS] = self._stage(store, rs.STAGE_STATISTICS, lambda: self._statistics(exp, ds, chal_eval), budget)
        S[rs.STAGE_COMPARISON] = self._stage(store, rs.STAGE_COMPARISON, lambda: to_plain(self._comparison(spec, ds, base_eval, chal_eval)), budget)
        S[rs.STAGE_DECISION] = self._stage(store, rs.STAGE_DECISION, lambda: self._decide(spec, S, base_eval, chal_eval), budget)
        S["walk_forward_summaries"] = {"baseline": _summary_for_report(S[rs.STAGE_BASELINE]), "challenger": _summary_for_report(S[rs.STAGE_CHALLENGER])}
        self._write_report(exp, store, S, budget)
        return S

    # ------------------------------------------------------------------ leakage stage
    def _leakage(self, spec: ExperimentSpec, ds: ResearchDataset, budget: Budget) -> LeakageCheck:
        v: list[LeakageViolation] = list(run_static_checks(spec).violations) + list(run_dataset_checks(spec, ds).violations)
        for t in spec.asset_universe:
            frame = ds.frames[t]
            folds = generate_folds(len(frame.iloc[: int(frame.index.searchsorted(spec.validation_period.end_ts + pd.Timedelta(days=1))) - int(frame.index.searchsorted(spec.research_period.start_ts))]),
                                   spec.walk_forward)
            v += check_folds(folds, spec.walk_forward.embargo)
            pts = cut_points(len(frame), 5)
            for arm in (spec.baseline, spec.challenger):
                budget.check(f"leakage {t} {arm.name}")
                if arm.feature_set.feature_names:
                    v += check_causality(lambda d, fs=arm.feature_set: build_feature_matrix(fs, d), frame, f"{t}/{arm.feature_set.feature_set_version}", pts)
                    v += check_label_in_features(build_feature_matrix(arm.feature_set, frame), frame["close"], arm.label.horizon)
                v += check_causality(lambda d, r=arm.regime: threshold_regime(d["close"], r.return_window, r.vol_window).map(_REGIME_CODE).to_frame("regime"),
                                     frame, f"{t}/regime", pts)
                # end-to-end: a model fit on early data must predict identically at row t with or without the future
                first = arm.models[0]
                early = frame.iloc[: spec.walk_forward.initial_train]
                try:
                    ad = create_adapter(first.family, first.hyperparameters, arm.feature_set.feature_set_version, spec.random_seed, spec.code_version)
                    ad.fit(build_feature_matrix(arm.feature_set, early), early["close"])
                    v += check_causality(lambda d, a=ad, fs=arm.feature_set: a.predict(build_feature_matrix(fs, d), d["close"]).expected_return.to_frame("er"), frame,
                                         f"{t}/{arm.name}/prediction", pts)
                except Exception as exc:  # a config that cannot be fit here is reported by the walk-forward stage, not silently passed
                    if not isinstance(exc, (ValueError, SpecError)):
                        raise
        return LeakageCheck.from_violations(v)

    # ------------------------------------------------------------------ OOS stage
    def _oos(self, exp: Experiment, ds: ResearchDataset, fitted: dict, domain_end: dict, mutate: bool, budget: Budget) -> dict:
        spec, ctx = exp.spec, self.ctx
        if spec.oos_period is None:
            return {"status": "NOT_CONFIGURED"}
        if mutate:  # a reproducibility re-run (mutate=False) re-reads the same window without adding an access-log entry
            ctx.oos_locks.assert_period_usable(spec.oos_period, spec.asset_universe, "EVALUATION", exp.experiment_id)
        out: dict[str, Any] = {"status": "OK", "period": {"start": spec.oos_period.start, "end": spec.oos_period.end}, "selection_frozen_before_access": True}
        for arm_name, arm in (("baseline", spec.baseline), ("challenger", spec.challenger)):
            nets, gross, turnover, trades = {}, {}, {}, 0
            for t in spec.asset_universe:
                frame = ds.frames[t]
                lo = int(frame.index.searchsorted(spec.oos_period.start_ts))
                hi = int(frame.index.searchsorted(spec.oos_period.end_ts + pd.Timedelta(days=1)))
                if hi - lo <= 1:
                    continue
                budget.check(f"oos {t}")
                ad = fitted[arm_name][t]
                upto = frame.iloc[:hi]
                feats = build_feature_matrix(arm.feature_set, upto)
                o = ad.predict(feats, upto["close"])
                regimes = threshold_regime(upto["close"], arm.regime.return_window, arm.regime.vol_window)
                window = upto.index[lo:hi]
                pos = make_positions(o, regimes, arm, window)
                fr = window_returns(pos, upto["close"].pct_change(), arm.cost_bps)
                nets[t], gross[t], turnover[t], trades = fr["net"], fr["gross"], fr["turnover"], trades + count_trades(pos)
            net = portfolio_series(nets)
            s = summarize_net(net)
            s.update({"trade_count": trades, "gross_return": float((1 + portfolio_series(gross)).prod() - 1) if gross else None, "net_series": {"index": [pd.Timestamp(i).isoformat() for i in net.index], "values": [float(x) for x in net.to_numpy()]}})
            out[arm_name] = s
        return out

    # ------------------------------------------------------------------ robustness + statistics
    def _asset_returns(self, ds: ResearchDataset, ev: ArmEvaluation) -> dict[str, pd.Series]:
        return {t: ds.frames[t]["close"].pct_change().reindex(ev.asset_positions[t].index).fillna(0.0) for t in ev.asset_positions if len(ev.asset_positions[t])}

    def _robustness(self, spec: ExperimentSpec, ds: ResearchDataset, chal: ArmEvaluation) -> dict:
        grid = tuple(sorted(set(spec.transaction_cost_assumptions.sensitivity_bps) | {spec.acceptance.require_positive_at_cost_bps, spec.challenger.cost_bps}))
        pos = {t: p for t, p in chal.asset_positions.items() if len(p)}
        ret = self._asset_returns(ds, chal)
        return {
            "cost_sensitivity": to_plain(cost_sensitivity(chal.gross, chal.turnover, grid)), "placebo": to_plain(placebo_test(pos, ret, spec.challenger.cost_bps, spec.statistics, spec.random_seed)),
            "distribution": to_plain(distribution_checks(chal.net)), "concentration": to_plain(concentration_checks(chal.net)),
        }

    def _statistics(self, exp: Experiment, ds: ResearchDataset, chal: ArmEvaluation) -> dict:
        spec = exp.spec
        plan = spec.statistics
        pos = {t: p for t, p in chal.asset_positions.items() if len(p)}
        ret = self._asset_returns(ds, chal)
        boot = bootstrap_test(chal.net, plan, spec.random_seed)
        perm = permutation_test_portfolio(pos, ret, spec.challenger.cost_bps, plan, spec.random_seed)
        m = self.ctx.experiments.family_hypothesis_count(plan.experiment_family_id, up_to=exp.created_at)
        # Holm only: p-values of family members whose result was RECORDED before this experiment started running
        # (append-only timestamps, so a later re-execution sees exactly the same set).
        started = self.ctx.experiments.started_at(exp.experiment_id)
        others = []
        for e in self.ctx.experiments.family(plan.experiment_family_id):
            if e.experiment_id == exp.experiment_id or not e.result_summary or e.result_summary.get("primary_p_value") is None:
                continue
            at = self.ctx.experiments.result_at(e.experiment_id)
            if started is not None and at is not None and pd.Timestamp(at) <= pd.Timestamp(started):
                others.append(float(e.result_summary["primary_p_value"]))
        p = perm.values.get("p_value") if perm.status == "OK" else None
        corr = correct(plan.multiple_testing_method, p, plan.alpha, m, others)  # method comes from the PREREGISTERED plan
        return {"bootstrap": to_plain(boot), "permutation": to_plain(perm), "correction": to_plain(corr), "family_id": plan.experiment_family_id,
                "family_size_at_preregistration": m, "preregistered_method": plan.multiple_testing_method}

    def _comparison(self, spec: ExperimentSpec, ds: ResearchDataset, base: ArmEvaluation, chal: ArmEvaluation) -> dict:
        regimes = {t: threshold_regime(ds.frames[t]["close"], spec.challenger.regime.return_window, spec.challenger.regime.vol_window) for t in spec.asset_universe}
        return compare_arms(base, chal, regimes)

    # ------------------------------------------------------------------ decision
    def _decide(self, spec: ExperimentSpec, S: dict, base: ArmEvaluation, chal: ArmEvaluation) -> dict:
        acc = spec.acceptance
        cs, bs = chal.summary, base.summary
        oos = S[rs.STAGE_OOS]
        co = (oos.get("challenger") or {}) if oos.get("status") == "OK" else {}
        suff: dict[str, Any] = {
            "folds": {"observed": cs["fold_count"], "required": acc.min_folds, "ok": cs["fold_count"] >= acc.min_folds},
            "test_observations": {"observed": cs["n_obs"], "required": acc.min_test_observations, "ok": cs["n_obs"] >= acc.min_test_observations},
            "trades": {"observed": chal.trade_count, "required": acc.min_trades, "ok": chal.trade_count >= acc.min_trades},
            "oos_observations": {"observed": co.get("n_obs", 0), "required": acc.min_oos_observations,
                                 "ok": spec.oos_period is None or co.get("n_obs", 0) >= acc.min_oos_observations},
        }
        suff["ok"] = all(v["ok"] for v in suff.values() if isinstance(v, dict))
        corr = S[rs.STAGE_STATISTICS]["correction"]
        conc = S[rs.STAGE_ROBUSTNESS]["concentration"]["values"]
        grid = {g["cost_bps"]: g for g in (S[rs.STAGE_ROBUSTNESS]["cost_sensitivity"].get("values") or {}).get("grid", [])}
        at_cost = grid.get(acc.require_positive_at_cost_bps)

        def crit(name: str, passed: bool | None, observed: Any, threshold: Any) -> dict:
            return {"name": name, "passed": bool(passed), "observed": observed, "threshold": threshold}

        sh_b, sh_c = bs.get("sharpe"), cs.get("sharpe")
        dd_b, dd_c = bs.get("max_drawdown"), cs.get("max_drawdown")
        all_c = {
            "sharpe_improvement": crit("sharpe_improvement", sh_b is not None and sh_c is not None and sh_c - sh_b >= acc.min_sharpe_improvement,
                                       None if sh_b is None or sh_c is None else sh_c - sh_b, acc.min_sharpe_improvement),
            "net_return_positive": crit("net_return_positive", (cs.get("net_return") or 0) > 0 if acc.require_positive_net_return else True, cs.get("net_return"), 0.0),
            "corrected_p_value": crit("corrected_p_value", corr.get("adjusted_p") is not None and corr["adjusted_p"] <= acc.max_corrected_p_value, corr.get("adjusted_p"),
                                      acc.max_corrected_p_value),
            "drawdown_not_worse": crit("drawdown_not_worse", dd_b is not None and dd_c is not None and abs(dd_c) - abs(dd_b) <= acc.max_drawdown_worsening,
                                       None if dd_b is None or dd_c is None else abs(dd_c) - abs(dd_b), acc.max_drawdown_worsening),
            "quarter_concentration": crit("quarter_concentration", conc.get("top_quarter_share") is not None and conc["top_quarter_share"] <= acc.max_top_quarter_share,
                                          conc.get("top_quarter_share"), acc.max_top_quarter_share),
            "cost_robust": crit("cost_robust", at_cost is not None and at_cost["net_return"] > 0, None if at_cost is None else at_cost["net_return"], acc.require_positive_at_cost_bps),
            "oos_not_negative": crit("oos_not_negative", spec.oos_period is not None and co.get("net_return") is not None and co["net_return"] >= 0, co.get("net_return"), 0.0),
        }
        results = []
        for name in (*acc.primary, *acc.secondary):
            results.append({**all_c.get(name, crit(name, False, None, None)), "tier": "primary" if name in acc.primary else "secondary",
                            **({} if name in all_c else {"note": "unknown criterion: fails closed"})})
        primary_ok = all(r["passed"] for r in results if r["tier"] == "primary")
        secondary_ok = all(r["passed"] for r in results if r["tier"] == "secondary")
        if not suff["ok"]:
            decision, why = DecisionState.INCONCLUSIVE, "sufficiency criteria not met: " + ", ".join(k for k, v in suff.items() if isinstance(v, dict) and not v["ok"])
        elif primary_ok and secondary_ok:
            decision, why = DecisionState.SUPPORTED, "all preregistered primary and secondary criteria met"
        elif primary_ok:
            decision, why = DecisionState.PARTIALLY_SUPPORTED, "primary criteria met; secondary failed: " + ", ".join(r["name"] for r in results if r["tier"] == "secondary" and not r["passed"])
        else:
            decision, why = DecisionState.REJECTED, "primary criteria failed: " + ", ".join(r["name"] for r in results if r["tier"] == "primary" and not r["passed"])
        return {"decision": decision.value, "reason": why, "criteria": results, "sufficiency": suff}

    # ------------------------------------------------------------------ report + candidate registration
    def _write_report(self, exp: Experiment, store: ExperimentRunStore, S: dict, budget: Budget) -> None:
        budget.check("report")
        text = render_report(exp, S, self.ctx)
        store.write_text("report.md", text)
        store.write_stage(rs.STAGE_REPORT, {"report_text_hash": hash_of(text)})

    def _register_candidate(self, exp: Experiment, bundle_hash: str) -> None:
        spec, ctx = exp.spec, self.ctx
        mv = spec.candidate_model_version
        if ctx.versions.exists(mv):
            if ctx.versions.get(mv).artifact_hash != bundle_hash:
                raise IntegrityError(f"model version {mv!r} already exists with a different artifact; versions are immutable")
            return
        active = ctx.versions.active_version(spec.strategy_id)
        ctx.versions.create(mv, spec.strategy_id, f"{spec.challenger.name}-{bundle_hash[:10]}", spec.challenger.feature_set.feature_set_version, bundle_hash, spec.config_version,
                            parent_version=active.model_version if active else spec.parent_strategy_version, experiment_id=exp.experiment_id,
                            derived_from=active.model_version if active else spec.parent_strategy_version)
        ctx.features.register(spec.challenger.feature_set)
        ctx.versions.transition(mv, ModelState.CANDIDATE, RESEARCH_ACTOR, "candidate created by experiment run", {"experiment_id": exp.experiment_id})

    # ================================================================== drift-analysis experiment
    def _drift_analysis(self, exp: Experiment, store: ExperimentRunStore, budget: Budget, mutate: bool) -> dict:
        spec = exp.spec
        S: dict[str, Any] = {rs.STAGE_PREREG: self._stage(store, rs.STAGE_PREREG, lambda: self._prereg_record(exp), budget)}
        ds = self._build(spec, budget)
        S[rs.STAGE_DATASET] = self._stage(store, rs.STAGE_DATASET, lambda: {"dataset_id": ds.definition.dataset_id, "data_hash": ds.data_hash, "rows": ds.rows,
                                                                            "warnings": ds.warnings, "validation_errors": []}, budget)
        S[rs.STAGE_LEAKAGE] = self._stage(store, rs.STAGE_LEAKAGE, lambda: to_plain(LeakageCheck.from_violations(list(run_static_checks(spec).violations) + list(run_dataset_checks(spec, ds).violations))), budget)
        if not S[rs.STAGE_LEAKAGE]["passed"]:
            raise LeakageDetected("; ".join(f"{v['code']}: {v['detail']}" for v in S[rs.STAGE_LEAKAGE]["violations"]))

        def drift() -> dict:
            results = []
            for t in spec.asset_universe:
                f = ds.frames[t]
                ref = f[(f.index >= spec.research_period.start_ts) & (f.index <= spec.research_period.end_ts)]
                cur = f[(f.index >= spec.validation_period.start_ts) & (f.index <= spec.validation_period.end_ts)]
                fs = spec.challenger.feature_set
                rf, cf = (build_feature_matrix(fs, f).reindex(ref.index), build_feature_matrix(fs, f).reindex(cur.index)) if fs.feature_names else (None, None)
                reg = threshold_regime(f["close"], spec.regime_definition.return_window, spec.regime_definition.vol_window)
                for r in run_market_drift(ref, cur, rf, cf, reg.reindex(ref.index).dropna(), reg.reindex(cur.index).dropna(), self.drift_cfg):
                    results.append({**to_plain(r), "asset": t})
            return {"results": results}
        S[rs.STAGE_DRIFT] = self._stage(store, rs.STAGE_DRIFT, drift, budget)
        res = S[rs.STAGE_DRIFT]["results"]
        ok = [r for r in res if r["status"] == "OK"]
        drifted = [r for r in ok if r["drifted"]]
        if not ok:
            dec, why = DecisionState.INCONCLUSIVE, "no detector had sufficient data"
        elif drifted:
            dec, why = DecisionState.SUPPORTED, f"{len(drifted)} of {len(ok)} detector results flagged drift (evidence to investigate, not proof of failure)"
        else:
            dec, why = DecisionState.REJECTED, "no detector flagged drift at the configured thresholds"
        S[rs.STAGE_DECISION] = self._stage(store, rs.STAGE_DECISION, lambda: {"decision": dec.value, "reason": why, "criteria": [], "sufficiency": {"ok": bool(ok)}}, budget)
        if mutate:
            when = self.ctx.clock().isoformat()
            for r in drifted:
                from apex.research_lab.drift import DriftResult
                ev = event_from_drift(DriftResult(**{k: v for k, v in r.items() if k != "asset"}), when, context=exp.experiment_id + str(r.get("asset")))
                if ev is not None:
                    self.events.record(ev)
        self._write_report(exp, store, S, budget)
        return S
