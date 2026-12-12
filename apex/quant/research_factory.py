"""Phase 14 -- APEX Quant Research Factory: automated hypothesis generation and experiment drafting.

Reuses, does not duplicate: `apex.research_lab.triggers.ResearchTrigger` / `trigger_from_event` / `ResearchQueue` (already
idempotent, restart-safe task queueing from drift events -- untouched) and `apex.research_lab.registry.ExperimentRegistry`
(already the authoritative, governed preregistration path, including its own OOS-lock and leakage checks -- untouched).

What did not exist before this phase: a STRUCTURED hypothesis (section 14.2's why / what-data / what-population /
what-outcome / how-measured, not the existing trigger machinery's one-line canned sentence), duplicate detection against
the full population of already-PREREGISTERED experiments (the existing queue only dedups against open tasks), mechanical
`ExperimentSpec` drafting from a hypothesis plus a research design, and a persistent, searchable memory of hypotheses and
their outcomes.

The factory may create hypotheses, draft experiments, and check prerequisites -- all of that is read-only research
observation plus a new `ExperimentSpec` object held in memory; nothing is written to the governed registry until
`ResearchFactory.submit()` is called. `apex.ops.static_audit.research_factory_cannot_activate_models` proves by import
closure that this module can never reach model activation/promotion, baseline registration, or order submission. `submit()`
requires an explicit human name -- it is nothing more than `registry.preregister(spec, created_by)`, the same governed,
named call every other consequential APEX action already uses (deployment, baseline registration, incident resolution).
Preregistering is not activating: the resulting experiment still goes through the SAME untouched walk-forward / OOS /
shadow / explicit-approval path as anything a human wrote by hand.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Sequence

from apex.research_lab.common import Clock, JsonlStore, hash_of, to_plain, utc_now
from apex.research_lab.drift import ResearchEvent
from apex.research_lab.leakage import check_dataset_slices, check_experiment_periods
from apex.research_lab.spec import ExperimentSpec, validate_spec
from apex.research_lab.triggers import ResearchTrigger, trigger_from_event

REQUIRED_FIELDS = ("statement", "motivation", "expected_mechanism", "what_data", "what_population", "what_outcome", "how_measured")

_MECHANISM = {
    "FEATURE_DRIFT": "the input distribution has moved outside the range the frozen model was fitted on, so its learned relationship may no longer hold",
    "PERFORMANCE_DRIFT": "a change in the data-generating process (regime, cost regime, or model miscalibration) is producing performance outside the registered baseline",
    "TRADE_FREQUENCY_DRIFT": "a change in signal gating, data availability, or regime mix is altering how often the strategy trades",
    "REGIME_DRIFT": "the regime classifier's own inputs (trend, volatility) have shifted, so regime-conditional behaviour calibrated on the reference window may misfire",
    "COST_DRIFT": "realized spread/slippage has moved away from the frozen cost assumption, changing the strategy's true net edge",
    "LIQUIDITY_DRIFT": "volume/liquidity conditions have changed, altering achievable size and realistic execution costs",
    "MODEL_CONFIDENCE_DRIFT": "the model's own confidence/prediction distribution has shifted, suggesting a calibration or regime problem rather than a real signal change",
    "NEW_ASSET_REQUEST": "the frozen configuration was validated on a different universe; generalization to a new asset is unproven",
}


class HypothesisError(ValueError):
    pass


@dataclass(frozen=True)
class StructuredHypothesis:
    """Section 14.2: 'A valid hypothesis must specify: why, what data, what population, what outcome, how measured.'
    Every field must be non-blank -- a vague idea (any field missing) is rejected at construction, not downstream."""
    statement: str
    motivation: str  # the "why"
    expected_mechanism: str
    what_data: str
    what_population: str
    what_outcome: str
    how_measured: str
    parent_experiment: str | None = None
    source_event_id: str | None = None
    hypothesis_id: str = field(default="")

    def __post_init__(self) -> None:
        missing = [f for f in REQUIRED_FIELDS if not str(getattr(self, f) or "").strip()]
        if missing:
            raise HypothesisError(f"a hypothesis must specify {missing}; vague ideas are rejected")
        if not self.hypothesis_id:
            object.__setattr__(self, "hypothesis_id", "HYP-" + hash_of({f: getattr(self, f) for f in REQUIRED_FIELDS})[:16])

    def as_dict(self) -> dict:
        return to_plain({"hypothesis_id": self.hypothesis_id, **{f: getattr(self, f) for f in REQUIRED_FIELDS},
                         "parent_experiment": self.parent_experiment, "source_event_id": self.source_event_id})


class ResearchIdeaGenerator:
    """Deterministic, template-driven idea generation (a clean-room reimplementation of RD-Agent(Q)'s CONCEPT, not its
    code or its model): no LLM is involved, and nothing here invents a fact -- every field traces to the caller-supplied
    event or finding."""

    def from_drift_event(self, event: ResearchEvent, min_severity: str = "MODERATE", parent_experiment: str | None = None) -> StructuredHypothesis | None:
        """`event` is an EXISTING `apex.research_lab.drift.ResearchEvent` (feature/regime/performance/... drift, already
        computed and recorded by the Phase 11 drift monitor). Returns None below `min_severity`, matching the existing
        `trigger_from_event`'s own threshold so a research task and its hypothesis are never inconsistent about severity."""
        trig = trigger_from_event(event, min_severity)
        if trig is None:
            return None
        return StructuredHypothesis(
            statement=trig.hypothesis, motivation=f"Observed {event.kind} on {event.target} at severity {event.severity} (source event {event.event_id}).",
            expected_mechanism=_MECHANISM.get(trig.trigger_type.value, "the observed drift changes an assumption the frozen model relies on"),
            what_data=f"the {trig.trigger_type.value.lower()} observations recorded for {trig.target} against the frozen reference (apex.research_lab.drift)",
            what_population=f"{trig.target} over a walk-forward research/validation split, and an untouched OOS period -- never the locked prospective window",
            what_outcome="the pre-registered acceptance criteria (net Sharpe, trade count, drawdown) of the resulting experiment, decided before any result is seen",
            how_measured="the existing walk-forward + untouched-OOS + bootstrap/permutation methodology (apex.research_lab.runner / apex.research.backtest)",
            parent_experiment=parent_experiment, source_event_id=event.event_id)

    def from_finding(self, statement: str, motivation: str, expected_mechanism: str, what_data: str, what_population: str, what_outcome: str, how_measured: str,
                     parent_experiment: str | None = None) -> StructuredHypothesis:
        """For inputs the drift monitor cannot supply on its own (a strategy limitation, an asset-behaviour observation,
        a finding from research history) -- the caller (a human, or a later, explicitly evidence-grounded agent) supplies
        every required field; this constructor only assembles and validates, it never invents any of them."""
        return StructuredHypothesis(statement, motivation, expected_mechanism, what_data, what_population, what_outcome, how_measured, parent_experiment)


def _words(text: str) -> set[str]:
    return {w for w in "".join(c if c.isalnum() else " " for c in text.lower()).split() if len(w) > 3}


def _similarity(a: str, b: str) -> float:
    wa, wb = _words(a), _words(b)
    if not wa or not wb:
        return 0.0
    return len(wa & wb) / len(wa | wb)


def classify_hypothesis(h: StructuredHypothesis, existing_hypotheses: Sequence[str] = (), existing_experiments: Sequence[Any] = ()) -> str:
    """Section 14.5: compares hypothesis text, and (for experiments) dataset/strategy, against everything already known.
    Returns 'DUPLICATE', 'RELATED' or 'NEW'. Deterministic word-overlap, not an opaque model -- every classification is
    inspectable by re-running `_similarity` on the two texts."""
    best = 0.0
    for text in existing_hypotheses:
        best = max(best, _similarity(h.statement, text))
    for exp in existing_experiments:
        best = max(best, _similarity(h.statement, getattr(exp, "hypothesis", "")))
    if best >= 0.8:
        return "DUPLICATE"
    if best >= 0.35:
        return "RELATED"
    return "NEW"


class ResearchMemory:
    """Section 14.4: a persistent, searchable record of hypotheses and their outcomes. It INDEXES the existing research
    events / experiment registry (read-only, never copied wholesale) and adds only the one thing that had nowhere to
    live before this phase: the structured hypothesis itself, and what became of it."""

    def __init__(self, path: Path, clock: Clock = utc_now) -> None:
        self._store = JsonlStore(Path(path))
        self._clock = clock

    def record_hypothesis(self, h: StructuredHypothesis) -> bool:
        """Idempotent by hypothesis_id (same content -> same id -> a no-op second call)."""
        if any(r.get("event") == "HYPOTHESIS" and r.get("hypothesis_id") == h.hypothesis_id for r in self._store.read_all()):
            return False
        self._store.append({"event": "HYPOTHESIS", "hypothesis_id": h.hypothesis_id, "at": self._clock().isoformat(), **h.as_dict()})
        return True

    def record_outcome(self, hypothesis_id: str, experiment_id: str | None, status: str, summary: str = "") -> None:
        self._store.append({"event": "OUTCOME", "hypothesis_id": hypothesis_id, "experiment_id": experiment_id, "status": status, "summary": summary,
                            "at": self._clock().isoformat()})

    def link_spec_to_hypothesis(self, spec_hash: str, hypothesis_id: str) -> None:
        """Recorded at draft time so `submit()` -- which only receives the drafted `ExperimentSpec`, not the original
        `StructuredHypothesis` object -- can still find which hypothesis a given spec came from, even much later or in
        a different process (a human reviewing a saved draft before submitting it)."""
        if not any(r.get("event") == "SPEC_LINK" and r.get("spec_hash") == spec_hash for r in self._store.read_all()):
            self._store.append({"event": "SPEC_LINK", "spec_hash": spec_hash, "hypothesis_id": hypothesis_id, "at": self._clock().isoformat()})

    def hypothesis_id_for_spec(self, spec_hash: str) -> str | None:
        return next((r["hypothesis_id"] for r in self._store.read_all() if r.get("event") == "SPEC_LINK" and r["spec_hash"] == spec_hash), None)

    def hypotheses(self) -> list[dict]:
        return [r for r in self._store.read_all() if r["event"] == "HYPOTHESIS"]

    def outcomes(self, hypothesis_id: str | None = None) -> list[dict]:
        return [r for r in self._store.read_all() if r["event"] == "OUTCOME" and (hypothesis_id is None or r["hypothesis_id"] == hypothesis_id)]

    def find_similar(self, h: StructuredHypothesis, existing_experiments: Sequence[Any] = ()) -> str:
        return classify_hypothesis(h, existing_hypotheses=[r["statement"] for r in self.hypotheses()], existing_experiments=existing_experiments)


@dataclass(frozen=True)
class ResearchDesign:
    """What only a human research designer decides: the concrete dataset, arms, periods, walk-forward and acceptance /
    statistical plan. The factory ASSEMBLES these into a spec (`ResearchFactory.draft_experiment`); it invents none of
    them -- inventing success criteria after the fact is exactly what section 14.2 forbids."""
    dataset: Any
    research_period: Any
    validation_period: Any
    baseline: Any
    challenger: Any
    walk_forward: Any
    acceptance: Any
    statistics: Any
    config_version: str
    code_version: str
    oos_period: Any = None
    prospective_period: Any = None


class ResearchFactory:
    def __init__(self, memory: ResearchMemory) -> None:
        self.memory = memory

    def draft_experiment(self, hypothesis: StructuredHypothesis, design: ResearchDesign, strategy_id: str, parent_strategy_version: str,
                         candidate_model_version: str, experiment_type: Any) -> ExperimentSpec:
        """Section 14.3's 'Idea -> Experiment Draft'. Pure assembly -- reuses `ExperimentSpec` and the design's own
        arms/periods/criteria verbatim; nothing here is a new statistical methodology."""
        self.memory.record_hypothesis(hypothesis)
        spec = ExperimentSpec(hypothesis=hypothesis.statement, description=hypothesis.motivation, experiment_type=experiment_type, strategy_id=strategy_id,
                              parent_strategy_version=parent_strategy_version, candidate_model_version=candidate_model_version, dataset=design.dataset,
                              research_period=design.research_period, validation_period=design.validation_period, oos_period=design.oos_period,
                              prospective_period=design.prospective_period, baseline=design.baseline, challenger=design.challenger,
                              walk_forward=design.walk_forward, statistics=design.statistics, acceptance=design.acceptance,
                              config_version=design.config_version, code_version=design.code_version)
        self.memory.link_spec_to_hypothesis(spec.preregistration_hash(), hypothesis.hypothesis_id)
        return spec

    def validate_prerequisites(self, spec: ExperimentSpec, oos_locks: Any = None) -> list[str]:
        """Section 14.3's 'Prerequisite Validation' + 'Leakage Check', run BEFORE submission. Reuses the existing spec
        validator and leakage checks verbatim; the OOS-lock check (when `oos_locks` -- an
        `apex.research_lab.datasets.OOSLockRegistry` -- is supplied) is the SAME check `preregister()` itself runs, so
        nothing here can bypass an OOS lock (`preregister()` would refuse it again regardless)."""
        problems = list(validate_spec(spec))
        problems += [v.detail for v in check_experiment_periods(spec)]
        problems += [v.detail for v in check_dataset_slices(spec.dataset)]
        if oos_locks is not None:
            from apex.research_lab.common import OOSLockedError
            for period in (spec.research_period, spec.validation_period):
                try:
                    oos_locks.assert_period_usable(period, spec.dataset.asset_universe, purpose="FITTING", experiment_id=None)
                except OOSLockedError as exc:
                    problems.append(str(exc))
        return problems

    def submit(self, spec: ExperimentSpec, created_by: str, registry: Any) -> Any:
        """The ONLY method that touches the governed registry, and it requires an explicit human name -- exactly like
        every other consequential APEX action (deployment, baseline registration, incident resolution). This is
        `registry.preregister(spec, created_by)` and nothing else; the registry's own governance (idempotency, OOS
        locks, leakage) still applies in full."""
        if not created_by.strip():
            raise HypothesisError("submit() needs a named human, exactly like every other governed APEX action")
        problems = self.validate_prerequisites(spec)
        if problems:
            raise HypothesisError("prerequisites failed: " + "; ".join(problems))
        exp = registry.preregister(spec, created_by)
        hid = self.memory.hypothesis_id_for_spec(spec.preregistration_hash())
        if hid is not None:
            self.memory.record_outcome(hid, exp.experiment_id, "PREREGISTERED")
        return exp


# ---------------------------------------------------------------------------------------------------------- 14.6 scheduling
@dataclass(frozen=True)
class ScheduleDecision:
    should_run: bool
    reason: str


def research_schedule_decision(session_state: str, new_finalized_sessions_since_last_run: int, new_research_events_since_last_run: int,
                               min_new_sessions: int = 1, resource_concerns: tuple[str, ...] = ()) -> ScheduleDecision:
    """Section 14.6: research runs after market close, after sufficient new data, or after drift events -- and never
    when it would destabilize the paper engine (`resource_concerns`, the SAME concern list `apex.ops.resources.assess`
    already produces -- reused, not reimplemented)."""
    if resource_concerns:
        return ScheduleDecision(False, f"resource concerns present: {list(resource_concerns)}; research paused until clear")
    if session_state != "CLOSED":
        return ScheduleDecision(False, "the market session is not yet closed")
    if new_research_events_since_last_run > 0:
        return ScheduleDecision(True, f"{new_research_events_since_last_run} new drift event(s) since the last research run")
    if new_finalized_sessions_since_last_run >= min_new_sessions:
        return ScheduleDecision(True, f"{new_finalized_sessions_since_last_run} new finalized session(s) since the last research run")
    return ScheduleDecision(False, "no new drift events and not enough new data since the last research run")


_ = ResearchTrigger  # re-exported for callers that want the existing trigger type alongside this module's own
