"""Preregistered experiment specification (spec sections 3-5, 8-10, 15, 23, 34).

An `ExperimentSpec` is a tree of FROZEN dataclasses. Everything that could
influence a result -- hypothesis, dataset, universe, features, labels,
train/validation/test/OOS boundaries, metrics, costs, statistical plan,
acceptance criteria, promotion requirements, resource limits, seed -- lives in
it, so `preregistration_hash = SHA256(canonical_json(spec))` freezes all of it.
Time-varying facts (created_at, created_by, status) live in the registry
record, not in the spec, so the same specification always hashes the same.

Nothing in a spec is executable: model families are referenced by NAME and
resolved against the whitelist in `apex.research_lab.models`. A spec can never
name code to import or run.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any, Mapping

import pandas as pd

from apex.research_lab.common import (
    DecisionState, ExperimentType, ResearchRole, SpecError, canonical_json, hash_of,
)


def _freeze_mapping(m: Mapping[str, Any] | None) -> Mapping[str, Any]:
    return MappingProxyType(dict(sorted((m or {}).items())))


@dataclass(frozen=True)
class PeriodSpec:
    """Closed calendar interval [start, end] of ISO dates."""
    start: str
    end: str

    def __post_init__(self) -> None:
        s, e = pd.Timestamp(self.start), pd.Timestamp(self.end)
        if e < s:
            raise SpecError(f"period end {self.end} precedes start {self.start}")

    @property
    def start_ts(self) -> pd.Timestamp:
        return pd.Timestamp(self.start)

    @property
    def end_ts(self) -> pd.Timestamp:
        return pd.Timestamp(self.end)

    def overlaps(self, other: "PeriodSpec") -> bool:
        return self.start_ts <= other.end_ts and other.start_ts <= self.end_ts


@dataclass(frozen=True)
class DatasetSlice:
    research_role: ResearchRole
    period: PeriodSpec


@dataclass(frozen=True)
class DatasetDefinition:
    """Explicit dataset record (spec section 6)."""
    dataset_id: str
    asset_universe: tuple[str, ...]
    start_date: str
    end_date: str
    bar_frequency: str
    corporate_action_policy: str
    missing_data_policy: str
    feature_version: str
    label_version: str
    data_provider: str
    data_timestamp: str  # when the data snapshot was taken; nothing later than this may appear in it
    slices: tuple[DatasetSlice, ...] = ()
    universe_defined_at: str | None = None  # date the universe list was chosen (survivorship check)
    universe_point_in_time: bool = False  # True: the universe is reconstructed as-of each date

    def slice_for(self, role: ResearchRole) -> tuple[PeriodSpec, ...]:
        return tuple(s.period for s in self.slices if s.research_role == role)


@dataclass(frozen=True)
class FeatureSetSpec:
    """Feature snapshot (spec section 8)."""
    feature_set_version: str
    feature_names: tuple[str, ...]
    feature_parameters: Mapping[str, Any] = field(default_factory=dict)
    normalization_method: str = "TRAILING_ZSCORE"
    normalization_fit_scope: str = "TRAILING_CAUSAL"  # TRAILING_CAUSAL | TRAIN_ONLY | FULL_SAMPLE (FULL_SAMPLE is post-period => leakage)
    missing_value_method: str = "DROP_ROWS"
    lookback_windows: tuple[int, ...] = ()

    def __post_init__(self) -> None:
        object.__setattr__(self, "feature_parameters", _freeze_mapping(self.feature_parameters))


@dataclass(frozen=True)
class LabelSpec:
    label_version: str = "FWD_RETURN"
    horizon: int = 5


@dataclass(frozen=True)
class RegimeSpec:
    method: str = "threshold_regime"
    return_window: int = 20
    vol_window: int = 20
    qualifying_regimes: tuple[str, ...] = ("Bull / Low Vol",)  # empty tuple = no regime gate


@dataclass(frozen=True)
class SizingSpec:
    """Defaults reproduce APEX-V1's frozen sizing (research/prospective_v1_spec.md)."""
    target_annual_vol: float = 0.05
    max_leverage: float = 0.5
    min_confidence: float = 0.05


@dataclass(frozen=True)
class CostAssumptions:
    cost_bps: float = 5.0  # one-way, per unit of turnover (APEX-V1's 5 bps)
    sensitivity_bps: tuple[float, ...] = (0.0, 5.0, 10.0, 20.0)


@dataclass(frozen=True)
class ModelSpec:
    """A model configuration, by whitelisted family name (never code)."""
    family: str
    hyperparameters: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        object.__setattr__(self, "hyperparameters", _freeze_mapping(self.hyperparameters))

    def config_id(self) -> str:
        return hash_of({"family": self.family, "hyperparameters": self.hyperparameters})[:12]


@dataclass(frozen=True)
class ArmSpec:
    """One side of a comparison. `models` is a FINITE, explicitly listed search
    space (spec section 10): every entry is evaluated and recorded; selection
    happens on validation folds only, with deterministic tie-breaking by order."""
    name: str
    models: tuple[ModelSpec, ...]
    feature_set: FeatureSetSpec
    label: LabelSpec = field(default_factory=LabelSpec)
    regime: RegimeSpec = field(default_factory=RegimeSpec)
    sizing: SizingSpec = field(default_factory=SizingSpec)
    cost_bps: float = 5.0

    def __post_init__(self) -> None:
        if not self.models:
            raise SpecError(f"arm {self.name!r} lists no model configurations")


@dataclass(frozen=True)
class WalkForwardSpec:
    scheme: str = "EXPANDING"  # EXPANDING | ROLLING
    initial_train: int = 504  # observations
    validation: int = 126
    test: int = 63
    step: int = 63  # must be >= test so test windows never overlap
    embargo: int = 5  # observations purged between train->validation and validation->test
    rolling_train: int | None = None  # window length when scheme == ROLLING


@dataclass(frozen=True)
class StatisticalPlan:
    """The statistical methodology, chosen BEFORE seeing results (spec section 14/15)."""
    metric: str = "sharpe_ratio"
    bootstrap_n: int = 500
    bootstrap_block_size: int = 20
    bootstrap_ci: float = 0.90  # same level the existing research used
    permutation_n: int = 500
    permutation_min_shift: int = 20
    placebo_n: int = 200
    multiple_testing_method: str = "BONFERRONI"  # BONFERRONI | HOLM | NONE  (Bonferroni is what prior APEX research used)
    alpha: float = 0.05
    n_hypotheses: int = 1  # how many hypotheses THIS experiment tests (added to its family's count)
    experiment_family_id: str = "DEFAULT"


@dataclass(frozen=True)
class AcceptanceCriteria:
    """Preregistered thresholds (spec sections 23, 29). Sufficiency criteria
    decide INCONCLUSIVE; primary criteria must all pass for SUPPORTED;
    secondary criteria distinguish SUPPORTED from PARTIALLY_SUPPORTED."""
    min_folds: int = 3
    min_test_observations: int = 250
    min_trades: int = 20
    min_oos_observations: int = 60
    min_sharpe_improvement: float = 0.0  # challenger - baseline, walk-forward test, net of costs
    require_positive_net_return: bool = True
    max_corrected_p_value: float = 0.05
    max_drawdown_worsening: float = 0.05  # challenger max DD may exceed baseline's by at most this (absolute fraction)
    max_top_quarter_share: float = 0.60  # share of positive P&L from the single best calendar quarter
    require_positive_at_cost_bps: float = 10.0  # net return must stay positive at this cost level
    primary: tuple[str, ...] = ("sharpe_improvement", "net_return_positive", "corrected_p_value")
    secondary: tuple[str, ...] = ("drawdown_not_worse", "quarter_concentration", "cost_robust", "oos_not_negative")


@dataclass(frozen=True)
class PromotionRequirements:
    """Which gate checks are mandatory and the shadow-period minimums. Part of
    the preregistration, so thresholds cannot be invented after results exist."""
    required_checks: tuple[str, ...] = (
        "reproducible", "no_leakage", "valid_data", "oos_evaluation_complete", "minimum_observations",
        "robustness_complete", "cost_model_applied", "research_report_generated", "artifact_hash_verified",
        "decision_acceptable", "shadow_period_complete",
    )
    allowed_decisions: tuple[DecisionState, ...] = (DecisionState.SUPPORTED,)
    min_shadow_observations: int = 20


@dataclass(frozen=True)
class ResourceLimits:
    max_runtime_seconds: float = 600.0
    max_dataset_rows: int = 200_000
    max_candidate_count: int = 20
    max_parallel_jobs: int = 1
    max_memory_mb: int | None = None


@dataclass(frozen=True)
class ExperimentSpec:
    hypothesis: str
    description: str
    experiment_type: ExperimentType
    strategy_id: str
    parent_strategy_version: str
    candidate_model_version: str
    dataset: DatasetDefinition
    research_period: PeriodSpec
    validation_period: PeriodSpec
    oos_period: PeriodSpec | None
    prospective_period: PeriodSpec | None
    baseline: ArmSpec
    challenger: ArmSpec
    walk_forward: WalkForwardSpec = field(default_factory=WalkForwardSpec)
    objective_metrics: tuple[str, ...] = ("net_return", "sharpe_ratio", "max_drawdown", "trade_count")
    statistics: StatisticalPlan = field(default_factory=StatisticalPlan)
    acceptance: AcceptanceCriteria = field(default_factory=AcceptanceCriteria)
    promotion: PromotionRequirements = field(default_factory=PromotionRequirements)
    resources: ResourceLimits = field(default_factory=ResourceLimits)
    regime_definition: RegimeSpec = field(default_factory=RegimeSpec)
    config_version: str = "UNRECORDED"
    code_version: str = "UNKNOWN"
    random_seed: int = 0
    references: tuple[str, ...] = ()  # prior research this experiment builds on (never replaces)

    # ------------------------------------------------------------------ derived
    @property
    def asset_universe(self) -> tuple[str, ...]:
        return self.dataset.asset_universe

    @property
    def transaction_cost_assumptions(self) -> CostAssumptions:
        return CostAssumptions(cost_bps=self.baseline.cost_bps)

    def canonical(self) -> str:
        return canonical_json(self)

    def preregistration_hash(self) -> str:
        return hash_of(self)

    def candidate_count(self) -> int:
        return len(self.challenger.models) + len(self.baseline.models)


def spec_to_dict(spec: ExperimentSpec) -> dict:
    import json
    return json.loads(spec.canonical())


# ------------------------------------------------------------------ reconstruction from stored JSON
def _period(d: Mapping | None) -> PeriodSpec | None:
    return None if d is None else PeriodSpec(d["start"], d["end"])


def _required_period(d: Mapping) -> PeriodSpec:
    return PeriodSpec(d["start"], d["end"])


def _feature_set(d: Mapping) -> FeatureSetSpec:
    return FeatureSetSpec(
        feature_set_version=d["feature_set_version"], feature_names=tuple(d["feature_names"]), feature_parameters=d.get("feature_parameters") or {},
        normalization_method=d["normalization_method"], normalization_fit_scope=d["normalization_fit_scope"],
        missing_value_method=d["missing_value_method"], lookback_windows=tuple(d.get("lookback_windows") or ()),
    )


def _arm(d: Mapping) -> ArmSpec:
    return ArmSpec(
        name=d["name"], models=tuple(ModelSpec(m["family"], m.get("hyperparameters") or {}) for m in d["models"]),
        feature_set=_feature_set(d["feature_set"]), label=LabelSpec(**d["label"]), regime=RegimeSpec(
            method=d["regime"]["method"], return_window=d["regime"]["return_window"], vol_window=d["regime"]["vol_window"],
            qualifying_regimes=tuple(d["regime"]["qualifying_regimes"])),
        sizing=SizingSpec(**d["sizing"]), cost_bps=d["cost_bps"],
    )


def spec_from_dict(d: Mapping) -> ExperimentSpec:
    """Inverse of `spec_to_dict`; used to reload a stored preregistration. The
    round trip is verified by hash in the registry, so a lossy reload can never
    pass as the original."""
    ds = d["dataset"]
    dataset = DatasetDefinition(
        dataset_id=ds["dataset_id"], asset_universe=tuple(ds["asset_universe"]), start_date=ds["start_date"], end_date=ds["end_date"],
        bar_frequency=ds["bar_frequency"], corporate_action_policy=ds["corporate_action_policy"], missing_data_policy=ds["missing_data_policy"],
        feature_version=ds["feature_version"], label_version=ds["label_version"], data_provider=ds["data_provider"], data_timestamp=ds["data_timestamp"],
        slices=tuple(DatasetSlice(ResearchRole(s["research_role"]), PeriodSpec(s["period"]["start"], s["period"]["end"])) for s in ds["slices"]),
        universe_defined_at=ds.get("universe_defined_at"), universe_point_in_time=ds.get("universe_point_in_time", False),
    )
    st = d["statistics"]
    acc = dict(d["acceptance"])
    acc["primary"], acc["secondary"] = tuple(acc["primary"]), tuple(acc["secondary"])
    prom = dict(d["promotion"])
    prom["required_checks"] = tuple(prom["required_checks"])
    prom["allowed_decisions"] = tuple(DecisionState(x) for x in prom["allowed_decisions"])
    rd = d["regime_definition"]
    wf = d["walk_forward"]
    return ExperimentSpec(
        hypothesis=d["hypothesis"], description=d["description"], experiment_type=ExperimentType(d["experiment_type"]), strategy_id=d["strategy_id"],
        parent_strategy_version=d["parent_strategy_version"], candidate_model_version=d["candidate_model_version"], dataset=dataset,
        research_period=_required_period(d["research_period"]), validation_period=_required_period(d["validation_period"]), oos_period=_period(d.get("oos_period")),
        prospective_period=_period(d.get("prospective_period")), baseline=_arm(d["baseline"]), challenger=_arm(d["challenger"]),
        walk_forward=WalkForwardSpec(**wf), objective_metrics=tuple(d["objective_metrics"]),
        statistics=StatisticalPlan(**st), acceptance=AcceptanceCriteria(**acc), promotion=PromotionRequirements(**prom),
        resources=ResourceLimits(**d["resources"]),
        regime_definition=RegimeSpec(rd["method"], rd["return_window"], rd["vol_window"], tuple(rd["qualifying_regimes"])),
        config_version=d["config_version"], code_version=d["code_version"], random_seed=d["random_seed"], references=tuple(d.get("references") or ()),
    )


# ------------------------------------------------------------------ one-change-at-a-time validation
_ALLOWED_DIFFERENCES: dict[ExperimentType, set[str]] = {
    ExperimentType.FEATURE_TEST: {"feature_set"},
    ExperimentType.MODEL_TEST: {"models"},
    ExperimentType.LABEL_TEST: {"label"},
    ExperimentType.REGIME_TEST: {"regime"},
    ExperimentType.COST_SENSITIVITY: {"cost_bps"},
    ExperimentType.ROBUSTNESS_TEST: set(),  # same configuration; the point is the robustness battery
    ExperimentType.ASSET_EXTENSION: set(),  # same configuration on a different universe
    ExperimentType.EXECUTION_TEST: {"cost_bps", "sizing"},
    ExperimentType.OPTIONS_RESEARCH: {"models", "feature_set", "label", "regime", "sizing", "cost_bps"},
    ExperimentType.DRIFT_ANALYSIS: set(),
}


def differing_components(a: ArmSpec, b: ArmSpec) -> set[str]:
    out = set()
    if canonical_json(a.models) != canonical_json(b.models):
        out.add("models")
    for name in ("feature_set", "label", "regime", "sizing", "cost_bps"):
        if canonical_json(getattr(a, name)) != canonical_json(getattr(b, name)):
            out.add(name)
    return out


def validate_spec(spec: ExperimentSpec) -> list[str]:
    """Returns human-readable problems; registration refuses a spec with any.
    Structural validity only -- leakage of actual data is checked at run time."""
    problems: list[str] = []
    if not spec.hypothesis.strip():
        problems.append("hypothesis is empty")
    if not spec.candidate_model_version.strip():
        problems.append("candidate_model_version is empty")
    if not spec.dataset.asset_universe:
        problems.append("asset_universe is empty")
    if spec.statistics.multiple_testing_method not in ("BONFERRONI", "HOLM", "NONE"):
        problems.append(f"unknown multiple_testing_method {spec.statistics.multiple_testing_method!r}")
    if not (0 < spec.statistics.alpha < 1):
        problems.append("alpha must be in (0, 1)")
    if spec.statistics.n_hypotheses < 1:
        problems.append("n_hypotheses must be >= 1")
    wf = spec.walk_forward
    if wf.step < wf.test:
        problems.append("walk_forward.step must be >= test length (test windows may not overlap)")
    if wf.scheme not in ("EXPANDING", "ROLLING") or (wf.scheme == "ROLLING" and not wf.rolling_train):
        problems.append("walk_forward.scheme must be EXPANDING or ROLLING (ROLLING needs rolling_train)")
    if spec.candidate_count() > spec.resources.max_candidate_count:
        problems.append(f"{spec.candidate_count()} model configurations exceed resources.max_candidate_count={spec.resources.max_candidate_count}")
    from apex.research_lab.models import KNOWN_FAMILIES
    for arm in (spec.baseline, spec.challenger):
        for m in arm.models:
            if m.family not in KNOWN_FAMILIES:
                problems.append(f"{arm.name}: model family {m.family!r} is not a whitelisted APEX family")
    if spec.experiment_type != ExperimentType.DRIFT_ANALYSIS:
        diff = differing_components(spec.baseline, spec.challenger)
        allowed = _ALLOWED_DIFFERENCES[spec.experiment_type]
        extra = diff - allowed
        if extra:
            problems.append(f"{spec.experiment_type.value} may only vary {sorted(allowed) or 'nothing'} between baseline and challenger; also differs in {sorted(extra)}")
        if spec.experiment_type not in (ExperimentType.ROBUSTNESS_TEST, ExperimentType.ASSET_EXTENSION) and not diff:
            problems.append("baseline and challenger are identical; there is nothing to test")
    roles = {s.research_role for s in spec.dataset.slices}
    if spec.dataset.slices and not {ResearchRole.TRAINING, ResearchRole.VALIDATION} <= roles:
        problems.append("dataset slices must include TRAINING and VALIDATION roles")
    return problems
