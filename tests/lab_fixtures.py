"""Deterministic synthetic research fixtures for Phase 8 tests: a fake data source
(same interface as apex.data.providers.base.DataProvider), spec builders and a
ready-to-use governance context. No network, no wall-clock dependence."""

import numpy as np
import pandas as pd

from apex.research_lab.common import ExperimentType, ResearchRole
from apex.ops.repo_state import clean_state
from apex.research_lab.context import GovernanceContext
from apex.research_lab.features import V1_FEATURE_SET
from apex.research_lab.spec import (
    AcceptanceCriteria, ArmSpec, DatasetDefinition, DatasetSlice, ExperimentSpec, ModelSpec, PeriodSpec, PromotionRequirements,
    ResourceLimits, StatisticalPlan, WalkForwardSpec,
)

CODE_VERSION = "test-code-v1"
FIXED_NOW = pd.Timestamp("2024-01-02 22:00:00", tz="UTC")


def make_ohlcv(n: int, seed: int, drift: float = 0.0004, vol: float = 0.01, ar: float = 0.10, start="2018-01-01", start_price=100.0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    eps = rng.normal(0, vol, n)
    r = np.zeros(n)
    for i in range(n):  # mild autocorrelation so momentum-type models have something to fit
        r[i] = drift + (ar * r[i - 1] if i else 0) + eps[i]
    close = start_price * np.exp(np.cumsum(r))
    open_ = np.roll(close, 1)
    open_[0] = start_price
    rng2 = np.random.default_rng(seed + 1000)
    high = np.maximum(open_, close) * (1 + rng2.uniform(0, 0.004, n))
    low = np.minimum(open_, close) * (1 - rng2.uniform(0, 0.004, n))
    volume = rng2.integers(1_000_000, 5_000_000, n)
    return pd.DataFrame({"open": open_, "high": high, "low": low, "close": close, "volume": volume}, index=pd.bdate_range(start, periods=n))


class FakeSource:
    """DataProvider-shaped: get_ohlcv(ticker, start, end, interval)."""

    def __init__(self, frames: dict[str, pd.DataFrame]) -> None:
        self.frames = frames
        self.calls = 0

    def get_ohlcv(self, ticker, start, end, interval="1d"):
        self.calls += 1
        f = self.frames[ticker]
        return f[(f.index >= pd.Timestamp(start)) & (f.index <= pd.Timestamp(end) + pd.Timedelta(hours=23, minutes=59))].copy()


UNIVERSE = ("AAA", "BBB")
RESEARCH = PeriodSpec("2018-01-01", "2021-06-30")
VALIDATION = PeriodSpec("2021-07-01", "2022-06-30")
OOS = PeriodSpec("2022-07-01", "2023-06-30")
N_ROWS = 1440  # business days from 2018-01-01 (~ through 2023-08)


def make_source(universe=UNIVERSE, n=N_ROWS, **kw) -> FakeSource:
    return FakeSource({t: make_ohlcv(n, seed=10 + i, **kw) for i, t in enumerate(universe)})


def dataset_definition(universe=UNIVERSE, dataset_id="DS-TEST-1", **over) -> DatasetDefinition:
    base = dict(
        dataset_id=dataset_id, asset_universe=tuple(universe), start_date="2018-01-01", end_date="2023-06-30", bar_frequency="1d", corporate_action_policy="ADJUSTED_CLOSE",
        missing_data_policy="DROP_ROWS", feature_version="V1-CLOSE-ONLY", label_version="FWD_RETURN", data_provider="synthetic", data_timestamp="2023-12-31T00:00:00+00:00",
        slices=(DatasetSlice(ResearchRole.TRAINING, RESEARCH), DatasetSlice(ResearchRole.VALIDATION, VALIDATION), DatasetSlice(ResearchRole.OOS, OOS)),
        universe_defined_at="2017-12-31",
    )
    base.update(over)
    return DatasetDefinition(**base)


def arm(name="baseline", models=None, feature_set=V1_FEATURE_SET, **kw) -> ArmSpec:
    return ArmSpec(name=name, models=tuple(models or (ModelSpec("APEX_ENSEMBLE", {"momentum_lookback": 20, "mean_reversion_window": 20, "horizon": 5}),)), feature_set=feature_set, **kw)


def challenger_models():
    return (ModelSpec("MOMENTUM", {"lookback": 10, "horizon": 5}), ModelSpec("MOMENTUM", {"lookback": 20, "horizon": 5}), ModelSpec("MOMENTUM", {"lookback": 40, "horizon": 5}))


def make_spec(**over) -> ExperimentSpec:
    base = dict(
        hypothesis="A momentum-only model with a small lookback grid improves net Sharpe over the frozen V1 ensemble.", description="synthetic MODEL_TEST",
        experiment_type=ExperimentType.MODEL_TEST, strategy_id="APEX-V1", parent_strategy_version="APEX-V1", candidate_model_version="cand-momentum-1",
        dataset=dataset_definition(), research_period=RESEARCH, validation_period=VALIDATION, oos_period=OOS, prospective_period=None,
        baseline=arm("baseline"), challenger=arm("challenger", challenger_models()),
        walk_forward=WalkForwardSpec(initial_train=504, validation=126, test=63, step=63, embargo=5),
        statistics=StatisticalPlan(bootstrap_n=100, permutation_n=100, placebo_n=50, experiment_family_id="FAM-TEST"),
        acceptance=AcceptanceCriteria(min_test_observations=200, min_trades=5, min_oos_observations=50),
        promotion=PromotionRequirements(min_shadow_observations=3),
        resources=ResourceLimits(max_runtime_seconds=300, max_candidate_count=10), config_version="cfg-1", code_version=CODE_VERSION, random_seed=7,
        references=("research/2021_2024_oos_validation_report.md",),
    )
    base.update(over)
    return ExperimentSpec(**base)


class Clock:
    """Deterministic, strictly increasing clock."""

    def __init__(self, start=FIXED_NOW):
        self.t = start

    def __call__(self):
        self.t = self.t + pd.Timedelta(seconds=1)
        return self.t


def make_ctx(tmp_path, clock=None) -> GovernanceContext:
    return GovernanceContext.open(tmp_path / "lab", clock or Clock(), repo_state_provider=lambda: clean_state(CODE_VERSION))


# ---------------------------------------------------------------- a scenario whose preregistered criteria are met (strongly trending data)
def supported_spec(**over) -> ExperimentSpec:
    from apex.research_lab.spec import AcceptanceCriteria, RegimeSpec, SizingSpec
    nog, sz = RegimeSpec(qualifying_regimes=()), SizingSpec(0.10, 1.0, 0.05)
    base = arm("baseline", (ModelSpec("MEAN_REVERSION", {"window": 20, "horizon": 5}),), regime=nog, sizing=sz)
    chal = arm("challenger", (ModelSpec("MOMENTUM", {"lookback": 5, "horizon": 5}), ModelSpec("MOMENTUM", {"lookback": 10, "horizon": 5})), regime=nog, sizing=sz)
    kw = dict(baseline=base, challenger=chal, regime_definition=nog, candidate_model_version="cand-supported-1",
              acceptance=AcceptanceCriteria(min_test_observations=200, min_trades=5, min_oos_observations=50, max_top_quarter_share=0.9))
    kw.update(over)
    return make_spec(**kw)


def trending_source(universe=UNIVERSE) -> FakeSource:
    return make_source(universe, ar=0.35, drift=0.0004)


def setup_lab(tmp_path, clock=None, register_v1=True):
    """Governance context + V1 baseline feature set registered as ACTIVE (it was active before this registry existed)."""
    ctx = make_ctx(tmp_path, clock)
    if register_v1:
        ctx.features.register(V1_FEATURE_SET, active_baseline=True)
    return ctx


def run_experiment(ctx, spec, source, code_version=CODE_VERSION, created_by="tester"):
    from apex.research_lab.runner import ResearchRunner
    exp = ctx.experiments.preregister(spec, created_by)
    runner = ResearchRunner(ctx, source, code_version)
    return exp, runner, runner.run(exp.experiment_id)


def bootstrap_v1(ctx, approver="nehemiah"):
    """Registers APEX-V1 as the first FROZEN_ACTIVE version (its 'artifact' is its stored frozen configuration)."""
    from apex.research_lab.promotion import bootstrap_baseline
    ctx.datasets.register(dataset_definition())
    cfg = {"family": "APEX_ENSEMBLE", "momentum_lookback": 20, "mean_reversion_window": 20, "horizon": 5, "qualifying_regimes": ["Bull / Low Vol"],
           "sizing": {"target_annual_vol": 0.05, "max_leverage": 0.5, "min_confidence": 0.05}, "cost_bps": 5.0}
    return bootstrap_baseline(ctx, "APEX-V1", "APEX-V1", "v1-model", V1_FEATURE_SET.feature_set_version, "DS-TEST-1", "cfg-1", cfg, approver, "initial frozen production strategy")
