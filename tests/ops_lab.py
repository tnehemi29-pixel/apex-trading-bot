"""Phase 9 research fixtures: an OpsContext whose governance lab has the real V1 baseline registered (Phase 9 bootstrap), plus helpers that
run the strongly-trending synthetic experiment (Phase 8 fixtures) against it and register the configuration a promotion would need."""

import copy

from apex.ops.research_ops import PromotionWorkflow, ResearchWorkerService
from apex.research_lab.runner import ResearchRunner
from apex.research_lab.triggers import ResearchPlaybook, ResearchQueue
from apex.research_lab.common import TriggerType
from tests.lab_fixtures import CODE_VERSION, supported_spec, trending_source
from tests.ops_fixtures import make_ops, register_baseline


def ops_with_baseline(tmp_path, **kw):
    ops = make_ops(tmp_path, **kw)
    reg = register_baseline(ops)
    return ops, reg


def register_v2_config(ops, config_version="cfg-1", strategy_version="APEX-V2"):
    """The configuration a promoted candidate runs under: same sections as V1 except an acknowledged strategy section (an approved new strategy)."""
    parent = ops.configs.get("CFG-V1-BASELINE")
    sections = copy.deepcopy({k: dict(v) for k, v in parent.sections.items()})
    sections["strategy"] = {**sections["strategy"], "strategy_version": strategy_version}
    return ops.configs.register(config_version, sections, "candidate configuration", parent_version="CFG-V1-BASELINE", acknowledge_strategy_change=True)


def make_runner(ops, source=None, code_version=CODE_VERSION):
    return ResearchRunner(ops.gov, source or trending_source(), code_version)


def make_service(ops, source=None, spec_factory=supported_spec, worker_id="research-worker-1", runner=None):
    runner = runner or make_runner(ops, source)
    queue = ResearchQueue(ops.gov.root / "research_queue.jsonl", ops.clock)
    pb = ResearchPlaybook()
    pb.register(TriggerType.PERFORMANCE_DRIFT, lambda task: spec_factory())
    return ResearchWorkerService(ops, runner, queue, pb, worker_id), queue, runner


def run_supported(ops, source=None):
    exp = ops.gov.experiments.preregister(supported_spec(), "tester")
    runner = make_runner(ops, source)
    out = runner.run(exp.experiment_id)
    return exp, runner, out


def to_promotion_pending(ops):
    """Supported experiment -> reproducibility -> SHADOW -> observations -> gate -> PROMOTION_PENDING."""
    from apex.research_lab.reproducibility import check_reproducibility
    from tests.lab_flow import feed_shadow
    source = trending_source()
    exp, runner, out = run_supported(ops, source)
    assert check_reproducibility(runner, exp.experiment_id).verdict == "REPRODUCIBLE"
    wf = PromotionWorkflow(ops)
    wf.register_shadow(exp.spec.candidate_model_version, "nehemiah")
    feed_shadow(ops.gov, exp, runner, source, n=4, active_model="apex-v1-ensemble")
    wf.request_promotion(exp.spec.candidate_model_version, "gate-bot")
    register_v2_config(ops)
    return exp, runner, wf

