"""Research worker: one loop iteration turns queued tasks into preregistered experiments and runs
them. Designed to run in ITS OWN PROCESS (scripts/run_research_worker.py), never inside the
paper engine. It can preregister and run experiments; it cannot approve, activate or roll back
anything (those live in apex.research_lab.promotion and require a named human).
"""

from __future__ import annotations

from dataclasses import dataclass

from apex.research_lab.common import ExperimentStatus, SpecError
from apex.research_lab.runner import ResearchRunner, RunOutcome
from apex.research_lab.triggers import ResearchPlaybook, ResearchQueue

WORKER_ACTOR = "research_worker"


@dataclass
class WorkerResult:
    task_id: str
    outcome: RunOutcome | None
    note: str


class ResearchWorker:
    def __init__(self, runner: ResearchRunner, queue: ResearchQueue, playbook: ResearchPlaybook, max_attempts: int = 3) -> None:
        self.runner, self.queue, self.playbook, self.max_attempts = runner, queue, playbook, max_attempts

    def process_next(self) -> WorkerResult | None:
        self.queue.recover_interrupted(self.max_attempts)
        exp_limit = 1
        task = self.queue.claim_next(max_parallel=exp_limit)
        if task is None:
            return None
        try:
            if task.experiment_id is None:
                spec = self.playbook.spec_for(task)
                if spec is None:
                    self.queue.reject(task.task_id, "no human-approved playbook entry for this trigger; nothing was run")
                    return WorkerResult(task.task_id, None, "REJECTED: no playbook")
                exp = self.runner.ctx.experiments.preregister(spec, WORKER_ACTOR)
                self.queue.link_experiment(task.task_id, exp.experiment_id)
                experiment_id = exp.experiment_id
            else:
                experiment_id = task.experiment_id
            outcome = self.runner.run(experiment_id)
        except SpecError as exc:
            self.queue.reject(task.task_id, f"invalid specification: {exc}")
            return WorkerResult(task.task_id, None, f"REJECTED: {exc}")
        except Exception as exc:  # e.g. a tampered preregistration: recorded, never propagated into other tasks
            self.queue.fail(task.task_id, f"{type(exc).__name__}: {exc}")
            return WorkerResult(task.task_id, None, f"FAILED: {exc}")
        if outcome.status == ExperimentStatus.FAILED:
            self.queue.fail(task.task_id, (outcome.failure or {}).get("message", "experiment failed"))
        else:
            self.queue.complete(task.task_id, f"experiment {outcome.experiment_id} {outcome.status.value} decision={outcome.decision.value if outcome.decision else None}")
        return WorkerResult(task.task_id, outcome, outcome.status.value)
