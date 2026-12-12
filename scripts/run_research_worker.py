"""Research worker process (Phase 8). Runs in its OWN process, never inside the paper engine.

    .venv-mac/bin/python scripts/run_research_worker.py --root research_lab_data [--max-tasks 3] [--force]

Processes queued research tasks whose trigger type has a human-registered playbook entry
(`PLAYBOOK_MODULE`, default: none -- with no playbook every task is REJECTED and nothing runs).
It honours the research schedule (never during market hours unless --force) and the
resource limits preregistered in each experiment. It can preregister and run experiments;
it CANNOT approve, activate or roll back anything -- those are explicit human calls to
apex.research_lab.promotion.approve / rollback.
"""

import argparse
import importlib
import sys
from pathlib import Path

APEX_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(APEX_ROOT))

import pandas as pd

from apex.data.providers.yfinance_provider import YFinanceProvider
from apex.research_lab.common import get_code_version
from apex.research_lab.context import GovernanceContext
from apex.research_lab.runner import ResearchRunner
from apex.research_lab.scheduler import ResearchScheduleConfig, should_run_research
from apex.research_lab.triggers import ResearchPlaybook, ResearchQueue
from apex.research_lab.worker import ResearchWorker


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True, help="research/governance directory (see apex.research_lab.context)")
    ap.add_argument("--max-tasks", type=int, default=1)
    ap.add_argument("--force", action="store_true", help="ignore the market-hours schedule (explicit operator override)")
    ap.add_argument("--playbook-module", default=None, help="python module exposing build_playbook() -> ResearchPlaybook")
    args = ap.parse_args()

    ctx = GovernanceContext.open(Path(args.root))
    queue = ResearchQueue(ctx.root / "research_queue.jsonl", ctx.clock)
    queued = sum(1 for t in queue.all() if t.status.value == "QUEUED")
    decision = should_run_research(pd.Timestamp.now(tz="UTC"), ResearchScheduleConfig(), None, new_observations=0, pending_drift_events=0, queued_tasks=queued)
    if not decision.run and not args.force:
        print(f"not running: {decision.reason}")
        return 0
    playbook = importlib.import_module(args.playbook_module).build_playbook() if args.playbook_module else ResearchPlaybook()
    worker = ResearchWorker(ResearchRunner(ctx, YFinanceProvider(), get_code_version(APEX_ROOT)), queue, playbook)
    for _ in range(args.max_tasks):
        res = worker.process_next()
        if res is None:
            break
        print(f"{res.task_id}: {res.note}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
