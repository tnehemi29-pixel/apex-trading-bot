"""Operational command line (Phase 9, section 33). The repository has no packaging config, so the entry points are the scripts
    scripts/apex_paper.py       apex-paper       start | status | stop | recover | pause | resume
    scripts/apex_research.py    apex-research    worker | status | queue | run
    scripts/apex_governance.py  apex-governance  active | history | validate | register-baseline | configs
    scripts/apex_diagnose.py    apex-diagnose
all delegating to `main()` here. Root directory: --root, else $APEX_HOME, else ./apex_home. Nothing here ever prints a secret.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Callable, Sequence

from apex.ops.context import OpsContext
from apex.ops.diagnostics import render_diagnostics_text, run_diagnostics
from apex.ops.manifest_check import ManifestVerificationError, verify_active_manifest
from apex.ops.runtime import PaperRuntime, RuntimeConfig
from apex.ops.session import SessionError, read_current_pointer
from apex.ops.status import STRATEGY_ID, build_system_status, render_status_text
from apex.research_lab.common import to_plain

EXIT_OK, EXIT_FAIL, EXIT_USAGE = 0, 1, 2


def _root(args) -> Path:
    return Path(args.root or os.environ.get("APEX_HOME") or "apex_home")


def _emit(out: Callable[[str], None], obj, as_json: bool, text: str) -> None:
    out(json.dumps(to_plain(obj), indent=2) if as_json else text)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="apex", description="APEX operations (paper trading and research only; no live brokerage).")
    p.add_argument("--root", help="APEX home directory (default $APEX_HOME or ./apex_home)")
    p.add_argument("--json", action="store_true", help="machine-readable output")
    sub = p.add_subparsers(dest="group", required=True)

    paper = sub.add_parser("paper").add_subparsers(dest="cmd", required=True)
    s = paper.add_parser("start"); s.add_argument("--session-id"); s.add_argument("--cash", type=float, default=100_000.0); s.add_argument("--dry-run", action="store_true", help="verify the manifest and configuration only")
    paper.add_parser("status")
    for name in ("stop", "pause", "resume"):
        x = paper.add_parser(name); x.add_argument("--actor", required=True); x.add_argument("--reason", required=True)
    paper.add_parser("recover")

    research = sub.add_parser("research").add_subparsers(dest="cmd", required=True)
    w = research.add_parser("worker"); w.add_argument("--steps", type=int, default=1); w.add_argument("--playbook-module")
    research.add_parser("status")
    q = research.add_parser("queue"); q.add_argument("--list", action="store_true")
    r = research.add_parser("run"); r.add_argument("experiment_id"); r.add_argument("--playbook-module")

    gov = sub.add_parser("governance").add_subparsers(dest="cmd", required=True)
    gov.add_parser("active"); gov.add_parser("history"); gov.add_parser("validate"); gov.add_parser("configs")
    rb = gov.add_parser("register-baseline"); rb.add_argument("--approver", required=True); rb.add_argument("--reason", default="explicit registration of the frozen APEX-V1 baseline")

    sub.add_parser("diagnose")
    from apex.ops import cli_run
    cli_run.add_parsers(paper, research, gov)
    return p


def main(argv: Sequence[str] | None = None, ops: OpsContext | None = None, out: Callable[[str], None] = print, source=None, components: dict | None = None) -> int:
    args = build_parser().parse_args(list(argv) if argv is not None else None)
    ops = ops or OpsContext.open(_root(args))
    try:
        return _dispatch(args, ops, out, source, components)
    except ManifestVerificationError as exc:
        out(f"REFUSED: {exc}")
        return EXIT_FAIL
    except SessionError as exc:
        out(f"REFUSED: {exc}")
        return EXIT_FAIL


def main_for_group(group: str, argv: Sequence[str], **kw) -> int:
    """Used by the per-group scripts: `--root DIR` and `--json` may appear anywhere after the script name."""
    glob: list[str] = []
    rest: list[str] = []
    it = iter(argv)
    for a in it:
        if a == "--root":
            glob += [a, next(it, "")]
        elif a == "--json":
            glob.append(a)
        else:
            rest.append(a)
    return main([*glob, group, *rest], **kw)


def _dispatch(args, ops: OpsContext, out, source, components: dict | None = None) -> int:
    g, c = args.group, getattr(args, "cmd", None)
    from apex.ops import cli_run
    if g == "paper" and c in ("run", "startup-check", "soak", "evidence", "preflight", "deploy", "prospective-status", "report", "validate", "incident", "correct"):
        return cli_run.handle_paper(args, ops, out, components)
    if g == "research" and c == "options-status":
        return cli_run.handle_research(args, ops, out)
    if g == "governance" and c in ("release-check", "release-verify"):
        return cli_run.handle_governance(args, ops, out, _root(args))
    if g == "diagnose":
        d = run_diagnostics(ops)
        _emit(out, d, args.json, render_diagnostics_text(d))
        return EXIT_OK if d["overall"] != "FAIL" else EXIT_FAIL
    if g == "paper":
        if c == "status":
            st = build_system_status(ops)
            _emit(out, st, args.json, render_status_text(st))
            return EXIT_OK
        if c == "start":
            if args.dry_run:
                res = verify_active_manifest(ops, STRATEGY_ID)
                out("DRY RUN: manifest " + ("VALID" if res.ok else "INVALID: " + "; ".join(res.failures)))
                return EXIT_OK if res.ok else EXIT_FAIL
            rt = PaperRuntime(ops, RuntimeConfig(initial_cash=args.cash))
            m = rt.start(args.session_id)
            out(f"started {m.session_id} ({m.strategy_version} / {m.model_version}); state {rt.state.value}")
            return EXIT_OK
        if c == "recover":
            rt = PaperRuntime(ops, RuntimeConfig())
            r = rt.recover()
            out(f"recovered: {r['status']} (replayed {len(r['replayed'])} cycle(s))")
            return EXIT_OK if r["status"] == "RUNNING" else EXIT_FAIL
        if c in ("stop", "pause", "resume"):
            rt = PaperRuntime(ops, RuntimeConfig())
            rt.recover() if c != "stop" else None
            if c == "stop":
                if rt.engine is None:
                    ptr = read_current_pointer(ops.paper_dir)
                    if ptr is None:
                        out("no session")
                        return EXIT_FAIL
                    try:
                        rt.recover()
                    except (ManifestVerificationError, SessionError):
                        pass  # a session that cannot be recovered can still be closed: state is persisted
                rt.stop(args.actor, args.reason)
            elif c == "pause":
                rt.pause(args.actor, args.reason)
            else:
                rt.resume(args.actor, args.reason)
            out(f"{c}: session {rt.session.session_id if rt.session else None} -> {rt.state.value}")
            return EXIT_OK
    if g == "governance":
        gov = ops.gov
        if c == "active":
            res = verify_active_manifest(ops, STRATEGY_ID)
            active = res.manifest
            _emit(out, {"status": "VALID" if res.ok else "INVALID", "manifest": active, "failures": res.failures}, args.json,
                  f"active: {active.strategy_version} / {active.model_version} (manifest {res.record.manifest_hash[:12] if res.record else '?'}, {'VALID' if res.ok else 'INVALID'})"
                  if active else "no active manifest")
            return EXIT_OK if res.ok else EXIT_FAIL
        if c == "history":
            history = [{"seq": h.seq, "kind": h.kind, "model_version": h.manifest.model_version, "strategy_version": h.manifest.strategy_version, "activated_at": h.manifest.activated_at,
                        "approver": h.approval.get("approver_name") or h.approval.get("approver"), "previous_active_hash": h.approval.get("previous_active_hash"),
                        "new_active_hash": h.approval.get("new_active_hash")} for h in gov.manifests.history(STRATEGY_ID)]
            _emit(out, history, args.json, "\n".join(f"{h['seq']}: {h['kind']:<9} {h['model_version']} by {h['approver']} @ {h['activated_at']}" for h in history) or "no activations")
            return EXIT_OK
        if c == "validate":
            res = verify_active_manifest(ops, STRATEGY_ID)
            out(("VALID" if res.ok else "INVALID") + "".join(f"\n  - {f}" for f in res.failures))
            return EXIT_OK if res.ok else EXIT_FAIL
        if c == "configs":
            cfgs = [{"config_version": v.config_version, "config_hash": v.config_hash, "parent": v.parent_version} for v in ops.configs.all()]
            _emit(out, cfgs, args.json, "\n".join(f"{x['config_version']}  {str(x['config_hash'])[:12]}" for x in cfgs) or "no configurations")
            return EXIT_OK
        if c == "register-baseline":
            from apex.ops.v1_baseline import register_v1_baseline
            reg = register_v1_baseline(gov, ops.configs, args.approver, args.reason)
            out(("already registered" if reg.already_registered else "registered") + f": APEX-V1 FROZEN_ACTIVE (artifact {reg.artifact_hash[:12]}, config {reg.config.config_version})")
            return EXIT_OK
    if g == "research":
        return _research(args, ops, out, source)
    return EXIT_USAGE


def _research(args, ops: OpsContext, out, source) -> int:
    from apex.ops.research_ops import ResearchWorkerService
    from apex.ops.worker_view import worker_summary
    from apex.research_lab.common import get_code_version
    from apex.research_lab.runner import ResearchRunner
    from apex.research_lab.triggers import ResearchPlaybook, ResearchQueue

    c = args.cmd
    queue = ResearchQueue(ops.gov.root / "research_queue.jsonl", ops.clock)
    if c == "status":
        w = worker_summary(ops)
        _emit(out, w, args.json, f"worker {w['worker_id']}: {w['status']} (heartbeat {w['last_heartbeat']}, task {w['current_task']}, stage {w['current_stage']})")
        return EXIT_OK
    if c == "queue":
        rows = [{"task_id": t.task_id, "trigger": t.trigger_type, "priority": t.priority, "status": t.status.value, "experiment_id": t.experiment_id} for t in queue.all()]
        _emit(out, rows, args.json, "\n".join(f"{r['task_id']} {r['trigger']:<24} p{r['priority']} {r['status']:<9} {r['experiment_id']}" for r in rows) or "queue empty")
        return EXIT_OK
    import importlib
    playbook = importlib.import_module(args.playbook_module).build_playbook() if getattr(args, "playbook_module", None) else ResearchPlaybook()
    if source is None:
        from apex.data.providers.yfinance_provider import YFinanceProvider
        source = YFinanceProvider()
    runner = ResearchRunner(ops.gov, source, get_code_version())
    if c == "run":
        res = runner.run(args.experiment_id)
        out(f"{res.experiment_id}: {res.status.value} decision={res.decision.value if res.decision else None}")
        return EXIT_OK if res.status.value in ("COMPLETED",) else EXIT_FAIL
    if c == "worker":
        svc = ResearchWorkerService(ops, runner, queue, playbook)
        decisions = svc.start()
        for d in decisions:
            out(f"recovery {d.task_id}: {d.decision} ({d.detail})")
        for _ in range(args.steps):
            r = svc.step()
            if r is None:
                break
            out(f"step: {r}")
        svc.shutdown("cli run finished")
        return EXIT_OK
    return EXIT_USAGE


if __name__ == "__main__":
    sys.exit(main())
