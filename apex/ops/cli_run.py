"""Phase 10 commands, mounted by `apex.ops.cli`:

    apex-paper run [--simulated] [--sessions N] [--dry-run]     THE official launch of the paper system
    apex-paper startup-check [--simulated]                       the twelve-check safety gate only
    apex-paper soak --sessions N [--restart-every K]             deterministic simulated soak run + full reconciliation
    apex-paper evidence SESSION_ID                               verify a session's evidence package
    apex-research options-status                                 OPTIONS_RESEARCH availability
    apex-governance release-check [--sessions N] [--run-tests]   the release-candidate gates -> READY_FOR_CONTINUOUS_PAPER | RELEASE_BLOCKED
    apex-governance release-verify VERSION                       re-verify a saved release candidate

`run` without --simulated uses the real (yfinance) data providers and the real clock; with --simulated it uses the labeled synthetic market, offline. Neither
path has any broker object: the paper system cannot place an order anywhere except inside its own simulator.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any, Callable

import pandas as pd

from apex.ops import release as REL
from apex.intraday.bar import BarInterval
from apex.ops.evidence import evidence_dir, verify_package
from apex.ops.feed import LIVE_RECEIVE_TOLERANCE_SECONDS, ProviderSource, ValidatedFeed
from apex.ops.harness import SoakHarness, make_system
from apex.ops.options_research import options_research_availability
from apex.ops.signals import FrozenV1SignalSource, load_frozen_definition
from apex.ops.simulation import SyntheticMarket
from apex.ops.system import PaperSystem, RunReport, SystemConfig, regular_session_plan
from apex.ops.timeutil import session_bounds
from apex.research_lab.common import IntegrityError, to_plain

EXIT_OK, EXIT_FAIL = 0, 1


def add_parsers(paper, research, gov) -> None:
    r = paper.add_parser("run", help="validate, start and run the paper system (the official entry point)")
    r.add_argument("--simulated", action="store_true", help="use the labeled synthetic market instead of live data providers")
    r.add_argument("--sessions", type=int, default=1, help="number of trading sessions to run then exit")
    r.add_argument("--seed", type=int, default=20260919)
    r.add_argument("--dry-run", action="store_true", help="run the startup safety gate only")
    r.add_argument("--cash", type=float, default=100_000.0)
    r.add_argument("--resume-halt", nargs=2, metavar=("ACTOR", "REASON"), help="explicitly clear a persisted risk halt at session start (audited)")
    s = paper.add_parser("startup-check"); s.add_argument("--simulated", action="store_true"); s.add_argument("--seed", type=int, default=20260919)
    k = paper.add_parser("soak"); k.add_argument("--sessions", type=int, default=20); k.add_argument("--restart-every", type=int); k.add_argument("--seed", type=int, default=20260919)
    e = paper.add_parser("evidence"); e.add_argument("session_id")
    research.add_parser("options-status")
    rc = gov.add_parser("release-check"); rc.add_argument("--sessions", type=int, default=12); rc.add_argument("--run-tests", action="store_true"); rc.add_argument("--version")
    rv = gov.add_parser("release-verify"); rv.add_argument("version")
    # ---- Phase 11: prospective deployment
    pf = paper.add_parser("preflight", help="the deployment preflight (recorded immutably)"); pf.add_argument("--release", required=True); pf.add_argument("--phase", choices=("pre", "post"))
    dp = paper.add_parser("deploy", help="initialize THIS home as the prospective deployment and register the frozen V1 baseline")
    dp.add_argument("--approver", required=True); dp.add_argument("--reason", required=True); dp.add_argument("--release", required=True)
    paper.add_parser("prospective-status", help="deployment, sessions, milestones, incidents, alerts, lock")
    rp = paper.add_parser("report", help="weekly / monthly / milestone prospective report"); rp.add_argument("kind", choices=("weekly", "monthly", "milestone")); rp.add_argument("which", help="2026-W39 | 2026-09 | N")
    vl = paper.add_parser("validate", help="validate one session, or multi-day continuity"); vl.add_argument("session_id", nargs="?"); vl.add_argument("--continuity", action="store_true")
    ic = paper.add_parser("incident", help="incident log").add_subparsers(dest="icmd", required=True)
    ic.add_parser("list")
    ia = ic.add_parser("add"); ia.add_argument("--component", required=True); ia.add_argument("--class", dest="iclass", required=True); ia.add_argument("--type", dest="itype", required=True)
    ia.add_argument("--severity", required=True); ia.add_argument("--description", required=True); ia.add_argument("--session"); ia.add_argument("--impact", default=""); ia.add_argument("--action", default="")
    ir = ic.add_parser("resolve"); ir.add_argument("incident_id"); ir.add_argument("--by", required=True); ir.add_argument("--resolution", required=True)
    co = paper.add_parser("correct", help="record a correction for closed session(s); the original evidence is never touched")
    co.add_argument("sessions", nargs="+"); co.add_argument("--description", required=True); co.add_argument("--by", required=True); co.add_argument("--analytics-path")


def _real_components(ops, cfg: SystemConfig):
    """Live-data components (yfinance). Import here so offline runs / tests never import network code."""
    from apex.data.loader import load_ohlcv
    from apex.data.providers.yfinance_provider import YFinanceProvider
    from apex.intraday.providers.yfinance_market_data import YFinanceMarketDataProvider
    prov = YFinanceMarketDataProvider()
    prov.connect()
    daily = YFinanceProvider()

    cache: dict[tuple[str, str, str], pd.Series] = {}

    def _daily(ticker: str, day: str, col: str) -> pd.Series:
        key = (ticker, day, col)
        if key not in cache:
            for k in [k for k in cache if k[1] != day]:  # bounded: only today's history is kept
                del cache[k]
            start = (pd.Timestamp(day) - pd.DateOffset(years=10)).strftime("%Y-%m-%d")
            df, _ = load_ohlcv(daily, ticker, start, (pd.Timestamp(day) - pd.Timedelta(days=1)).strftime("%Y-%m-%d"))
            s = df[col].copy()
            s.index = pd.DatetimeIndex(s.index).tz_localize(None) if pd.DatetimeIndex(s.index).tz is not None else pd.DatetimeIndex(s.index)
            cache[key] = s[s.index < pd.Timestamp(day)]  # completed sessions strictly before the session date, whatever the provider returned
        return cache[key]

    def history(ticker: str, day: str) -> pd.Series:
        return _daily(ticker, day, "close")

    def volume_history(ticker: str, day: str) -> pd.Series:
        return _daily(ticker, day, "volume")
    feed = ValidatedFeed(ProviderSource(prov, cfg.interval), cfg.interval, max_age_seconds=900.0, receive_tolerance_seconds=LIVE_RECEIVE_TOLERANCE_SECONDS)

    def factory(manifest):
        return FrozenV1SignalSource(load_frozen_definition(ops.gov, manifest.artifact_hash), history, manifest.model_version, manifest.strategy_version)
    return feed, factory, history, volume_history


def _wait_real(ops) -> Callable[[pd.Timestamp], None]:
    def wait(t: pd.Timestamp) -> None:
        while pd.Timestamp(ops.clock()) < t:
            time.sleep(min(30.0, max(0.5, (t - pd.Timestamp(ops.clock())).total_seconds())))
    return wait


def _system(args, ops, components: dict | None) -> tuple[PaperSystem, SyntheticMarket | None]:
    components = components or {}
    if "system" in components:  # test seam: a fully built system (the CLI never sets it)
        return components["system"], components.get("market")
    cash = getattr(args, "cash", 100_000.0)
    if getattr(args, "simulated", False) or "market" in components:
        market = components.get("market") or SyntheticMarket(seed=args.seed, sessions=max(1, getattr(args, "sessions", 1)))
        from apex.ops.runtime import RuntimeConfig
        rc = RuntimeConfig(initial_cash=cash, snapshot_every_n_cycles=4, data_provider="simulated", bar_frequency=market.interval.value,
                           max_data_age_seconds=float(pd.Timedelta(market.interval.timedelta).total_seconds()) * 1.5)
        return make_system(ops, market, sinks=components.get("sinks"), runtime=rc), market
    from apex.ops.prospective import load_deployment
    dep = load_deployment(ops)
    cfg = SystemConfig()
    cfg.runtime.initial_cash = cash
    service = None
    if dep is not None:  # a deployed home: every session it runs is a PROSPECTIVE_PAPER observation on the deployed real provider
        from apex.ops.prospective import ProspectiveService
        service = ProspectiveService(ops, dep, root=_repo_root())
        for k, v in service.runtime_overrides().items():
            setattr(cfg.runtime, k, v)
        cfg.interval = BarInterval(dep.bar_frequency)
    feed, factory, history, _vol = _real_components(ops, cfg)
    bench = (lambda date: {t: history(t, date).set_axis(pd.DatetimeIndex(history(t, date).index).normalize()) for t in (dep.benchmark_tickers if dep else ("SPY",))})
    integration = _live_integration(ops, dep, args)
    system = PaperSystem(ops, cfg, feed, factory, components.get("sinks"), benchmarks=bench, prospective=service, integration=integration)
    system.wait_until = _wait_real(ops)
    system.probe_now = lambda: pd.Timestamp(ops.clock())
    system._real_history = (history, _vol)  # type: ignore[attr-defined]
    return system, None


def _live_integration(ops, dep, args) -> Any | None:
    """Attaches Phases 12-18 (`Phase17Integration`, SHADOW/OBSERVE-ONLY -- section 1 of this module's own docstring)
    to the ONE real, deployed daily session this invocation runs. Never attached for a `--simulated`/test run, and
    never attached when there is no deployment at all (`dep is None`). A fresh object per invocation, matching this
    project's own daily-cron-is-a-fresh-process model (the same pattern every Phase 17/18 multi-session test uses).

    Constructing this can NEVER prevent the real paper session from running: unlike every hook Phase17Integration
    itself already guards (`_guarded`/`_guarded_learning`), nothing wrapped CONSTRUCTION before this function existed,
    since no test ever exercised construction failure. If anything here raises, an incident is recorded on a
    best-effort basis and this returns `None` -- exactly as if Phases 12-18 had never been merged at all."""
    if dep is None or getattr(args, "simulated", False):
        return None
    try:
        from apex.quant.integration import IntegrationConfig, Phase17Integration
        from apex.quant.learning_safety import LearningConfig
        today = pd.Timestamp(ops.clock()).tz_convert("America/New_York").strftime("%Y-%m-%d")
        session_id = f"SES-{today.replace('-', '')}"  # the EXACT formula apex.ops.system.PaperSystem.run_session uses internally for this same plan
        integration_config = IntegrationConfig(enable_event_projection=True, enable_target_weight_shadow=True, enable_research_triggers=True,
                                               enable_research_factory_draft=True, enable_ai_council_scheduling=True, enable_vector_screening_hook=True)
        learning_config = LearningConfig(enable_continuous_learning=True)
        return Phase17Integration(ops, integration_config, session_id, learning_config=learning_config)
    except Exception as exc:  # noqa: BLE001 -- construction failure must NEVER block the real paper session
        try:
            from apex.ops.incidents import IncidentClass, IncidentLog, IssueType, Severity
            IncidentLog(ops).open("integration_construction", IncidentClass.INFRASTRUCTURE, IssueType.IMPLEMENTATION_BUG, Severity.WARNING,
                                  f"Phase17Integration could not be constructed: {type(exc).__name__}: {exc}"[:220])
        except Exception:  # noqa: BLE001 -- even incident logging must not block the real session
            pass
        return None


def _print_startup(out, rep) -> None:
    out(f"STARTUP {rep.status}" + (f" ({', '.join(rep.reason_codes)})" if rep.reason_codes else ""))
    for c in rep.checks:
        out(f"  [{'PASS' if c.ok else 'FAIL'}] {c.name:<34} {c.code if not c.ok else ''} {c.detail[:100]}")
    for w in rep.warnings:
        out(f"  [WARN] {w}")


def _print_run(out, rr: RunReport) -> None:
    for s in rr.sessions:
        out(f"{s.date} {s.session_id or '-'}: {s.status} ({s.cycles_run} cycles{', recovered' if s.recovered else ''}) {s.detail}")
        if s.status == "STARTUP_BLOCKED" and s.startup:
            _print_startup(out, s.startup)
        if s.close:
            for name, st, d in s.close.steps:
                if st != "OK":
                    out(f"    close step {name}: {st} {d}")


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


def handle_prospective(args, ops, out, components: dict | None = None) -> int:
    """Phase 11 commands. None of them trades; `deploy` registers the frozen baseline and records the deployment, nothing more."""
    from apex.ops import continuity, prospective as P, prospective_reports as PR, resources as RES
    from apex.ops.incidents import CorrectionLog, IncidentClass, IncidentLog, IssueType, Severity
    c = args.cmd
    if c == "preflight":
        dep = P.load_deployment(ops)
        phase = (args.phase or ("post" if (dep is not None or ops.gov.manifests.history("APEX-V1")) else "pre")).upper()
        gate = None
        if phase == "POST":
            system, _m = _system(argparse.Namespace(simulated=False, cash=100_000.0, sessions=1, seed=0), ops, components)
            gate = lambda: system.startup_check(pd.Timestamp(ops.clock()))[0]  # noqa: E731
        rep = P.run_preflight(ops, args.release, phase, _repo_root(), (components or {}).get("data_probe", P.yfinance_probe), gate)
        path = P.save_preflight(ops, rep)
        out(f"PREFLIGHT {phase}: {rep.status}   (recorded: {path.name})")
        for k in rep.checks:
            out(f"  [{'PASS' if k.ok else ('FAIL' if k.severity == 'CRITICAL' else 'WARN')}] {k.name:<34} {'' if k.ok else k.code + ' ' + k.detail[:110]}")
        return EXIT_OK if rep.status == "READY" else EXIT_FAIL
    if c == "deploy":
        from apex.ops.drift_monitor import build_reference
        system, _m = _system(argparse.Namespace(simulated=False, cash=100_000.0, sessions=1, seed=0), ops, components)
        hist, vol = getattr(system, "_real_history", (None, None))
        gate = lambda: system.startup_check(pd.Timestamp(ops.clock()))[0]  # noqa: E731
        universe = list(json.loads(ops.gov.artifacts.path_for(ops.gov.manifests.load_active("APEX-V1").artifact_hash).read_text())["config"]["strategy"]["universe"]) if ops.gov.manifests.history("APEX-V1") else []
        try:
            dep = P.init_deployment(ops, args.approver, args.reason, args.release, _repo_root(), (components or {}).get("data_probe", P.yfinance_probe), gate,
                                    (lambda d, date: build_reference(d, hist, list(d["strategy"]["universe"]), date, vol)) if hist else None)
        except P.DeploymentBlocked as exc:
            out(f"DEPLOYMENT BLOCKED ({exc.report.phase} preflight):")
            for k in exc.report.critical_failures:
                out(f"  [FAIL] {k.name}: {k.code} {k.detail[:140]}")
            return EXIT_FAIL
        out(f"DEPLOYED {dep.deployment_id}: FROZEN_ACTIVE = {dep.strategy_version} / {dep.model_version}  release {dep.release_version}  manifest {dep.active_manifest_hash[:12]}")
        out(f"  first eligible prospective session: {dep.first_eligible_session_date}   period_type {dep.period_type}   approver {dep.approver_name}")
        _ = universe
        return EXIT_OK
    dep = P.load_deployment(ops)
    if c == "prospective-status":
        if dep is None:
            out("NOT A PROSPECTIVE DEPLOYMENT HOME (run `apex-paper deploy`)")
            return EXIT_FAIL
        from apex.research_lab.common import JsonlStore
        fin = JsonlStore(ops.root / "prospective" / "finalized.jsonl").read_all()
        inc = IncidentLog(ops)
        info = {"deployment_id": dep.deployment_id, "release_version": dep.release_version, "git_commit": dep.git_commit, "model_version": dep.model_version, "period_type": dep.period_type,
                "first_eligible_session_date": dep.first_eligible_session_date, "finalized_sessions": len(fin), "next_milestone": next((m for m in P.MILESTONES if m > len(fin)), None),
                "prospective_locked": P.prospective_locked(ops), "open_incidents": [i.incident_id for i in inc.open_incidents()], "blocking_incidents": [i.incident_id for i in inc.blocking()],
                "alerts": len(JsonlStore(ops.root / "prospective" / "alerts.jsonl").read_all()), "continuity_ok": continuity.validate_continuity(ops).ok,
                "soak_concerns": RES.assess(JsonlStore(ops.root / "prospective" / "resources.jsonl").read_all())["concerns"]}
        out(json.dumps(info, indent=2) if getattr(args, "json", False) else "\n".join(f"  {k:<28} {v}" for k, v in info.items()))
        return EXIT_OK
    if dep is None:
        out("NOT A PROSPECTIVE DEPLOYMENT HOME (run `apex-paper deploy`)")
        return EXIT_FAIL
    if c == "report":
        res = {"weekly": PR.weekly_report, "monthly": PR.monthly_report}.get(args.kind, None)
        r = res(ops, args.which) if res else PR.milestone_report(ops, int(args.which))
        out(f"{args.kind} report {args.which}: {r['path']}  ({'created' if r['created'] else 'already existed; immutable'})")
        return EXIT_OK
    if c == "validate":
        if args.continuity or not args.session_id:
            cont = continuity.validate_continuity(ops)
            out(f"CONTINUITY {'OK' if cont.ok else 'BROKEN'}: {len(cont.sessions)} prospective session(s)")
            for x in cont.problems:
                out(f"  [PROBLEM] {x}")
            for x in cont.notes:
                out(f"  [note] {x}")
            return EXIT_OK if cont.ok else EXIT_FAIL
        v = continuity.validate_session(ops, args.session_id)
        for n, ok, d in v.checks:
            out(f"  [{'PASS' if ok else 'FAIL'}] {n} {'' if ok else d}")
        out(f"SESSION {args.session_id} {'VALID' if v.ok else 'INVALID'}")
        return EXIT_OK if v.ok else EXIT_FAIL
    if c == "incident":
        log = IncidentLog(ops)
        if args.icmd == "list":
            for i in log.all():
                out(f"{i.incident_id} [{i.status}] {i.severity:<8} {i.incident_class:<14} {i.component}: {i.description[:90]}")
            return EXIT_OK
        if args.icmd == "add":
            i = log.open(args.component, IncidentClass(args.iclass), IssueType(args.itype), Severity(args.severity), args.description, args.impact, args.action, args.session)
            out(f"opened {i.incident_id}")
            return EXIT_OK
        i = log.resolve(args.incident_id, args.by, args.resolution)
        out(f"{i.incident_id} resolved by {i.resolved_by}")
        return EXIT_OK
    if c == "correct":
        rec = CorrectionLog(ops).record(args.sessions, args.description, args.by, args.analytics_path)
        out(f"correction {rec['correction_id']} recorded for {rec['affected_sessions']}; the original evidence is untouched")
        return EXIT_OK
    return EXIT_FAIL


def handle_paper(args, ops, out, components: dict | None = None) -> int:
    c = args.cmd
    if c in ("preflight", "deploy", "prospective-status", "report", "validate", "incident", "correct"):
        return handle_prospective(args, ops, out, components)
    if c == "run":
        from apex.ops.prospective import load_deployment
        if load_deployment(ops) is not None and (getattr(args, "simulated", False) or "market" in (components or {})):
            out("REFUSED: this home is a PROSPECTIVE deployment; a simulated feed can never produce prospective evidence. Use a scratch home for simulations.")
            return EXIT_FAIL
    if c == "evidence":
        d = evidence_dir(ops, args.session_id)
        try:
            m = verify_package(d)
        except IntegrityError as exc:
            out(f"EVIDENCE INVALID: {exc}")
            return EXIT_FAIL
        out(f"EVIDENCE OK: {args.session_id} ({len(m['files'])} files, package {m['package_hash'][:12]})")
        return EXIT_OK
    if c == "soak":
        args.simulated = True  # a soak run is ALWAYS on the labeled synthetic market
    system, market = _system(args, ops, components)
    if c == "startup-check":
        if market is None:
            out("startup-check needs a data provider; use --simulated offline")
        plan_time = regular_session_plan(market.dates[0], market.interval).cycle_times[0] if market else pd.Timestamp(ops.clock())
        rep, _ = system.startup_check(plan_time)
        _print_startup(out, rep)
        return EXIT_OK if rep.status == "READY" else EXIT_FAIL
    if c == "soak":
        h = SoakHarness(ops, market, restart_every=args.restart_every)  # type: ignore[arg-type]
        soak = h.run()
        out(json.dumps(to_plain({"ok": soak.ok, "sessions": len(soak.run.sessions), "restarts": soak.restarts, "counts": soak.counts, "problems": soak.final_problems,
                                 "wall_seconds": round(soak.wall_seconds, 2), "metrics": {k: soak.metrics[k] for k in ("events_processed", "events_per_second", "average_cycle_latency_seconds",
                                                                                                                  "maximum_cycle_latency_seconds", "error_rate", "recovery_count")}}), indent=2))
        return EXIT_OK if soak.ok else EXIT_FAIL
    # c == "run"
    if args.dry_run:
        plan_time = regular_session_plan(market.dates[0], market.interval).cycle_times[0] if market else pd.Timestamp(ops.clock())
        rep, _ = system.startup_check(plan_time)
        _print_startup(out, rep)
        return EXIT_OK if rep.status == "READY" else EXIT_FAIL
    if market is not None:
        plans = [regular_session_plan(d, market.interval) for d in market.dates[: args.sessions]]
    else:
        today = pd.Timestamp(ops.clock()).tz_convert("America/New_York").strftime("%Y-%m-%d")
        if session_bounds(today) is None:
            out(f"{today} is not a trading day: nothing to run")
            return EXIT_OK
        from apex.ops.system import remaining_plan
        rest = remaining_plan(regular_session_plan(today, system.config.interval), pd.Timestamp(ops.clock()))
        if not rest.cycle_times:
            out(f"the {today} market session is over: nothing to run (use `paper recover` if a session of this date is unfinished)")
            return EXIT_OK
        plans = [rest]
    rr = system.run(plans, resume_halt=tuple(args.resume_halt) if args.resume_halt else None)  # type: ignore[arg-type]
    _print_run(out, rr)
    return EXIT_OK if rr.ok else EXIT_FAIL


def handle_research(args, ops, out) -> int:
    a = options_research_availability()
    out(json.dumps(to_plain({"OPTIONS_RESEARCH": a.status, "reasons": a.reasons, "capabilities_required": a.capabilities_required}), indent=2) if getattr(args, "json", False)
        else f"OPTIONS_RESEARCH = {a.status}\n" + "\n".join(f"  - {r}" for r in a.reasons))
    return EXIT_OK


def handle_governance(args, ops, out, home: Path) -> int:
    if args.cmd == "release-verify":
        p = REL.release_path(home, args.version)
        try:
            rm = REL.load_release(p)
        except (IntegrityError, FileNotFoundError, KeyError, TypeError) as exc:
            out(f"RELEASE INVALID: {type(exc).__name__}: {exc}")
            return EXIT_FAIL
        checks = REL.check_release_integrity(ops, rm, REL.load_test_report(home))
        for n, ok, d in checks:
            out(f"  [{'PASS' if ok else 'FAIL'}] {n} {d if not ok else ''}")
        okall = all(ok for _, ok, _ in checks)
        out(f"RELEASE {rm.release_version} {'VERIFIED' if okall else 'INVALIDATED'} (release_hash {rm.release_hash[:16]})")
        return EXIT_OK if okall else EXIT_FAIL
    test_report = REL.run_test_suite(home=home) if args.run_tests else REL.load_test_report(home)
    decision = REL.evaluate_release(sessions=args.sessions, home=home, test_report=test_report, release_version=args.version, progress=out)
    out(f"{decision.status}" + (f"  release_hash {decision.release_hash}" if decision.status == REL.READY else ""))
    for reason in decision.reasons:
        out(f"  BLOCKED BY {reason}")
    return EXIT_OK if decision.status == REL.READY else EXIT_FAIL

