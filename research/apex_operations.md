# APEX operations guide (Phases 9-10)

**APEX is a research and paper-trading system. It does not execute live brokerage orders.**
There is no live venue, live credential or real-money path anywhere in the paper system, and static tests fail if one is ever introduced
(`tests/test_p10_security_static.py`, `apex/ops/static_audit.py`). The pre-existing APEX-V1 daily job talks to an Alpaca **paper** account through
`apex/execution/broker/alpaca_paper.py`, whose `paper=True` is a literal that no parameter or environment variable can change; the intraday paper system
never imports it.

Companion documents: `research/apex_runbook.md` (procedures), `research/intraday_v1_spec.md` (per-phase specification), `research/research_log.md`.

## Architecture

```text
Market data --> ValidatedFeed --> FrozenV1SignalSource --> PortfolioEngine (signal state, opportunities, risk, entries/exits, ledger) --> execution simulator
   (apex/ops/feed.py)   (apex/ops/signals.py)             (apex/intraday/*)                                         |
                                                                                                            portfolio accounting
PaperRuntime (journal + snapshots + invariants)  <--  PaperSystem (apex/ops/system.py: the loop and the daily close)  |
                                                                                                                    v
Performance / attribution (apex/performance) --> daily close --> evidence package --> DailySync --> Base44 (destination only)

Research lab (apex/research_lab) --> shadow --> promotion gate --> EXPLICIT human approval --> active manifest --> (next session) --> PaperRuntime
```

* **One process** runs the paper system (`PaperSystem`); **another** may run the research worker. They share only files under one APEX home.
* Only a `FROZEN_ACTIVE` model may affect paper trading, and only a named human can make a model `FROZEN_ACTIVE`.
* The signal source is built from the ACTIVE artifact (the content-addressed frozen definition): models, parameters, regime method and universe are read
  from it, so the loop cannot run a rule that differs from the registered baseline.

## Official entry point

Scripts over one CLI (`apex/ops/cli.py`, `apex/ops/cli_run.py`); `--root DIR` (default `$APEX_HOME` or `./apex_home`) and `--json` may appear anywhere.

| Name              | Script                       | Commands |
|-------------------|------------------------------|----------|
| `apex-paper`      | `scripts/apex_paper.py`      | **`run [--simulated] [--sessions N] [--dry-run] [--resume-halt ACTOR REASON]`**, `startup-check`, `soak`, `evidence SESSION_ID`, `start`/`stop`/`pause`/`resume`/`recover`, `status` |
| `apex-research`   | `scripts/apex_research.py`   | `worker`, `status`, `queue`, `run`, `options-status` |
| `apex-governance` | `scripts/apex_governance.py` | `register-baseline`, `active`, `history`, `validate`, `configs`, `release-check`, `release-verify` |
| diagnostics       | `scripts/apex_diagnose.py`   | (no subcommand) |

`apex-paper run` is the one documented way to launch APEX. It: runs the twelve-check startup gate; recovers an unfinished session of the same date or
starts a new one in `PRE_MARKET`; runs the market loop; performs the daily close; writes the evidence package; syncs reporting; closes the session.
`--simulated` uses the labeled synthetic market (offline); without it the real yfinance providers and the wall clock are used. Exit code 0 = every session
closed cleanly, 1 = blocked / halted / failed, 2 = usage. There is no packaging metadata, so these are scripts, not installed commands.

## Startup safety gate

Nothing enters the loop until all twelve checks pass; a failure gives `STARTUP_BLOCKED` with reason codes, an audit record, and creates no session.

| Check | Fails with | Verifies |
|---|---|---|
| Active Manifest | `ACTIVE_MANIFEST_MISSING` / `ACTIVE_MANIFEST_INVALID` | activation chain, manifest hash and schema, artifact hash, dataset reference |
| Configuration | `CONFIGURATION_INCONSISTENT` | config registered and compatible, registry hashes, runtime risk limits equal the registered `portfolio_risk` section, tickers within the frozen universe |
| Strategy / Model Compatibility | `STRATEGY_MODEL_INCOMPATIBLE` | model registered, FROZEN_ACTIVE, single active version, signal source built from the artifact for the same strategy + model |
| Feature Compatibility | `FEATURE_INCOMPATIBLE` | feature set ACTIVE and the model's |
| Storage | `STORAGE_UNAVAILABLE_OR_CORRUPT` | write/read-back probe, >= 50 MB free, audit / activation / health logs verify |
| Portfolio / Position / Order State | `PORTFOLIO_STATE_UNREADABLE` / `_INCONSISTENT`, `POSITION_STATE_*`, `ORDER_STATE_*` | the persisted session state, snapshot, stores and engine reconcile |
| Market Data | `MARKET_DATA_UNAVAILABLE` | at least one asset returns validated data (partial loss is a warning) |
| Clock / Timezone | `CLOCK_OR_TIMEZONE_INVALID` | tz-aware monotonic clock, timezone and trading calendar resolve |
| Execution Simulator | `EXECUTION_SIMULATOR_FAILED` | a buy fills at/above mid, a sell at/below, fees >= 0 |
| Risk Engine | `RISK_ENGINE_FAILED` | limits sane, the engine answers, a flat portfolio does not halt |

A check that cannot be evaluated FAILS (it never passes vacuously), and nothing falls back to another strategy or model.

## Session lifecycle

`INITIALIZING -> VALIDATING -> READY -> PRE_MARKET -> RUNNING -> (DEGRADED | PAUSED) -> CLOSING -> CLOSED`; recovery is
`RECOVERING -> VALIDATING -> READY -> RUNNING`; `HALTED` can be entered from any working state. Every transition is validated, persisted
(`events.jsonl`, `state.json`) and audited. No cycle may run in `PRE_MARKET`. One trading date has exactly one session (`SES-YYYYMMDD`); an existing
session is never overwritten and re-running a closed date is a no-op (`ALREADY_CLOSED`). A `PaperSessionManifest` (session id, versions, active manifest
hash, code version, working-tree state, data provider, bar frequency) is written at start; provenance columns
`prov_session_id, prov_strategy_version, prov_model_version, prov_config_version, prov_system_version` are stamped on every row at creation.

## The continuous loop and time integrity

Per market update: receive -> validate -> timestamp -> features/regime/signals -> exits -> entries -> risk -> simulate -> reconcile -> mark -> persist -> emit.
Every decision-critical event keeps `market_timestamp <= received_timestamp <= evaluation_timestamp <= cycle time`; naive timestamps are refused
(`apex/ops/timeutil.py`); the runtime refuses a cycle whose inputs violate causality before anything is journaled; the signal source raises on history that
reaches the session date. Sessions follow the exchange calendar (weekends, holidays, DST, early closes). Duplicate events (bars, observations, candidates,
orders, fills, snapshots, sync requests, research triggers) are no-ops: repeated processing reaches the same final state.

## Data provider failures

`ValidatedFeed` classifies every failure per asset -- `CONNECTION_LOST`, `TIMEOUT`, `EMPTY_RESPONSE`, `MALFORMED`, `STALE`, `DUPLICATE_BAR`,
`MISSING_BARS`, `OUT_OF_ORDER`, `TIME_INTEGRITY`, `BACKFILL_FAILED` -- audits it (`DATA_QUALITY`), and excludes that asset for the cycle: no entry and no exit
is attempted on data APEX has not validated, while other assets continue. A gap inside a session is backfilled and checked for contiguity before the asset
resumes; an overnight/weekend gap is expected. If the whole feed goes quiet the runtime is handed the last (stale) data, marks `data_feed` STALE, blocks
entries and the session becomes `DEGRADED`; it recovers when data returns.

## Degraded-mode policy

Deterministic and table-driven (`apex/ops/degraded.py`). "Non-healthy" means DEGRADED, STALE or FAILED.

| Component non-healthy | Effect on paper trading |
|---|---|
| active_manifest, portfolio_engine, storage, exit_engine | **Stop**: session HALTED, no further cycles |
| data_feed, signal_engine, execution_simulator, feature_engine, entry_engine, **risk_engine** | **Block new entries**; exits proceed; session DEGRADED |
| research_worker, research_queue, performance_engine, reporting, base44_sync | **No effect** on trading; visible in status |

Fifteen health components with the five statuses HEALTHY / DEGRADED / STALE / FAILED / DISABLED; every transition is an append-only event.

## Risk controls

The risk engine is safety-critical: if it cannot answer, new entries are blocked (health event + audit `SYSTEM_FAILURE`), while exits remain available because an
exit only reduces risk. **Risk-limit halts** (`MAX_DAILY_LOSS`, `MAX_PORTFOLIO_DRAWDOWN`) keep the session running in exits-only mode and it closes normally;
the halt **persists across sessions until a human clears it** (`apex-paper run --resume-halt ACTOR REASON`, audited). Integrity halts (reconciliation failure,
invariant violation) halt the session and need investigation. "Daily" loss is measured from the previous close: every session re-bases the day-start equity.
A buy reserves its expected slippage and fees, so cash cannot go negative. Limits are never tuned; they must equal the registered configuration.

## Accounting and the daily close

Reconciliation is computed from persisted records: `start + gross P&L (mid) - fees - slippage = ending equity`; `realized + unrealized = portfolio P&L =
ending - start` (no valid adjustments exist yet); `initial cash + every fill's cash flow = ledger cash`; `cash + long - short = equity`; trade-derived P&L equals
the portfolio ledger. Tolerance is cent-scale (0.05). **Any unexplained difference fails the session: it is left HALTED, never CLOSED**, and its evidence is kept.
Close order: stop new entries and process exits (the final cycle of the session) -> final mark-to-market -> reconcile orders / fills / positions / reservations ->
performance and attribution -> reconcile cash and equity -> daily report -> research-integrity check (warning only) -> evidence package -> sync -> close.
ETF, OPTION and CASH stay separate through order, fill, position, portfolio and performance; option accounting uses the contract multiplier and an option is marked
from its own quote. The automatic paper loop never opens an option (no options signal source exists).

## Recovery

`recover` = **validate -> reconcile -> resume**. Each cycle is journaled `CYCLE_BEGIN` (with its inputs) before any effect, then `CYCLE_COMMIT` after the
engine snapshot is durable; ids are deterministic per cycle, so a replay produces identical rows and the de-duplicating stores never double. Recovery verifies the
state file and manifest (refusing if the active manifest changed while down), restores the newest valid snapshot, replays committed cycles engine-only and
pending ones fully, reconciles, and `PaperSystem` resumes from the journal's last committed market instant. Crash injection covers twelve points (startup,
after market data, after signal creation, before / after order creation, after fill, after position update, before / after the portfolio snapshot, during
performance, during Base44 sync, during shutdown) plus the runtime's own durable boundaries; each recovers to exactly the uninterrupted result and is recorded
(`failure_point, session_id, timestamp, recovery_action, final_state`) in `ops/fault_matrix.jsonl`. A torn final JSONL line is repaired before the next append.
The research worker recovers separately from verified checkpoints (see the runbook).

## Configuration

Immutable versions in seven sections (strategy, portfolio_risk, execution_simulation, data, research, reporting, system), each hashed. A change to the
`strategy` section is refused unless acknowledged. `CFG-V1-BASELINE` is built from the repository's real defaults; the startup gate requires the running risk
limits to equal it.

## Model governance and research workflow

Experiment -> preregister -> dataset lock -> leakage check -> train -> validate -> OOS -> robustness -> candidate -> shadow -> promotion gate ->
**explicit approval** -> frozen active. `governance_trace(ops, model_version)` reports each step with its evidence. Nothing is promoted by a metric; the worker
service holds no reference to approve/rollback. Approval and rollback create new hash-linked activation records (V2 history is never deleted) and take effect on
the NEXT session; historical rows keep the version that created them. Research, shadow, drift detection and reporting cannot change ACTIVE_PAPER: static
import-graph checks and byte-for-byte runtime comparisons prove it.

**OPTIONS_RESEARCH = UNAVAILABLE.** It needs historical option chains; the only options provider returns the current chain and no historical dataset exists, so
no handler is implemented and an OPTIONS_RESEARCH experiment fails with code `UNAVAILABLE` (`apex/ops/options_research.py`, `apex-research options-status`).
No synthetic chain is ever labeled historical.

## Approval audit (audit, not authentication)

Every promotion, rollback and baseline registration records `approver_name`, timestamp, reason, `candidate_hash`, `previous_active_hash`, `new_active_hash`, code
version and working-tree state, hash-linked to the activation chain. This is an **audit** mechanism: the approver is a name the operator supplies, **not
authentication**; someone with write access to the files could forge a whole chain. Activation is refused on a dirty working tree by default.

## Base44 (destination, never a dependency)

Categories, never mixed in one record: `ACTIVE_PAPER` (period `ACTIVE_PAPER`, evidence `PROSPECTIVE_PAPER`), `SHADOW` (`SHADOW`), `HISTORICAL_RESEARCH`
(`HISTORICAL_BACKTEST` walk-forward and `OUT_OF_SAMPLE` as separate record kinds), `RESEARCH_EXPERIMENT` (`RESEARCH_METADATA`). Every record carries
`reporting_category`, `period_type`, `evidence_class`, `timestamp`, `system_version`, plus `experiment_id` / `strategy_version` where applicable, and
`validate_payload` enforces it. After every close five jobs are queued durably and delivered by `flush` with bounded retry and idempotency keys
(`<kind>:<session>:<date>`): portfolio, performance, research, system status, daily report. If Base44 is down the jobs stay queued (bounded at 500) and the next
close retries them; an unconfigured endpoint defers quietly. Endpoints: `BASE44_PERFORMANCE_WEBHOOK_URL`, `BASE44_RESEARCH_WEBHOOK_URL`,
`BASE44_WEBHOOK_API_KEY` (`BASE44_WEBHOOK_URL` is the V1 real-account endpoint and is never used). Nothing on the paper state path imports a reporting module.
Simulated runs say so in the daily report (`DATA SOURCE: SIMULATED`).

## Evidence, metrics and availability

`<home>/evidence/<session_id>/` holds an immutable, hash-verified package per session: session manifest, portfolio snapshot, trades, closed trades, orders,
fills, positions, signals, risk events, performance metrics, attribution, daily report, system health (with availability), research events, configuration /
version metadata, accounting statement, operational metrics, operational summary, and `MANIFEST.json` (written last). `apex-paper evidence SESSION_ID` verifies it.
Operational metrics (events, events/s, cycle / data / decision / execution / storage / Base44 latency, research job duration, error rate, recoveries) use bounded
windows. The availability report separates SYSTEM UNAVAILABLE (a market-hours cycle without data, decision, execution or storage) from trading intentionally
inactive (nights, weekends, holidays); a component that is not running by design counts as not applicable, not down.

## Prospective paper deployment (Phase 11)

A **deployment home** is one whose `<home>/prospective/deployment.json` exists. It is written once by `apex-paper deploy` (hashed, immutable) and records the release, the git
commit, the active manifest / configuration / artifact hashes, the approver and reason, the data provider, the bar frequency, the universe, and
`first_eligible_session_date` (the next trading day after deployment). Only a deployed home can produce `PROSPECTIVE_PAPER` evidence.

```
apex-paper preflight --release apex-rc-N          # 12 checks, recorded immutably in <home>/prospective/preflight/
apex-paper deploy --approver NAME --reason TEXT --release apex-rc-N   # preflight -> register frozen APEX-V1 -> post-registration preflight -> record -> research lock
apex-paper prospective-status                     # deployment, finalized sessions, next milestone, incidents, alerts, lock, soak concerns
apex-paper run                                    # the ONLY way to start a session (real provider; a gate failure means SESSION = NOT_STARTED)
apex-paper validate SESSION_ID | --continuity     # first-session / every-session validation; multi-day continuity
apex-paper report weekly 2026-W39 | monthly 2026-09 | milestone N
apex-paper incident list | add ... | resolve INC-... --by NAME --resolution TEXT
apex-paper correct SESSION... --description TEXT --by NAME
```

**What makes a session prospective.** All of: a deployed home; the real provider named in the deployment record (a simulated or replayed feed is refused, and
`run --simulated` is refused in a deployed home); a date on or after `first_eligible_session_date`; the date equals today's wall-clock ET date; the running commit equals the
deployed commit with a clean tree; no unresolved CRITICAL incident; continuity intact. Every observation then carries `period_type = PROSPECTIVE_PAPER`
(`PROSPECTIVE_DATA != TRAINING_DATA != MODEL_SELECTION_DATA`). Base44 receives it under its own reporting category `PROSPECTIVE_PAPER` (evidence class `PROSPECTIVE_PAPER`); ordinary
paper sessions are `ACTIVE_PAPER` / `PAPER_NON_PROSPECTIVE`.

**Startup gate.** The twelve Phase 10 checks plus Release Integrity, Paper-Only Safety, Prospective Guard, Incident Gate and Continuity. When the market is closed the market-data
check verifies provider connectivity instead of a bar. A failed gate is recorded as a `startup_gate` incident and never bypassed.

**Evidence.** `evidence/YYYY/MM/YYYY-MM-DD-SES-.../` holds the Phase 10 package plus prospective trades, data quality, benchmark, daily performance, incidents, drift and release /
model / market-data metadata (release version, git commit, active manifest hash, configuration hash). After the close the package is hashed, made read-only and appended to
`prospective/finalized.jsonl` (a hash chain). Closed sessions are FINAL = IMMUTABLE: a correction is a separate record in `prospective/corrections.jsonl` and never overwrites.

**Ledgers** (`<home>/prospective/*.jsonl`, append-only): `daily_performance` (sample-insufficient statistics stay `INSUFFICIENT_DATA`), `benchmarks` (SPY, recorded at each close),
`data_quality`, `reliability` (operational only), `incidents`, `alerts`, `corrections`, `drift_observations`, `resources`, `finalized`. Trade attribution uses fixed buckets
(strategy version, asset, regime, direction, exit reason).

**Incidents** carry `incident_id, timestamp, session_id, component, severity, description, impact, action_taken, affected_records, resolution`, a class (DATA, ACCOUNTING, EXECUTION,
RISK, MODEL, RESEARCH, INFRASTRUCTURE, REPORTING) and an issue type (IMPLEMENTATION_BUG, DATA_ISSUE, OPERATIONAL_ISSUE, RESEARCH_OBSERVATION). The log is a hash chain. An unresolved
CRITICAL incident blocks the next session; resolving needs a named human and a written resolution.

**Alerts** are configurable per kind and severity (`<home>/prospective/alerts_config.json`, loaded by `AlertConfig`): MANIFEST_INVALID, DATA_STALE, ACCOUNTING_MISMATCH, RECONCILIATION_FAILURE, RISK_HALT, PROCESS_FAILURE, STORAGE_FAILURE,
RESEARCH_ISOLATION_FAILURE, PAPER_ONLY_SAFETY_FAILURE. An ordinary market loss is not an alert. Delivery failure never affects a session.

**Halt behavior.** A critical integrity failure at the close (accounting or reconciliation) halts entries, preserves the evidence under `prospective/halts/`, records a CRITICAL
incident and an alert, and leaves the session HALTED -- not closed, not edited. The next session does not start until the incident is resolved by a human.

**Research boundary and drift.** From the first eligible date the V1 universe is OOS-locked in the research registry: an experiment that trains or selects on that window is refused. A static audit
(`research_cannot_read_prospective`) checks the research modules never read the paper stores, evidence or prospective ledgers. At the fifth finalized session
`PROSPECTIVE_SAMPLE_LOCKED` (`PROSPECTIVE_LOCKED = TRUE`) is recorded with the evidence root hash; that sample must not be used to optimize the active model. Drift monitors compare
one closing observation per asset per session against a **frozen, hashed reference** built at deployment; below 30 observations a detector is `INSUFFICIENT_DATA`. Feature drift
(V1 has none) and performance drift (no frozen baseline) are `UNAVAILABLE`. Drift creates research events and queued tasks only; it never changes the strategy.

**Reports.** Milestone reports at 1 / 5 / 10 / 20 / 30 / 50 sessions, weekly (written when the ISO week ends) and monthly (when the month ends); each is immutable and labeled PROSPECTIVE PAPER.
They are checkpoints: collection never stops because results look good or bad, and no statistic that fails the sample-size rules is reported.

**Soak.** Each close appends process RSS, storage bytes, audit / sync-queue / research-queue / incident counts and disk headroom to `resources.jsonl`; `resources.assess` flags
accelerating growth, climbing memory, and a disk that cannot hold the projected run (STORAGE_FAILURE). Linear growth is the design and is not a concern.

**Changing the strategy** is never done here: experiment -> preregistration -> validation -> OOS / untouched evaluation -> shadow -> promotion pending -> explicit approval -> new frozen
active manifest (and a new deployment record for the new version).

## Phase 12-17 integration (SHADOW / OBSERVE-ONLY)

`apex/quant/` (typed events, target-weight analysis, the vectorized research accelerator, the research factory, the AI research council, the local read-only API, and
`apex.quant.integration.Phase17Integration`) is optional, additive infrastructure attached to `PaperSystem` as `system.integration` (`None` by default -- a home that never
attaches one sees zero code-path change). Every kill switch in `apex.quant.integration.IntegrationConfig` defaults OFF:

```
enable_event_projection            # SIGNAL/ORDER/FILL/POSITION/PORTFOLIO events, per cycle, into a per-session log
enable_target_weight_shadow        # a parallel, non-authoritative weight analysis -- never reaches the order engine
enable_research_triggers           # links a real drift ResearchEvent to a StructuredHypothesis and an APEXResearchCase
enable_research_factory_draft      # (drafting only; submission still needs a named human, same as every other governed action)
enable_ai_council_scheduling       # records a schedule decision only -- the Council itself always runs OFFLINE, never inside the close
enable_vector_screening_hook       # records availability only -- screening itself always runs OFFLINE
enable_api                         # provenance flag: whether an API server MAY be started against this deployment
```

The existing paper-trading pipeline (signal -> entry/exit -> order -> fill -> position -> portfolio -> performance -> evidence) remains the sole authority for every
trading decision. The zero-behavior-change guarantee is proven, not assumed: `tests/test_p17_integration.py::test_a_deterministic_session_is_byte_identical_with_
integration_on_or_off` runs an identical session twice, once with every integration on and once with `integration=None`, and asserts every real paper store is
byte-identical. A `TargetWeightShadowRecord` (`mode = TARGET_WEIGHT_SHADOW`) and its difference classification (`NO_DIFFERENCE / WEIGHT_SIZING_DIFFERENCE /
RISK_DIFFERENCE / TIMING_DIFFERENCE / POSITION_STATE_DIFFERENCE / DATA_DIFFERENCE / SIGNAL_DIFFERENCE / UNAVAILABLE`) are recorded for every asset every cycle when
enabled, never a substitute decision.

Research execution (the AI Council, the vectorized accelerator) never runs synchronously inside the daily close -- the close only QUEUES a linked `APEXResearchCase`
(idempotent: the same drift trigger never opens a duplicate case). `apex/quant/research_workflow.py::investigate_case` is the OFFLINE entry point a separate process
calls to actually investigate a queued case, bounded by an explicit observation cutoff and a frozen, hashed `EvidenceBundle` so the investigation is reproducible.

Health: a SEPARATE `HealthRegistry` (`prospective/integration_health.jsonl`) tracks `event_projection, target_weight_shadow, research_triggering, research_factory,
research_council, vector_accelerator, research_memory, api_server` independently of the paper engine's own health, so a Phase 17 failure is visible without ever being
able to affect the paper engine's own reported health. Every session records `integration_config_version` in its manifest (which integrations were on/off).

## Release

`apex-governance release-check [--run-tests] [--sessions N]` runs every gate against the real code in scratch homes and answers `READY_FOR_CONTINUOUS_PAPER` or
`RELEASE_BLOCKED` with reasons. A release manifest (`release_version, git_commit, strategy/model/feature/config/schema versions, paper-engine and
research-engine fingerprints, created_at`) is hashed (`release_hash`); a candidate is immutable and any later change -- another commit, a dirty file, a different
active manifest, changed engine source -- invalidates it (`release-verify`). Full-suite results must have been recorded against the exact clean commit.

## Security

Credentials are read only from the environment (`BASE44_*`, `ALPACA_*`, `EMAIL_APP_PASSWORD`); diagnostics report them only as `CONFIGURED` / `MISSING` /
`INVALID`; sink errors, audit, health and queue records are redacted, and a test greps every file the system writes for planted secrets.

## Troubleshooting

| Symptom | Cause / action |
|---|---|
| `STARTUP_BLOCKED` | read the reason codes (`apex-paper startup-check`); fix the named check. Never bypass. |
| `RECOVERY_REFUSED` | an unfinished session of another date, or the active manifest changed: inspect, `stop` it, start fresh |
| session `HALTED` at the close | unexplained accounting difference: see the runbook; the evidence package holds the statement |
| `DEGRADED` all day | `apex-paper status` -> `degraded_components`; data feed / risk engine / provider issue |
| entries stopped, exits continue | a risk-limit halt persists: review, then `run --resume-halt` |
| Base44 jobs pile up | endpoint unreachable or unconfigured; jobs are safe in `ops/sync_queue.jsonl` and retry at each close |
| `WARN research_integrity` at close | a research record was altered; paper is unaffected, investigate the named violation |

## Limitations

* **Prospective evidence exists only after real sessions.** Everything in Phase 11 was validated offline over a labeled synthetic market standing in for the provider; the first real
  prospective session is the first time the yfinance live path (bar-start timestamps, absent bid/ask, cycle cadence) runs end to end. Treat the first sessions as a shakedown of the deployment, not as performance. A replay of one completed session's real bars (scratch home) found and fixed one live-path defect (overlapping lookback windows); replay cannot exercise the forming bar, quotes or arrival latency.
* Single machine, files as the datastore, no cross-host locking. One paper process and one research process; appends re-read the tail (chain forks are not
  possible from sequential writers) but true concurrent writers are not race-free.
* Health state is per process and merged from `health.jsonl` on open.
* The approver is not an authenticated identity; hash chains detect edits, not a forged chain.
* Snapshots use a restricted state codec; a change to engine class layouts invalidates old snapshots (recovery fails clearly rather than guessing).
* **No production signal source exists for research-promoted (non-V1) models.** A V2 can be governed, approved and rolled back, but the default loop's startup gate
  blocks with `STRATEGY_MODEL_INCOMPATIBLE` rather than run V1 under a V2 label; a signal factory for the new model family must be supplied with the promotion.
* The paper simulator fills whole orders (no partial fills, no order books); partial-fill accounting is exact but the simulator never produces one.
* Risk limits REJECT an over-limit entry; they do not resize it, so V1 signals sized above the position cap simply do not trade.
* Options: no signal source, so the automatic loop never opens an option; OPTIONS_RESEARCH is UNAVAILABLE (no historical chains).
* Order history and the engine state grow with the number of orders (linear in activity, not in time); snapshots are pruned, journals are not.
* Live yfinance operation is implemented but cannot be exercised offline; its behaviour is validated only through the simulated feed and the `ProviderSource` adapter.
* Reproducibility is exact for everything that describes a decision or a number; wall-clock stamps (`portfolio_events.created_at`, latency metrics, health / audit
  timestamps, evidence `created_at`) differ between reruns by design.
* `type-check`, `lint` and `build` are not configured in this repository; ad hoc `mypy` / `ruff` results are reported in the research log, not enforced.
