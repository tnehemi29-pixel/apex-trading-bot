# APEX Model Governance & Continuous Research (Phase 8)

**Status:** delivered with APEX-INTRADAY-V1 Phase 8. Code: `apex/research_lab/`. Tests: `tests/test_lab_*.py`.

## The one rule

> RESEARCH, CANDIDATE, VALIDATED, SHADOW and PROMOTION_PENDING models MUST NEVER alter the active paper-trading engine.
> Only a `FROZEN_ACTIVE` version may affect paper trading, and a version becomes `FROZEN_ACTIVE` only through an
> explicit, named-human approval that is recorded in a tamper-evident log.

No automatic adaptation exists anywhere: nothing changes entry/exit thresholds, regime labels, model architecture, the
asset universe, position sizing, risk limits or the active model based on drift, recent P&L or research results.
Drift and performance monitoring produce *research events*; events may create *research tasks*; tasks may run
*experiments*; experiments produce *reports and candidates*. Every arrow stops short of the active strategy.

## Lifecycle

```
RESEARCH -> CANDIDATE -> VALIDATED -> SHADOW -> PROMOTION_PENDING -> (explicit approval) -> FROZEN_ACTIVE
rejection states: REJECTED, INVALID, FAILED_VALIDATION, SUPERSEDED
```

| Transition | Who/what can do it |
|---|---|
| RESEARCH -> CANDIDATE | the research runner, when an experiment creates the candidate |
| CANDIDATE -> VALIDATED / FAILED_VALIDATION / INVALID | the runner, from the *preregistered* decision (SUPPORTED / REJECTED / INVALID). INCONCLUSIVE and PARTIALLY_SUPPORTED leave it a CANDIDATE. This is automatic *rejection* of weak candidates, never activation. |
| VALIDATED -> SHADOW | a named actor, explicitly (`ModelVersionRegistry.transition`) |
| SHADOW -> PROMOTION_PENDING | `promotion.request_promotion`, only if **every** preregistered mandatory gate check passes |
| PROMOTION_PENDING -> FROZEN_ACTIVE | **only** `promotion.approve` (named human, reason, gate re-run, artifact/feature/strategy/config verification) |
| FROZEN_ACTIVE -> SUPERSEDED | as a consequence of another approval or a rollback |
| SUPERSEDED -> FROZEN_ACTIVE | **only** `promotion.rollback` (a new activation event) |

`transition()` refuses to enter FROZEN_ACTIVE; `approve`/`rollback` need an `ApprovalGrant` and a *human* actor
(`system`, `research_runner`, `scheduler`, `auto`, empty strings are rejected). A static test asserts that the runner,
worker, triggers, scheduler, drift, reproducibility, reporting and shadow modules never reference the approval /
activation / rollback functions.

## Objects

* **ExperimentSpec** (frozen dataclasses) -- hypothesis, dataset definition (with per-slice research roles), universe,
  features, labels, train/validation/OOS/prospective periods, baseline and challenger arms (finite, explicitly listed model
  grids), walk-forward scheme, statistical plan (tests, seeds, multiple-testing method), acceptance criteria, promotion
  requirements, resource limits, seed, code/config version. `preregistration_hash = SHA256(canonical_json(spec))`,
  `experiment_id = "EXP-" + hash[:12]`. The stored spec is re-hashed on every read; any change is a **new experiment**
  (`amend`), and the old record stays.
* **One change at a time.** `validate_spec` enforces that each experiment type varies only what it claims to test
  (e.g. MODEL_TEST varies models only), so a result can be attributed.
* **Experiment types** -- FEATURE_TEST, MODEL_TEST, LABEL_TEST, REGIME_TEST, COST_SENSITIVITY, ROBUSTNESS_TEST,
  ASSET_EXTENSION, DRIFT_ANALYSIS have handlers. EXECUTION_TEST and OPTIONS_RESEARCH are registrable but have **no handler
  yet** (a run fails visibly with `NO_HANDLER`; see limitations). Specs can only name whitelisted model families, never code.
* **DatasetDefinition / DatasetRegistry / OOSLockRegistry** -- immutable dataset records; OOS locks with an access log.
* **Leakage checks** (fail closed) -- future timestamps, duplicates, invalid metadata, period overlap/ordering, fold overlap
  and embargo, look-ahead features and post-period normalization (detected *empirically*: a causal function must return the
  same row-t value with or without the future), label-in-features, survivorship-sensitive universes. Any violation marks
  the experiment INVALID and no performance number is produced.
* **Models** -- `ModelAdapter` (fit / predict / predict_proba / metadata) over the existing `EnsembleModel`, `MomentumModel`
  and `MeanReversionModel`, plus a numpy-only ridge regression on engineered features. Fitted models are stored as
  content-addressed JSON artifacts (no pickle; only whitelisted families can be constructed from an artifact).
* **Walk-forward** -- TRAIN -> embargo -> VALIDATE -> embargo -> TEST -> roll; every configuration evaluated on every
  validation window is recorded; every fold is recorded before aggregation. Accounting is the existing
  `apex.research.backtest.net_strategy_returns`.
* **Untouched OOS** -- selection is frozen (and hashed) from validation windows only *before* the OOS window is read; OOS
  access is evaluation-only and logged; a locked OOS cannot be used for fitting/selection (registration refuses it).
* **Statistics** -- block bootstrap (existing `block_bootstrap_metric`), circular-shift permutation (same procedure and RNG
  use as the existing `permutation_test`, generalised to a sleeve), random-sign placebo, cost sensitivity (exactly linear in
  turnover, with breakeven), distribution and concentration checks. Multiple testing: Bonferroni (what APEX research used)
  or Holm, **taken from the preregistered plan**; family size = hypotheses preregistered up to and including this
  experiment (outcome-independent).
* **Decision** -- SUPPORTED / PARTIALLY_SUPPORTED / INCONCLUSIVE / REJECTED / INVALID, from preregistered sufficiency, primary
  and secondary criteria (unknown criteria fail closed). It describes the research question, not a trading action.
* **Drift** -- PSI (with a chi-square sampling-noise guard), KS, total variation, mean/variance shift, correlation change on
  features, regimes, signals, volatility, volume/liquidity, spreads (if quotes exist), model confidence and predictions.
  **Performance drift** uses the Phase 7 engine (rolling return / Sharpe / win rate / drawdown / trade frequency / cost
  drag vs a named baseline period) and reports both adverse and favorable deviations without a "failed" verdict.
* **Triggers / queue / worker** -- restart-safe JSONL queue; a *human-registered playbook* maps trigger types to
  experiment specs (the automation cannot invent a challenger); the worker preregisters and runs, never approves.
* **Shadow** -- SHADOW models get the same market history and produce hypothetical signals/trades into their own
  ledger; every record carries `portfolio_type = SHADOW`; no order/execution/broker code is imported by the research package.
* **Active-model manifest** -- immutable, hash-chained activation log (`activations.jsonl`). `PortfolioEngine(active_manifest=...)`
  rejects observations whose strategy/model version is not the manifest's (event `SIGNAL_REJECTED_INACTIVE_MODEL`).
* **Reproducibility** -- integrity hash over code version, dataset hash, feature sets, labels, config, seed, spec hash and
  artifact bundle; deep check re-executes in a scratch directory (no registry/OOS-log side effects) and compares result hashes.
* **Resource controls** -- runtime, dataset rows, candidate count, parallel jobs, memory (cooperative checks; failures become structured FAILED records).
* **Reporting categories** -- ACTIVE_PAPER / SHADOW / HISTORICAL_RESEARCH never mixed; research payload uses its own endpoint
  (`BASE44_RESEARCH_WEBHOOK_URL`), never the V1 or performance endpoints; research never depends on the dashboard.

## Operating it

Files live under one root (`GovernanceContext.open(root)`): `experiments.jsonl`, `datasets.jsonl`, `oos_locks.jsonl`,
`features.jsonl`, `model_versions.jsonl`, `activations.jsonl`, `research_events.jsonl`, `research_queue.jsonl`,
`artifacts/`, `runs/<experiment_id>/` (stage checkpoints + `report.md`), `shadow/`.

1. **Baseline (once).** `promotion.bootstrap_baseline(...)` registers APEX-V1 as the first FROZEN_ACTIVE version. V1 refits daily and
   has no fitted artifact, so its frozen *configuration* is stored content-addressed and that hash is its `artifact_hash`.
2. **Research.** `ExperimentRegistry.preregister(spec, created_by)` -> `ResearchRunner.run(id)` (or the worker via the queue).
3. **Verify.** `check_reproducibility(runner, id, deep=True)`.
4. **Shadow.** transition VALIDATED -> SHADOW, feed `ShadowRunner.record_bar` from the same data the active strategy sees.
5. **Gate.** `promotion.request_promotion(...)` -> PROMOTION_PENDING.
6. **Decide (human).** `promotion.approve(ctx, version, approver, reason, configuration_version, strategy_version, experiment_id)`.
7. **Rollback (human).** `promotion.rollback(ctx, strategy_id, to_version, approver, reason, configuration_version)`.

`scripts/run_research_worker.py` runs the queue in its own process; it honours the research schedule (never during market
hours unless `--force`).

**Phase 12-17's research factory / AI Council / vectorized accelerator do not add a second path into this lifecycle.** `apex.quant.research_factory.ResearchFactory.
submit()` is nothing more than a call to `registry.preregister(spec, created_by)` above -- same human-named requirement, same registry, same seven-step chain. A
Council-generated or drift-triggered hypothesis reaches this lifecycle exactly like a human-authored one; nothing in Phase 17 can preregister, validate, promote or
activate on its own, and `apex.ops.static_audit.research_factory_cannot_activate_models` / `research_council_cannot_activate_models_or_trade` /
`integration_cannot_submit_orders` prove none of that code can reach the activation or order-submission path.

**Phase 18's continuous-learning loop is the same story, one step further back.** A completed trade's diagnosis, pattern and hypothesis
(`apex.quant.trade_diagnosis`/`trade_patterns`/`adaptive_hypothesis`) can produce a `StrategyCandidate` (`apex.quant.strategy_candidate`) with an atomic diff, and
that candidate CAN create a new `ModelVersion` -- but only in `ModelState.RESEARCH`, the exact same starting state any hand-drafted version starts in. From
`RESEARCH` onward it is this SAME seven-step chain, unmodified: preregister, verify, shadow (`apex.quant.shadow_adaptive` drives the identical, unmodified
`ShadowRunner.record_bar`, still gated on `ModelState.SHADOW`), gate, and only an explicit human `approve()` can reach `FROZEN_ACTIVE`.
`apex.ops.static_audit.phase18_offline_modules_cannot_activate_models` / `phase18_lifecycle_modules_cannot_submit_orders_or_promote` prove neither the offline
learning modules nor `strategy_candidate`/`shadow_adaptive` (which legitimately read/write `ModelVersionRegistry` in `RESEARCH` state) can reach `promotion` or
order submission, and `tests/test_p18_governance_safety.py`'s end-to-end test asserts the active version is unchanged at every stage of this chain until that
final approval.

## What this does NOT provide (see the Phase 8 section of `intraday_v1_spec.md`)

Authentication of the approver (the approver is a named string, and the hash chain detects *edits*, not a whole chain
forged by someone with write access to the files), an orchestration loop that constructs the paper engine from the
manifest by default, handlers for EXECUTION_TEST / OPTIONS_RESEARCH, and a Base44 research endpoint.
