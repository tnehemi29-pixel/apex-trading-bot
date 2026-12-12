# APEX operator runbook

Paper trading and research only. Commands are `.venv-mac/bin/python scripts/<name>.py [--root DIR] ...`. Every procedure ends with a check you can run.

## Normal startup

1. `apex_diagnose.py` -- expect PASS (DEGRADED only for unset optional Base44 endpoints).
2. First time only: commit a clean tree, then `apex_governance.py register-baseline --approver <your name>`. Verify: `apex_governance.py validate` -> `VALID`.
3. `apex_paper.py startup-check` -- twelve `[PASS]`. (Use `--simulated` to rehearse offline.)
4. `apex_paper.py run` (add `--sessions N` only with `--simulated`). It recovers an unfinished session of today's date or starts a new one.
5. Check: `apex_paper.py status` shows `RUNNING`, the manifest `VALID`, a recent heartbeat.

If step 3 or 4 prints `STARTUP_BLOCKED`, do not work around it: fix the named reason code (see "Manifest failure", "Data outage", "Storage").

## Normal shutdown

The loop closes the day itself: at the last market cycle new entries stop, exits are processed, the books are reconciled, the evidence package is written, reports are
queued and the session becomes `CLOSED`. Verify: `apex_paper.py evidence SES-YYYYMMDD` -> `EVIDENCE OK`, and `apex_paper.py status` -> `CLOSED`.
To stop early: `apex_paper.py stop --actor <you> --reason <why>` (closes without the daily close steps; the next start carries the portfolio over).
Never kill the process during the close on purpose -- but if it dies, just run `apex_paper.py run` again: it recovers and finishes the close.

## Data outage

Symptoms: `DATA_QUALITY` audit records, session `DEGRADED`, `MARKET_DATA_OUTAGE`.
1. Nothing to do for a single asset: it is excluded until its data validates and gaps are backfilled. Entries on it wait.
2. Whole-provider outage: entries are blocked automatically; exits proceed under the frozen rules on the last data. Check the provider / network.
3. The session recovers by itself when data returns (`MARKET_DATA_RECOVERED`). Check: `status` -> `data_feed_status: HEALTHY`.
4. If the outage outlasts the session, the close still runs; the daily report shows fewer / stale updates.

## Manifest failure

Symptoms: `ACTIVE_MANIFEST_MISSING` / `_INVALID` at startup, or `MANIFEST_FAILURE` and a HALTED session mid-day.
1. `apex_governance.py validate` lists the failed checks (artifact hash, activation chain, configuration, feature set...).
2. Do NOT edit the activation log or artifact files by hand. If a file was damaged, restore it from backup; if the registry legitimately changed, an approval is needed.
3. To return to the frozen baseline: `apex_governance.py history` to find it, then a **rollback with a named approver** (see promotion procedure below).
4. Check: `validate` -> `VALID`, then `startup-check`. A HALTED session must be recovered or stopped before a new date can start.

## Accounting mismatch

Symptom: the close prints `reconcile_cash_and_equity` or `reconcile_orders_fills_positions` FAILED, session left `HALTED`, audit `SESSION_VALIDATION_FAILED`.
1. Read `<home>/evidence/<session>/accounting.json` (statement, each check with its difference) and `risk_events.json`.
2. Classify: a difference `<= 0.05` cannot fail; larger means a real defect or a damaged store. Compare `paper_fills.csv` / `paper_orders.csv` with the engine snapshot
   (`apex_paper.py recover` reruns validate -> reconcile).
3. Do not force-close. Fix the cause (restore the damaged store from backup, or file a defect), then `apex_paper.py recover`; when it reconciles, `run` finishes the close.
4. The failed session's evidence stays as the record; the next trading date will not start over an unresolved session.

## Risk halt (entries stopped, exits continue)

1. `status` shows the halt reason (`MAX_DAILY_LOSS` / `MAX_PORTFOLIO_DRAWDOWN`). The session keeps running exits-only and closes normally.
2. Review the drawdown. To resume trading: `apex_paper.py run --resume-halt <you> "<reason>"` (audited as `RISK_HALT ... RESUMED`). Halts never clear on their own.

## Research failure

1. `apex_research.py status` / `queue`. A worker that died leaves its task RUNNING; a fresh worker start recovers it from verified checkpoints
   (`worker_events.jsonl`, decision `RESUME`, `ALREADY_COMPLETE` or `FAIL_AMBIGUOUS_CHECKPOINT`).
2. A live-looking worker with a fresh heartbeat is refused ("a live worker is never started twice"); if you are SURE the old process is dead, start with takeover.
3. `FAIL_AMBIGUOUS_CHECKPOINT`: inspect the corrupt checkpoint file, then `operator_reset_task` (invalid files are quarantined, never deleted) and requeue.
4. Research failures never affect paper trading. `OPTIONS_RESEARCH` experiments fail with `UNAVAILABLE` by design.
5. At each close a `research_integrity` WARN names any altered research record; investigate, it does not block paper.

## Promotion and rollback (human only)

Gate a candidate through the research workflow, then `PromotionWorkflow.approve(candidate, "<your name>", "<reason>", "<config version>", "<strategy version>")`. It takes effect
on the next session and requires a clean tree. Rollback: `PromotionWorkflow.rollback("APEX-V1", "apex-v1-ensemble", "<your name>", "<reason>", "CFG-V1-BASELINE")`. Check
`apex_governance.py history` (BASELINE, PROMOTION, ROLLBACK are all kept). A promoted non-V1 model needs a signal factory (see Limitations) or startup will block.

## Storage failure

`STORAGE_UNAVAILABLE_OR_CORRUPT` at startup, or a HALTED session with `SYSTEM_FAILURE` from storage. Free disk / fix permissions, then `recover`; a torn final line is repaired
automatically, a corrupt line elsewhere is an integrity error -- restore from backup rather than editing.

## Base44 unavailable

Nothing to do; jobs queue and retry at each close. To force: they are delivered by the next `run` close. Check `<home>/ops/sync_queue.jsonl` (pending count) and `status` -> `base44`.

## Release check

Commit everything (clean tree), then `apex_governance.py release-check --run-tests --version apex-rc-N`. `READY_FOR_CONTINUOUS_PAPER` writes `<home>/releases/apex-rc-N.json`;
`RELEASE_BLOCKED` lists the failing gates. After any change -- even a comment -- a NEW candidate is required; `apex_governance.py release-verify apex-rc-N` says whether a saved
candidate is still valid.

## Prospective deployment (first time only)

Commit everything, run `release-check --run-tests --version apex-rc-N`, then in the deployment home `apex-paper preflight --release apex-rc-N` and
`apex-paper deploy --approver YOUR_NAME --reason "..." --release apex-rc-N`. Check `apex-paper prospective-status` shows the deployment id, `first_eligible_session_date` and
`prospective_locked True`. A blocked preflight prints each failing check with its code and registers nothing; fix the cause and run it again. Deploying twice for the same release is a no-op;
a different release needs a new home.

## Daily prospective operation

Start `apex-paper run` before the open (cron / launchd, one line per trading day, e.g. `25 9 * * 1-5  cd /path/to/apex && scripts/apex_paper.py run`); it waits for the open, trades to the
close and finalizes the evidence. Verify afterwards: `apex-paper validate SES-YYYYMMDD` (every line PASS), `apex-paper validate --continuity`, `apex-paper prospective-status`
(no blocking incident). Never trade by hand, suppress a trade, edit a ledger, or start a session any way other than `apex-paper run`.

## Startup blocked in a prospective home

`SESSION = NOT_STARTED` and a `startup_gate` incident. Read the reason codes (`apex-paper startup-check`). `OPEN_CRITICAL_INCIDENT`: review the incident, then
`apex-paper incident resolve INC-... --by NAME --resolution "what you verified"`. `RELEASE_INTEGRITY`: the commit or tree differs from the deployment; restore the deployed commit. `CONTINUITY_BROKEN`: `apex-paper validate --continuity` names the break. Never bypass.

## Critical incident / halted session

The close left the session HALTED with a CRITICAL incident; evidence is in `<home>/prospective/halts/`. Check the accounting statement (`reconciliation.json`), decide whether it is an
implementation bug, a data issue or an operational issue, record the finding with `incident resolve`, and only then start the next session. Do not repair the session's records; if a number
was wrong, record a correction with `apex-paper correct SESSION --description ... --by NAME`. Verify with `apex-paper validate --continuity`.

## Alerts

An alert names one of the nine operational kinds and opens an incident. Ordinary trading losses raise nothing. To turn a kind off, set it to false in `<home>/prospective/alerts_config.json` (`{"enabled": {"DATA_STALE": false}, "severity": {...}}`); a disabled kind records neither the alert nor its incident, so switch off only what you monitor another way. Halts and accounting failures at the close open their own CRITICAL incident regardless.

## Strategy change request

Not a runbook item: it starts a new preregistered experiment (research workflow) and ends, if it ever does, with a new frozen active manifest and a new deployment. The locked prospective sample is not used to tune anything.

## Disabling a Phase 12-17 integration

Each one has its own kill switch (`apex.quant.integration.IntegrationConfig`); flip the one you want off and redeploy on a new release candidate -- there is no live
toggle, matching every other configuration change in this system. Disabling one never touches the active strategy, model or risk limits (`apex-paper validate` and
`apex-paper status` are unaffected either way). To confirm what was actually running for a given session, read its `integration_config_version` from
`session_manifest.json` in its evidence package, or `GET /api/v1/apex/session`.

## A Phase 17 integration is failing

Check `prospective/integration_health.jsonl` (a registry separate from the paper engine's own health) and `apex-paper incident list` -- a Phase 17 failure always
records an incident against the specific sub-component (`event_projection`, `target_weight_shadow`, `research_triggering`, ...) and never halts or blocks the
session; the trading day continues and closes normally either way. If a specific integration is misbehaving, disable just that flag (see above) rather than the
whole set. The AI Council and the vectorized accelerator never run inside the paper process at all -- a problem there (`apex/quant/research_workflow.py`) cannot
affect a running session by construction, only the separate, offline investigation.
