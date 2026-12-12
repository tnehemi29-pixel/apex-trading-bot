# APEX-INTRADAY-V1 — Frozen Architecture Specification

**This document freezes the continuous intraday engine's architecture and
binding constraints, updated once per phase as each is delivered**,
mirroring the discipline `research/prospective_v1_spec.md` established for
APEX-V1 before its first prospective trading day. Originally anchored at
the commit that added this document and `apex/intraday/` Phase 1.

## Version

**APEX-INTRADAY-V1** — a new, independently versioned engine. It does not
replace, modify, or share mutable state with **APEX-V1** (the existing
once-per-day strategy, unchanged) or **APEX-OPTIONS-V1** (independently
versioned). Per the originating request's Section 31: "Do not overwrite
previous versions."

## What problem this engine exists to answer

Per the originating request's Section 33 (restated here as the binding
research question, not to be assumed true in either direction):

> Does continuously monitoring the market and selectively entering/exiting
> throughout the trading session improve APEX's risk-adjusted paper-trading
> performance compared with the existing once-daily system, after realistic
> trading costs?

The answer comes only from prospective evidence gathered after the full
engine is operational (Section 30/29 of the originating request) — not
assumed, not backtested-and-declared, and not adjusted mid-flight based on
how early results look.

## Binding constraints (apply to every phase, restated so no later phase
## can silently drift from them)

- **Paper trading only.** No live-money brokerage endpoint, credential, or
  code path exists anywhere in this engine, at any phase.
- **APEX-V1 is never modified by this project.** The once-daily job
  (`scripts/prospective_daily_job.py` and everything it imports) continues
  to run exactly as before; nothing in `apex/intraday/` is imported by it,
  and nothing in `apex/intraday/` modifies APEX-V1's ledger, equity curve,
  or strategy logic.
- **Higher trade frequency is not treated as higher quality.** "NO TRADE"
  is a valid, expected, and frequently-correct outcome of every evaluation
  cycle. No phase may optimize for trade count.
- **No parameter of an already-validated strategy is changed because
  intraday results look poor (or good).** Any strategy change is a new,
  separately pre-registered, separately validated hypothesis — the same
  no-retroactive-modification discipline `prospective_v1_spec.md` already
  established for V1, extended here to the intraday engine.
- **Phases are implemented in order, one at a time**, per the originating
  request's Section 34. After each phase: run the full test suite,
  confirm existing daily (APEX-V1) functionality is unaffected, and only
  then proceed.
- **The daily model and any future intraday model are separately
  validated.** A model or feature validated on daily bars is not assumed
  valid on intraday bars (originating request Section 17) — this applies
  from the moment any actual signal logic is added (Phase 4+), not to
  Phase 1.

## Phase plan and status

| Phase | Scope (originating request section) | Status |
|---|---|---|
| 1 | Event-driven scheduler | Delivered — `apex/intraday/market_calendar.py`, `events.py`, `config.py`, `scheduler.py` |
| 2 | Intraday data ingestion | Delivered — `apex/intraday/bar.py`, `options.py`, `data_config.py`, `validation.py`, `freshness.py`, `cache.py`, `store.py`, `latency.py`, `providers/`, `engine.py` |
| 3 | Signal state tracking | Delivered — `apex/intraday/signal_events.py`, `position_state_machine.py`, `strategy_gate.py`, `signal_state.py`, `opportunity.py`, `options_state.py`, `signal_store.py` |
| 4 | Continuous entry engine | Delivered — `apex/intraday/order.py`, `execution_model.py`, `capital.py`, `entry_events.py`, `entry_engine.py`, `entry_store.py` |
| 5 | Continuous exit engine | Delivered — `apex/intraday/position_registry.py`, `exit_events.py`, `exit_engine.py`, `exit_store.py`, plus additive extensions to `position_state_machine.py`, `capital.py`, `entry_engine.py` |
| 6 (original numbering) | Paper execution | Superseded — both entry- and exit-side simulation were already fully delivered as part of Phase 4/5 themselves. |
| 6 (as actually requested) | Portfolio Risk Engine & Continuous Orchestration | Delivered — `apex/intraday/portfolio_state.py`, `position_risk.py`, `risk_engine.py`, `capital_allocator.py`, `reconciliation.py`, `portfolio_events.py`, `portfolio_engine.py`, `portfolio_store.py`, `daily_snapshot.py`, plus additive extensions to `capital.py`, `position_registry.py`, `entry_engine.py`. The originating request reused "Phase 6" for something unrelated to the original 10-phase plan's slot 6 (already superseded above) -- both are recorded here rather than silently renumbering either. |
| 7 (original numbering) | Intraday logging | Not started (the persistence tables Phases 4-6 wrote already log every entry, exit, order, fill, snapshot and event) |
| 7 (as actually requested) | Performance Attribution & Research Evaluation | **Delivered this commit** — new package `apex/performance/` (analytics, attribution, drawdown, benchmark, uncertainty, costs/waterfall, efficiency, events, provenance, report, daily section, dashboard data, Base44 sync), plus accounting fixes and additive schema extensions to the Phase 4-6 modules (see the Phase 7 section). Same renumbering note as Phase 6: both meanings of "Phase 7" are recorded rather than silently merged. |
| 8 (original numbering) | Risk safeguards (overtrading limits, Section 28) | Superseded by Phase 6's formal RiskEngine/halt mechanism above |
| 8 (as actually requested) | Continuous Research, Experiment Registry & Controlled Model Evolution | **Delivered this commit** — new package `apex/research_lab/` (see `research/model_governance_spec.md`), plus small additive changes to `apex/intraday/portfolio_engine.py` / `portfolio_events.py` and one key in the Phase 7 payload. Same dual-numbering note as Phases 6/7. |
| 9 | Dashboard integration | Not started |
| 10 | Prospective validation (30/60/90/180/252-day evaluation, Section 30) | Not started — cannot begin before Phase 9 is complete and the engine has run prospectively |

## Phase 1 scope (this commit)

Delivered — pure scheduling and market-session classification, no data
ingestion, no signal evaluation, no trading:

- `apex.intraday.market_calendar`: `MarketSession` (PRE_MARKET / REGULAR /
  POST_MARKET / CLOSED) and `classify_session()`, backed by
  `pandas_market_calendars`' NYSE (`XNYS`) calendar — correctly handles
  holidays and early closes (e.g. the day after Thanksgiving) without a
  hand-maintained holiday list. Nothing in the codebase had any
  market-hours awareness before this (the once-daily job simply runs
  whenever its external scheduler fires, with no internal check).
- `apex.intraday.events`: the full `EventType` taxonomy from the
  originating request's Section 2/22 (only `MARKET_OPEN`, `MARKET_CLOSE`,
  and `TIME_BASED_EVALUATION` are constructed by Phase 1; the rest — new
  bar, signal change, regime transition, data staleness, etc. — are
  reserved names for later phases) and the `Event` record shape.
- `apex.intraday.config`: `IntradayConfig` — evaluation frequency
  (1/5/15/30 min, hourly, or daily, per Section 2), trading-session scope
  (defaults to REGULAR only, per Section 4), and calendar selection.
  **Default evaluation frequency is 15 minutes**, not 1 minute — a
  deliberately conservative choice per Section 2 ("appropriate to the
  available data quality"), since the only data provider today
  (`YFinanceProvider`) is explicitly documented as research-grade, with
  delayed and rate-limited intraday data. This default should be
  reassessed, not assumed correct, once Phase 2 (intraday data ingestion)
  exists and real data quality can be measured.
- `apex.intraday.scheduler.IntradayScheduler`: a pure `tick()` step
  function (fully unit-testable via an injected clock, no real
  `time.sleep` or live feed required) plus a deliberately trivial
  `run_forever()` polling wrapper — event-driven in the sense the
  originating request requires (Section 2: "do not simply execute the
  entire system continuously in a tight CPU loop"), not a busy-loop.

Explicitly **not** part of Phase 1: any data fetch, feature calculation,
regime detection, signal generation, entry/exit logic, risk engine,
portfolio engine, or order submission. `run_forever()` has nothing to call
yet beyond logging that an event occurred — wiring it to Phase 2+ logic is
future work.

## Phase 2 scope (this commit)

Delivered — reliable, validated, timestamped intraday data ingestion for
both underlying ETF/fund data and options-chain data, with no signal
evaluation, entry/exit logic, or trading of any kind:

- `apex.intraday.bar` / `options`: `Bar`, `Quote`, `BarInterval`, and
  `OptionQuote` data models (Section 4/5/12). Every bar and quote carries
  both `market_timestamp` (when the data actually occurred) and
  `received_timestamp` (when APEX observed it), kept permanently separate
  per Section 12 so latency is measurable and look-ahead is structurally
  harder to introduce by accident.
- `apex.intraday.providers.base`: `MarketDataProvider` and
  `OptionsDataProvider` ABCs (Section 1), mirroring the existing
  `apex.data.providers.base.DataProvider` / `apex.execution.broker.base.
  Broker` pattern. `providers/yfinance_market_data.py` and
  `providers/yfinance_options.py` are the only implementations. **Known,
  stated limitation:** yfinance's options-chain scrape does not expose
  delta/gamma/theta/vega — `OptionQuote.delta/gamma/theta/vega` are always
  `None` from this provider. APEX does not compute Greeks independently as
  a substitute (Section 5: "do not substitute theoretical prices... flag
  it rather than inventing values") — a future provider with real Greeks
  data can populate those fields; this one cannot and does not pretend to.
  Similarly, yfinance provides no live bid/ask for underlyings through this
  API — `Quote.bid`/`Quote.ask` are always `None` from
  `YFinanceMarketDataProvider`; `last` is derived from the most recent
  1-minute bar's close instead of a fabricated quote.
- `apex.intraday.validation`: `validate_bars()` (chronological order,
  duplicate/out-of-order timestamps, OHLC consistency, non-negative
  price/volume, bid<=ask, gap detection) and `validate_option_quote()` /
  `validate_chain()` (strike, call/put, expiration, bid<=ask, duplicate
  contracts) — Section 7. Fails closed: `apex.intraday.engine` refuses to
  cache or store a batch that fails validation (errors), while a
  warning-only result (e.g. a suspected missing-bar gap) still gets
  ingested, exactly mirroring `apex.execution.portfolio_export_validation`'s
  existing errors-block/warnings-don't discipline (kept as an independent,
  local implementation rather than a cross-layer import, since the data
  layer should not depend on the execution layer).
- `apex.intraday.freshness`: staleness judged relative to each bar's own
  interval (a multiplier of the interval, not one fixed threshold) —
  Section 6.
- `apex.intraday.cache.BarCache`: per-ticker rolling bar history + latest
  quote, so the engine only ever asks a provider for bars newer than the
  last cached timestamp — Section 8.
- `apex.intraday.store`: CSV-backed persistence with write-time dedup
  (by ticker/interval/market_timestamp for bars, option_symbol/
  market_timestamp for option quotes) — Section 14. Deliberately a plain
  CSV ledger, matching `apex.execution.prospective_ledger`'s existing
  convention, rather than a new database dependency.
- `apex.intraday.latency.LatencyTracker`: rolling
  received_timestamp-minus-market_timestamp statistics per ticker —
  Section 13.
- `apex.intraday.engine.MarketDataEngine`: the orchestration layer.
  `poll()` is a single non-blocking pass over the configured universe,
  analogous to `IntradayScheduler.tick()` — it never sleeps; a ticker
  whose provider calls are currently backing off is simply skipped until
  its backoff window elapses (Section 11, bounded exponential backoff,
  `unhealthy_after_failures` threshold before `PROVIDER_DISCONNECTED` is
  emitted, `PROVIDER_RECONNECTED` on the first subsequent success).
  `recover()` implements restart recovery (Section 15): on startup, finds
  the last stored timestamp per ticker and backfills everything since
  then rather than silently starting from "now." `subscribe()` exposes
  the incremental feature-update hook (Section 9, `on_new_bar`) — no
  feature computation happens in this module; it is purely the plumbing a
  future feature engine (Phase 3+) attaches to.
- `apex.intraday.events`: extended with `PROVIDER_DISCONNECTED`,
  `PROVIDER_RECONNECTED`, and `QUOTE_CHANGE` (not anticipated by Phase 1's
  original taxonomy); `NEW_BAR`, `DATA_STALE`, and `DATA_INVALID` moved
  from "reserved" to "implemented."
- `apex.intraday.data_config.DataConfig`: **default bar interval is 5
  minutes** (Section 2's "conservative interval appropriate to the
  available data quality"), since yfinance's 1-minute history is only
  available for ~7 days. Kept as a separate config from Phase 1's
  `IntradayConfig` (scheduler cadence) since bar granularity and
  evaluation cadence are distinct concerns — a 15-minute evaluation
  cadence can be built on top of 5-minute bars.

Explicitly **not** part of Phase 2: no feature computation beyond the
`subscribe()` plumbing, no regime detection, no signal generation, no
entry/exit logic, no risk or portfolio engine, no order submission of any
kind (paper or otherwise), and no change to `apex.intraday.scheduler`
(Phase 1) — this module's events are constructed in the same vocabulary
so a future phase can dispatch both through one loop, but that wiring
itself is deferred.

**Known limitations to reassess in later phases, not fixed now:**
`store.last_bar_timestamp()` reads and parses the entire CSV on every call
(fine at today's scale — one ticker/interval per file, days of 5-minute
bars — but not built for years of tick-level history); yfinance intraday
data is delayed and rate-limited by Yahoo, not a true real-time feed, so
measured latency numbers reflect Yahoo's delay plus APEX's polling cadence,
not wire latency; and the options chain has no intraday history at all
(each `get_chain()` call is a live snapshot) — there is no historical
options backtesting capability here, by design (Section 5 prohibits
inventing historical prices to fill that gap).

## Phase 3 scope (this commit)

Delivered — signal state tracking, idempotency, debouncing, the position
and opportunity-lifecycle state machines, and persistence/recovery for all
of it. **No new predictive feature, entry rule, or exit rule was added.**
Every eligibility decision Phase 3 makes reuses APEX-V1's own existing
gate verbatim:

- `apex.intraday.strategy_gate.evaluate_strategy_eligibility()` calls the
  exact same regime-gate-plus-sizing computation
  `apex.execution.signal_to_order.run_signal_to_order()` uses, at the
  exact same production parameter values
  `scripts/prospective_daily_job.py` configures
  (`QUALIFYING_REGIMES = {"Bull / Low Vol"}` — narrower than
  `signal_to_order.py`'s own module-level `BULL_REGIMES` default — and
  `SIZING_FN = partial(volatility_target_sizing, target_annual_vol=0.05,
  max_leverage=0.5, min_confidence=0.05)`). **Known, deliberate
  limitation:** those two values are copied into `strategy_gate.py` by
  hand rather than imported from the daily job script, because Phase 3
  must not modify or add a dependency on that frozen file; if V1's
  production configuration is ever changed (itself requiring a new
  pre-registered strategy version), this copy must be updated by hand —
  it is not automatically kept in sync.
- `apex.intraday.signal_state.SignalStateEngine` is the only place a
  ticker's signal/confidence/regime/position state is tracked
  (`SignalObservation` in, `SignalState` + events out). It classifies
  every change (`SIGNAL_INITIALIZED` / `_UNCHANGED` / `_STRENGTHENED` /
  `_WEAKENED` / `_REVERSED`, `CONFIDENCE_INCREASED` / `_DECREASED`,
  `REGIME_CHANGED`), enforces look-ahead safety (rejects any observation
  where `market_timestamp > evaluation_timestamp` as `LOOKAHEAD_VIOLATION`,
  state untouched), flags stale-data observations (`DATA_STALE`, mirroring
  Phase 2 section 6 at this layer), and only ever calls
  `evaluate_strategy_eligibility()` — never a new rule — to decide
  `ENTRY_CANDIDATE` (from FLAT) or `EXIT_CANDIDATE` (from an open
  position). The only validated exit trigger APEX-V1 actually has is that
  same eligibility check no longer holding; there is no separate
  stop/target/holding-period rule to reuse, so none is invented.
- **Idempotency** (section 7/8): a deterministic SHA-256 fingerprint over
  ticker/timestamp-bucket/signal/regime/model-version/strategy-version
  (deliberately excluding position_state — an early bug caught in testing:
  including it made a resent, otherwise-identical observation fail to
  match its own prior fingerprint once processing had already changed the
  position state, exactly the "duplicate processing" case section 7
  requires catching). An exact fingerprint match against the prior
  processed observation is a no-op: no new event, no new signal version,
  no repeated `ENTRY_CANDIDATE`.
- **Debouncing** (section 9): `SignalStateConfig.debounce_confirmations`
  (default 2) requires that many *consecutive* qualifying evaluations
  before promoting FLAT to `ENTRY_CANDIDATE` — explicitly labeled
  infrastructure-level filtering, not a strategy rule (section 29): it
  changes when a candidate is recognized, never whether the underlying
  strategy considers the position justified.
- **Hysteresis** (section 10):
  `apex.intraday.signal_state.evaluate_with_hysteresis()` is a standalone,
  optional research primitive with separate entry/exit thresholds. Not
  wired into `SignalStateEngine` or `strategy_gate.py` anywhere — APEX-V1
  has no hysteresis concept in its frozen definition, so activating this
  in the production path would itself be an unvalidated strategy change.
- `apex.intraday.position_state_machine`: explicit `PositionState` enum
  (`FLAT` / `ENTRY_CANDIDATE` / `PENDING_PAPER_ENTRY` / `LONG` / `SHORT` /
  `OPTIONS_POSITION` / `EXIT_CANDIDATE` / `PENDING_PAPER_EXIT` / `CLOSED` /
  `ERROR`) with an explicit, enforced transition graph — rejects the
  spec's own example (`CLOSED` -> `PENDING_PAPER_EXIT`) and the additional
  example added during design (`LONG` -> `ENTRY_CANDIDATE`, no
  add-to-position support) via `InvalidTransitionError`.
- `apex.intraday.opportunity`: `OpportunityCandidate` lifecycle
  (`DETECTED` -> `VALIDATING` -> `APPROVED` -> `EXECUTED` -> `CLOSED`,
  with `REJECTED`/`EXPIRED` reachable from any non-terminal stage) with
  the exact `RejectionReason` vocabulary from section 14; `rank_candidates`
  ranks by `abs(signal) * confidence` only — a transparent, non-learned
  combination of two already-existing model outputs, explicitly not a new
  ranking model (section 13); `OpportunityEngine.sweep_expired()`
  implements TTL expiration (section 15, default 900s, an unvalidated
  infrastructure default per section 29); `build_trace()` assembles the
  full signal-to-trade traceability record (section 18).
- `apex.intraday.options_state.OptionsStateTracker`: per-contract state
  separate from the underlying's `SignalState` (section 17). An
  underlying signal change only flags associated option positions as
  `needs_reevaluation` — it does not decide what that re-evaluation
  concludes, since no options entry/exit logic exists to reuse yet.
- `apex.intraday.signal_store`: CSV-backed persistence for all five
  entities section 21 names (SignalEvents, SignalSnapshots,
  OpportunityEvents, PositionStateChanges, SignalVersions), reusing
  Phase 2's `append_dedup` helper (made public in this commit —
  `apex.intraday.store._append_dedup` -> `append_dedup`, a pure rename,
  no behavior change, covered by Phase 2's existing passing tests).
  `latest_snapshot_per_ticker()` is the restart-recovery primitive
  (section 23): a fresh `SignalStateEngine.load_state()` call per ticker
  resumes exactly where the last persisted snapshot left off, never
  assuming a restart means flat. `SignalStateEngine.reconcile()` is the
  state-mismatch check (section 24): comparing the in-memory cache against
  a reloaded persisted view; this method only detects a mismatch, since
  deciding which copy is authoritative needs the portfolio/paper-account
  state Phase 3 does not own (Phase 6/8).
- **Not part of Phase 3, deliberately:** no dashboard UI (Phase 9), no
  paper execution (Phase 6, so `PENDING_PAPER_ENTRY`/`PENDING_PAPER_EXIT`
  are never actually entered by this phase's own code), no risk/portfolio
  engine (Phase 8, so `EntryContext.portfolio_allows_entry`/
  `liquidity_ok` are caller-supplied booleans with permissive defaults,
  not computed here), and no options entry/exit logic (only state
  tracking).

## Phase 4 scope (this commit)

Delivered — the first phase authorized to create a paper position.
Turns a Phase 3 `ENTRY_CANDIDATE` into a simulated fill (or a recorded
rejection), entirely within a new, self-contained simulated paper
portfolio. **No new predictive model, entry rule, exit rule, or sizing
formula was added.**

- **No formal "Risk Engine" or "Portfolio Engine" exists in APEX-V1 to
  defer to**, despite the originating request's framing ("the existing
  Risk Engine and Portfolio Engine retain veto authority") — the daily job
  has no separate risk/portfolio module, only the regime gate and sizing
  function already reused by `apex.intraday.strategy_gate` (Phase 3) and
  the per-ticker leverage cap already baked into `SIZING_FN`. Phase 4 does
  not invent a multi-factor Risk Engine (drawdown, portfolio volatility,
  correlated exposure, sector/asset-class concentration, "portfolio heat")
  to fill that gap — see `entry_engine.py`'s module docstring and its
  `_check_portfolio`-equivalent logic (`EntryEngine.evaluate`'s portfolio-
  check block) for exactly what is checked instead: hard, configurable,
  infrastructure-only safety caps (max open positions, max dollars per
  position, max % of equity, max % of average volume), each restated
  independently of the strategy's own values as defense in depth, not as
  new strategy parameters.
- `apex.intraday.order`: `OrderStatus` (`CREATED` through `ERROR`) with
  an explicit, enforced transition graph mirroring
  `apex.intraday.position_state_machine`'s pattern; `PaperOrder`/`Fill`
  with quantity-weighted-average fill tracking (section 14).
- `apex.intraday.execution_model`: `simulate_fill()` -- entirely local
  simulation, **never** calls `apex.execution.broker.alpaca_paper.
  AlpacaPaperBroker` or any real API (seeing the module docstring for
  why mixing the continuous engine's far more frequent evaluations into
  APEX-V1's real Alpaca paper account would contaminate that account's
  track record). Frozen default assumption: `AGGRESSOR` (cross the
  spread) -- the conservative choice, per section 12's "the active
  assumption must be part of the frozen prospective configuration."
  Fee rate (5 bps) is `scripts/prospective_daily_job.py`'s own
  `COST_BPS`, reused verbatim, not a new number. A `contract_multiplier`
  parameter (100 for options, 1 for ETFs) keeps quoted per-contract
  premiums honest while still scaling fees/slippage/cash correctly --
  caught and fixed during development, see below.
- `apex.intraday.capital.PaperPortfolioLedger`: a fully separate simulated
  cash/position ledger (never touches `apex.execution.prospective_ledger`,
  APEX-V1's real ledger). `reserve()` is a single atomic call that checks
  available cash and commits in the same step (section 19) -- this
  codebase has no threads or async code anywhere, so today nothing can
  actually interleave between "check" and "commit," but the design is
  what would also make it safe if that ever changed.
- `apex.intraday.entry_engine.EntryEngine`: the 15-step pipeline (section
  2) -- candidate/order freshness, signal re-check against the *current*
  `SignalState` (never the candidate's stale snapshot), duplicate-
  candidate and duplicate-order guards, position check (no add-to-
  position, since V1's frozen strategy has none), sizing via
  `apex.intraday.strategy_gate.APEX_V1_SIZING_FN` (the same function
  Phase 3 already uses, not a new formula), hard safety caps, liquidity
  checks (spread + an absolute minimum volume floor, plus options-
  specific open-interest/DTE/spread/quote-age checks and contract-
  stability enforcement per section 21), capital reservation, simulated
  execution, and `EntryAuditRecord` construction (section 22's full
  field list). Performs no disk I/O itself, matching Phase 3's engines;
  `apex.intraday.entry_store` is the caller's persistence layer.
- `apex.intraday.entry_store`: CSV persistence for PaperOrders, PaperFills,
  ExecutionEvents, CapitalReservations, and the intraday engine's **own**
  TradeLedger -- entirely separate from `apex.execution.
  prospective_ledger`. EntryCandidates and PositionState are Phase 3's
  OpportunityEvents/PositionStateChanges tables, reused rather than
  duplicated.
- Additive extensions to already-delivered Phase 3 modules (all backward-
  compatible, all existing Phase 3 tests still pass unmodified except two
  direct `SignalState(...)` constructions that needed the new required
  field): `SignalState` gained `previous_forecast_vol`/
  `current_forecast_vol` (Phase 3 never persisted forecast_vol, but
  Phase 4's signal re-check needs it to re-derive eligibility -- a gap
  only surfaced once Phase 4 tried to use it); `RejectionReason` gained
  `INSUFFICIENT_CAPITAL`, `SIGNAL_REVERSAL`, `MARKET_CLOSED`;
  `OpportunityCandidate` gained `asset_class`/`option_symbol` (both
  defaulted, no existing call site needed changes).

**Three bugs caught and fixed during development, worth recording:**

1. Sizing was computed off `PaperPortfolioLedger.equity({candidate.ticker:
   bar.close})` -- but `equity()` needs a mark price for *every* held
   ticker, and this call site only ever supplied one. For a portfolio
   already holding an unrelated position, that silently marked the other
   position to $0, understating equity. Fixed by sizing off cash alone
   (a conservative simplification, not a subtly wrong number) until a
   real mark-price feed for every held ticker exists (Phase 8).
2. The entry-validity liquidity check compared the (already-sized, already
   volume-capped) order quantity against `bar.volume * max_pct_of_avg_volume`
   -- the same cap sizing had already applied, making the check almost
   always vacuously true. Added a separate, independent absolute-volume
   floor (`min_bar_volume`) so a genuinely too-thin instrument is rejected
   outright rather than silently resized down to something technically
   compliant.
3. `simulate_fill` computed fees/slippage on `execution_price * quantity`
   with no concept of an options contract multiplier -- for an options
   candidate, `quantity` is contracts, not shares, so fees would have been
   understated by 100x. Added an explicit `contract_multiplier` parameter
   used only for notional-based figures, never for the quoted price
   itself.

Explicitly **not** part of Phase 4: no exit logic of any kind (Phase 5),
no dashboard UI (Phase 9), no multi-factor Risk/Portfolio Engine (no such
component exists in APEX-V1 to build one against), and no true concurrent/
multi-process execution (nothing in this codebase runs entry evaluation
concurrently today).

## Phase 5 scope (this commit)

Delivered -- validates and executes the `EXIT_CANDIDATE` position_state
Phase 3's `SignalStateEngine.process()` already produces. **Phase 5 does
not re-derive "should this position exit" from scratch** and adds no new
exit rule: Phase 3 already re-checks `apex.intraday.strategy_gate.
evaluate_strategy_eligibility` against the current signal every cycle and
transitions an open position to `EXIT_CANDIDATE` the moment eligibility is
lost (no debounce, unlike entries -- an intentional Phase 3 asymmetry).
`ExitEngine` handles everything after that: freshness/duplicate/data/
position-integrity validation, options-specific checks, simulated
execution (the exact same `apex.intraday.execution_model` Phase 4 uses),
capital/quantity release, realized-P&L bookkeeping, and position-state
advancement.

- **`ExitReason` vocabulary, honestly scoped:** `SIGNAL_REVERSAL`,
  `REGIME_CHANGE`, and `ELIGIBILITY_LOST` are the only reasons this
  module's real strategy-exit path ever constructs (reusing fields Phase
  3 already computed -- `signal_change`'s sign flip, `regime_changed` --
  rather than re-deriving a classification). `STOP_CONDITION`,
  `PROFIT_TARGET`, and `TIME_EXIT` are defined in the taxonomy (the spec
  requires the vocabulary exist) but **never constructed anywhere in this
  codebase** -- APEX-V1 has no stop-loss, profit-target, or holding-period
  rule to reuse, and inventing one would be exactly the "new exit rule"
  this phase is instructed not to add (spec sections 5, 34). `DTE_EXIT`
  and `LIQUIDITY_EXIT` **are** real and constructed: they mirror the
  identical infrastructure safety floors `apex.intraday.entry_engine`
  already enforces on the way in (`option_min_dte_days`,
  `option_min_open_interest`, `max_spread_fraction`), applied
  symmetrically on the way out -- not a new rule, the same rule's exit
  side.
- **"Emergency/risk condition" (priority tier 3), honestly scoped:**
  reuses `apex.execution.anomaly_check.DAILY_PNL_PCT_THRESHOLD` verbatim
  (not a new number), generalized from the whole account to one position's
  unrealized-P&L-as-a-fraction-of-cost-basis. Strictly **diagnostic** --
  attached to the `EXIT_EVALUATED` event's data every cycle, never forces
  or blocks an exit by itself, matching `detect_equity_anomaly`'s own
  "flagged, not blocked" philosophy. No multi-factor Risk Engine
  (drawdown, portfolio volatility, correlated exposure) was built --
  none exists in APEX-V1 to build one against (same honest gap Phase 4
  already documented).
- `apex.intraday.position_registry.PositionRegistry`: **fills a real gap
  in Phase 4**, not a change to any entry decision -- Phase 4's
  `PaperPortfolioLedger.positions` was only `{ticker: quantity}`, with no
  entry price/signal/timestamp/cost-basis retained anywhere queryable.
  Phase 5 needs that attribution for realized P&L, holding period, and
  signal-at-entry-vs-exit (spec sections 17, 19), so `EntryEngine` gained
  an optional `position_registry` collaborator (mirroring how it already
  took an optional `opportunity_engine` in Phase 4) that records this the
  moment a fill confirms -- bookkeeping of what was already decided, not a
  change to the decision.
- `apex.intraday.capital.PaperPortfolioLedger` gained `QuantityReservation`
  / `reserve_quantity()` / `release_quantity()` / `finalize_exit()` --
  the exit-side analog of entry's cash reservation (spec section 23's
  concurrent-exit race: "position=100 shares, Exit A requests 100, Exit B
  requests 100" cannot both succeed, for the identical atomicity reason
  cash reservation already prevents double-spending). Capital/position
  released only on confirmed fill, never on a mere request (section 24).
- `apex.intraday.position_state_machine.PositionState` gained
  `PARTIALLY_CLOSED` (a partial exit fill that didn't zero the position).
  Reusing the *coarse* position-state model established in Phase 3/4
  (`EXIT_CANDIDATE` -> `PENDING_PAPER_EXIT` -> `CLOSED`/
  `PARTIALLY_CLOSED`) rather than adding the spec's finer-grained
  `EXIT_VALIDATING`/`EXIT_APPROVED`/`EXIT_SUBMITTED`/`EXIT_PENDING` as
  new PositionState members: that granularity is already the reused
  `apex.intraday.order.OrderStatus` progression (`VALIDATING` ->
  `APPROVED` -> `SUBMITTED` -> `PENDING_FILL`), exactly mirroring how
  Phase 4 kept the entry side's position-state coarse while the order
  carried the fine-grained detail. Adding `PARTIALLY_CLOSED` to
  `is_open_position()`'s set meant Phase 3's existing `process()` logic
  *automatically* continues monitoring a partially-closed position for
  further eligibility loss -- no changes to `signal_state.py` were needed.
- **Section 32's "entry/exit conflict" is structurally prevented, not
  separately handled:** a ticker's `position_state` is a single value at a
  time (never simultaneously `ENTRY_CANDIDATE` and `EXIT_CANDIDATE`), by
  construction of Phase 3's own state model. No additional
  conflict-resolution logic was added, per the spec's own instruction not
  to invent a reversal rule without validation.
- `apex.intraday.exit_engine.ExitEngine`: the priority-ordered pipeline
  (section 3) -- data integrity, position integrity, the diagnostic
  emergency/risk check, the strategy-exit re-check (with sign-reversal
  cancellation back to `HOLD` if eligibility was restored before
  execution -- section 11), options-specific checks, candidate validity/
  duplicate guards, quantity reservation, simulated execution, and
  `ExitAuditRecord` construction. Reuses `apex.intraday.order.PaperOrder`/
  `OrderStatus`/`Fill` directly for exit orders (an exit order is still
  fundamentally "an order," just closing rather than opening) -- no
  parallel order class was created. No disk I/O itself, matching every
  other Phase 3/4 engine; `apex.intraday.exit_store` is the caller's
  persistence layer.
- `apex.intraday.exit_store`: `ExitOrders`/`ExitFills` reuse
  `apex.intraday.entry_store.append_paper_order`/`append_paper_fill`
  directly against a different file path (both functions are already
  generic -- nothing entry-specific about them) rather than a duplicate
  implementation. `PositionState` reuses Phase 3's PositionStateChanges
  table. Only `ExitEvents`, `ExitCandidates`, and a new `ClosedTrades`
  ledger (the exit-side complement to Phase 4's TradeLedger, linked back
  via `entry_candidate_id` so a full entry-to-exit chain is reconstructable
  purely from persisted CSVs) are genuinely new.

**One latent correctness issue caught and fixed while writing (not a bug
in already-shipped code, but a wrong pattern I was about to repeat from
Phase 4):** applying a confirmed fill to the ledger/registry using the
*requested* quantity rather than the *actual filled* quantity from the
`Fill` object. Numerically identical today (neither Phase 4's nor Phase
5's execution model can currently produce a genuine partial fill -- see
Phase 4's own documented limitation), but the wrong thing to build going
forward; `exit_engine.py` uses `fill.quantity` throughout. Phase 4's
`entry_engine.py` was left with its original pattern (`quantity`, not
`fill.quantity`) since fixing it would mean editing already-validated
entry logic, which this phase is instructed not to do -- flagged here as
a known asymmetry for whichever future phase actually implements partial-
fill simulation to address in both places at once.

Explicitly **not** part of Phase 5: no dashboard UI (Phase 9), no
multi-factor Risk/Portfolio Engine, no genuine partial-fill *simulation*
(the mechanics for handling one correctly are in place and tested at the
order/registry level -- `tests/test_intraday_order.py`,
`tests/test_intraday_position_registry.py` -- but `simulate_fill` itself
always fills 100% of what's requested), and no research-firewall
violation was recorded to `research/future_hypotheses.md` -- this phase
built infrastructure and did not run the strategy against real prospective
data, so no "exiting earlier would have helped" type observation arose to
record.

## Phase 6 scope (this commit): Portfolio Risk Engine & Continuous Orchestration

Delivered -- a formal portfolio state, a dedicated configuration-driven
risk engine, deterministic multi-candidate capital allocation,
reconciliation, a real halt/circuit-breaker, and `PortfolioEngine`, which
coordinates Phases 1-5 into one event-driven cycle. **No trading strategy
was modified.**

**Baseline audit (spec section 1), run before any change:** 436/436 tests
passing at commit `331d32e` (Phase 5). No type-checker (no mypy.ini/
pyproject.toml/setup.cfg anywhere in the repo), no linter (no ruff/flake8/
pylint config), and no build system (no setup.py/pyproject.toml/
Dockerfile/Makefile) are configured in this repository, and none existed
before this phase either -- this is a plain-script research codebase, not
a packaged/deployed service. **Stated honestly rather than fabricated:**
this phase does not add mypy/ruff/a build pipeline, since doing so was not
itself requested and would be a separate, larger decision (surfacing
whatever latent type/lint issues exist across five phases of code that
were never checked against such tools) than "build a portfolio risk
engine." See the Final Validation Gate section below for exactly what was
and was not run.

- `apex.intraday.portfolio_state.PortfolioState`/`PortfolioStateTracker`
  (spec section 2, 12-13): a computed snapshot, not a second source of
  truth -- built entirely from the already-existing `PaperPortfolioLedger`
  and `PositionRegistry`. **Arithmetic, stated plainly:** Phase 4/5 already
  established `float` (not `Decimal`) throughout; retrofitting `Decimal`
  now would mean rewriting already-validated Phase 4/5 code well beyond
  this phase's "infrastructure and portfolio control, not strategy
  optimization" mandate. Every money figure is rounded to the cent
  (`_money()`) at the point it's produced instead, so float noise does not
  compound across a chain of derived figures.
- `apex.intraday.position_risk.PositionRisk`/`build_position_risk()`
  (spec section 3): a computed view over `PositionRecord` plus current
  market data. ETF and options sizing are never conflated --
  `market_value`/`cost_basis` always route through the position's own
  `contract_multiplier`. Every options field a real provider doesn't
  supply (Greeks, from `apex.intraday.providers.yfinance_options`) stays
  `None`, never fabricated.
- `apex.intraday.risk_engine.RiskEngine`/`RiskLimits`/`RiskDecision`
  (spec sections 4-6, 11): the formal, configuration-driven engine the
  spec asks for. `RiskLimits` bounds HOW MUCH of an already-eligible
  trade the portfolio holds, never WHETHER `apex.intraday.strategy_gate`
  considers it eligible -- portfolio risk parameters stay structurally
  separate from strategy parameters (spec section 20), the same
  discipline every `*Config` class in this package already follows.
  Hard blocks vs. warnings are explicit (`is_hard_block()`); every one of
  spec section 5's named reason codes is implemented. `max_sector_exposure_pct`
  is enforced only when a `sector_map` is explicitly supplied to
  `RiskEngine` -- with none supplied, it is unenforced, never estimated
  (spec section 12's "mark unavailable metrics explicitly as unavailable").
  Halts are explicit and auditable (`halt()`/`resume()`/`HaltRecord`) --
  `check_halt_conditions()` only detects a trigger; the caller
  (`PortfolioEngine`) decides whether to act on it, keeping detection and
  action separately auditable. Exits are evaluated far more permissively
  than entries (`evaluate_exit()` never blocks on `RISK_HALT_ACTIVE`) --
  spec section 11's "existing exits must remain available when safe and
  valid" even while entries are halted.
- `apex.intraday.capital_allocator.CapitalAllocator` (spec sections 7-8):
  ranks candidates via `apex.intraday.opportunity.rank_candidates` --
  Phase 3's existing, non-learned `abs(signal) * confidence` score, not a
  new predictive ranking model. Processes the ranked list against a
  PROJECTED portfolio view that accounts for every candidate already
  approved earlier in the same batch, which is what makes competing
  signals resolve deterministically (higher-ranked claims capital first)
  instead of both naively seeing the same starting cash. This is a
  provisional, in-memory-only projection -- the real, atomic capital
  reservation still happens inside `EntryEngine.evaluate()` when
  `PortfolioEngine` actually submits each approved candidate; that call is
  authoritative and re-checks everything independently.
- `apex.intraday.reconciliation.reconcile_portfolio()` (spec section 10):
  never silently repairs anything -- a failing `ReconciliationResult` is a
  signal for the caller to enter a safe blocked state. Checks: cash
  finiteness, available-cash-never-exceeds-total, reserved capital
  remaining after order completion, filled orders without fills,
  duplicate fills, position/order-history quantity consistency, positions
  without any originating fill, registry/ledger mismatches, and options
  positions missing their contract multiplier. "Cash inconsistent with
  fills" (the literal spec section 10 phrase) is deliberately NOT
  re-implemented by reconstructing notional history from `PaperOrder`/
  `Fill` objects -- that would duplicate the contract-multiplier-aware
  arithmetic `finalize_fill`/`finalize_exit` already compute once, and
  risk the duplicate silently drifting out of sync with the original;
  the finiteness/bounds checks verify that arithmetic's OUTPUT instead.
- `apex.intraday.portfolio_events.PortfolioEvent`/`PortfolioEventType`
  (spec section 14): the full named taxonomy, every event carrying the
  complete identification set the spec requires.
- `apex.intraday.portfolio_engine.PortfolioEngine` (spec sections 9, 15):
  `process_cycle()` is the single entry point, analogous to every other
  engine's tick()/process()/evaluate() in this package. Exits are always
  processed before entries within one cycle (spec section 9), and the
  portfolio snapshot is explicitly REBUILT after exits complete and
  before entry allocation begins, so capital an exit just freed is
  visible to entries in the SAME cycle (verified by
  `tests/test_intraday_portfolio_engine.py::test_exit_frees_capital_for_entry_within_same_cycle`).
  A reconciliation failure is itself treated as halt-worthy (spec
  section 10/11), same as breaching a configured daily-loss/drawdown
  trigger. **Known, deliberate scope boundary:** nothing in Phases 3-5
  ever built an options SIGNAL generation pipeline -- `process_cycle()`'s
  automatic entry-candidate detection therefore only ever proposes ETF
  entries. An options `OpportunityCandidate` can still be driven directly
  through `EntryEngine`/`ExitEngine` (as Phase 4/5's own tests already
  do), just not auto-generated by this coordinator, since there is no
  real signal source to generate one from -- inventing one would be
  exactly the kind of fabrication this project has consistently refused.
- `apex.intraday.portfolio_store`/`daily_snapshot.build_daily_snapshot()`
  (spec sections 18-19): CSV-backed, reusing `append_dedup`, the same
  convention every prior phase's persistence module uses. `build_daily_snapshot()`
  produces the structured section-19 dict but **deliberately does not call
  `apex.execution.base44_webhook.send_portfolio_update()`** -- that
  function posts to the SAME Base44 endpoint APEX-V1's real daily job
  already uses for the real Alpaca paper account. Auto-wiring this
  simulated intraday portfolio's snapshot into that same call would
  conflate two different portfolios' data on one external dashboard, a
  real design risk surfaced here rather than silently resolved. Sending
  the snapshot anywhere is left as an explicit decision for the user.

### Bugs discovered and fixed (spec section 32 format)

**Bug 1 -- entries never advanced position_state past ENTRY_CANDIDATE.**
- *Root cause:* Phase 4's `EntryEngine` never wired a successful entry's
  position_state (`ENTRY_CANDIDATE` -> `PENDING_PAPER_ENTRY` ->
  `LONG`/`SHORT`/`OPTIONS_POSITION`) back into `SignalStateEngine` at all
  -- unlike `ExitEngine`, which Phase 5 built with this wiring from the
  start. A filled position stayed stuck at `ENTRY_CANDIDATE` in Phase 3's
  own tracking forever.
- *Fix:* added an optional `signal_state_engine` collaborator to
  `EntryEngine` (mirroring `ExitEngine`'s existing pattern exactly) and a
  new `_advance_position_state()` method, called after a confirmed fill.
- *Tests added:* `tests/test_intraday_portfolio_engine.py`'s exit-related
  tests (`test_exit_after_regime_change_executes_through_full_pipeline`,
  `test_exit_frees_capital_for_entry_within_same_cycle`,
  `test_halted_engine_still_processes_exits`) all exercise this path and
  failed before the fix, with the position stuck open forever and never
  reaching `EXIT_CANDIDATE`.
- *Potential effect on prior results:* **none.** Phase 4's own test suite
  never constructed `EntryEngine` with a `signal_state_engine` argument
  (the parameter did not exist before this phase), so no Phase 4 test or
  prior conclusion depended on this wiring. The bug was latent and
  unobservable until Phase 6 tried to run a continuous entry-then-exit
  loop where `SignalStateEngine`'s position tracking must be
  self-consistent across both engines.

**Bug 2 -- `PortfolioState.realized_pnl` silently dropped a position's
P&L the moment it fully closed.**
- *Root cause:* `PortfolioStateTracker.build()` computed portfolio-wide
  realized P&L by summing `record.realized_pnl` over
  `PositionRegistry.open_positions()` only -- but `PositionRegistry.close()`
  (Phase 5, correct for its own scope) removes a position from that
  collection entirely once fully closed. A profitable day of round-trip
  trades would read back as exactly $0.00 realized P&L the moment the
  last position closed.
- *Fix:* `PortfolioStateTracker` now maintains a `_cumulative_realized_pnl`
  running total via a new `record_realized_pnl()` method, incremented by
  `PortfolioEngine` with each exit fill's incremental realized amount
  (`ExitAuditRecord.realized_pnl`) the moment it happens, independent of
  whether the position ends up partially or fully closed.
- *Tests added:* `tests/test_intraday_end_to_end.py::test_full_day_dry_simulation`
  asserts `realized_pnl > 0` after two profitable full round trips and
  failed (read back `0.0`) before the fix.
- *Potential effect on prior results:* **none.** `PortfolioStateTracker`
  is new in this phase; no prior phase or test depended on its P&L
  aggregation.

### Final Validation Gate (spec section 31), run and reported honestly

- Full test suite: **519/519 passing** (436 baseline + 83 new).
- Type checker: not configured in this repository (confirmed absent both
  before and after this phase) -- not run, not fabricated as passing.
- Lint: not configured in this repository -- not run, not fabricated.
- Production build: this is a script-based research codebase with no
  build step (no setup.py/pyproject.toml/Dockerfile) -- not applicable.
- Database migration validation: not applicable -- this project has no
  database; persistence is CSV-based throughout, matching every prior
  phase, and this phase adds new files rather than altering any existing
  table's schema.
- Integration tests: `tests/test_intraday_portfolio_engine.py` (10 tests)
  and `tests/test_intraday_end_to_end.py` (2 tests, including the exact
  multi-stage dry simulation spec section 31 describes).
- Paper execution / recovery tests: covered within the above (restart
  recovery, halt-during-exit, reconciliation-triggered halt).
- Safety test: `test_no_live_brokerage_order_can_ever_be_generated`
  confirms via AST inspection (not a naive text search, since several
  module docstrings mention "Alpaca" by name specifically to explain why
  they don't use it) that no Phase 6 module imports anything from
  `apex.execution.broker.alpaca_paper`.

Explicitly **not** part of Phase 6: no dashboard UI (Phase 9), no
automatic Base44 sync of the simulated portfolio (see `daily_snapshot.py`'s
docstring for the conflation risk that decision was deliberately left
to the user), no real database, no type-check/lint/build tooling (none
existed before this phase; adding it was not requested and is a separate
decision from this phase's actual scope), and no options entry/exit
auto-generation in the continuous loop (no signal source exists to drive
one from).

## Phase 7 scope (this commit): Performance Attribution & Research Evaluation

A measurement layer on top of the completed Phase 1-6 paper engine. It
answers "how is APEX performing, why, and which strategies / assets /
regimes are responsible" -- and changes nothing about *what the system
does*: no strategy rule, model parameter, regime threshold, entry/exit
logic, benchmark choice or cost assumption was altered. (Two accounting
defects in the paper ledger were fixed at their source -- see the bug
report below -- because measuring P&L that does not reconcile is
meaningless.)

### Repository audit (what already existed, and what was reused)

| Need | Existing source reused |
|---|---|
| Trade / fill records | `entry_store.TradeLedger` (one row per entry fill), `exit_store.ClosedTrades` (one row per exit fill), `entry_store.load_paper_fills` |
| Portfolio snapshots (source of truth for equity) | `portfolio_store.load_portfolio_states` |
| Position records | `PositionRegistry`; per-position marks are now persisted (below) |
| Strategy/model versions, regime, signal, confidence | stored on every ledger row |
| Metric formulas | `apex.research.metrics` (Sharpe/Sortino/CAGR/Calmar reused, not re-derived); `MILESTONES` from `prospective_evaluation` |
| Anomaly threshold | `apex.execution.anomaly_check.DAILY_PNL_PCT_THRESHOLD` |
| Event/log persistence | `apex.intraday.store.append_dedup` |
| Base44 transport/auth | `apex.execution.base44_webhook._auth_headers` (auth scheme only) |
| Benchmark data | none persisted for the intraday engine; stored Phase 2 bars can be turned into a daily benchmark series (`benchmark_daily_close_from_bars`) |

The portfolio ledger remains the single source of truth. The performance
engine never recomputes balances from trades; it **reconciles** the
trade-derived P&L to the ledger and reports any disagreement as an
integrity error.

### What was built (`apex/performance/`)

* `common.py` -- `MetricResult(value, period, observation_count,
  methodology, status)`, statuses `OK / INSUFFICIENT_DATA / UNDEFINED /
  NOT_MEANINGFUL / UNAVAILABLE`, configuration, JSON sanitizer (NaN/inf
  become `null`, never a number).
* `metrics.py` -- total/daily/mean/annualized return, volatility (daily and
  annualized), Sharpe, Sortino, max drawdown, Calmar, win rate, profit
  factor, average win/loss, largest win/loss, trade count, average holding
  period. **Annualization only from the daily end-of-day series (252/yr,
  risk-free 0 by default)**; never from irregular intraday snapshots.
  Minimum observations: 30 daily observations for annualized/risk-adjusted
  metrics (the existing first prospective milestone), 5 for volatility,
  10 trades for distribution/bootstrap. Below these: `value = null`,
  `status = INSUFFICIENT_DATA`.
* `equity_series.py` -- canonical series from persisted snapshots: UTC
  timestamps, explicit market-timezone day boundaries (America/New_York),
  last snapshot of the local day, first-day base = initial equity; naive
  timestamps flagged (never silently converted), duplicates deduplicated,
  look-ahead (`market_timestamp` after the snapshot's own time) excluded.
* `trades.py` -- one row per position lifecycle with every spec-section-5
  field (incl. option metadata exactly as persisted; option multiplier is
  never assumed) and the exact cost identity
  `net = gross_at_mid - slippage - fees`; unrealized P&L for the open
  remainder from the persisted per-position snapshots.
* `attribution.py` -- 14 dimensions (below), each reconciled to the
  portfolio total; per-group "sleeve" Sharpe/volatility/drawdown built
  from daily contribution returns (explicitly *not* returns on sleeve-specific
  capital -- APEX has none).
* `drawdown.py` -- deterministic episode records (peak, trough, depth,
  duration, recovery, recovered/ongoing), largest/longest/current, count,
  recovery rate.
* `benchmark.py` -- extensible named benchmarks (default SPY); benchmark
  return over exactly the interval each portfolio return covers (missing
  closes drop the interval, nothing is forward-filled); excess, relative,
  tracking difference/error, beta, correlation. **Alpha is deliberately not
  computed.**
* `uncertainty.py` -- deterministic bootstrap percentile intervals (mean
  trade return, win rate, profit factor via i.i.d.; Sharpe and cumulative
  return via moving-block), labeled "statistical estimate, not proof of
  future profitability".
* `analysis.py` -- trade distribution (mean/median/std/skew/10-25-50-75-90
  percentiles), concentration (trade, asset, strategy, regime, asset class,
  month, quarter), stability (month/quarter/year with a `complete` flag --
  nothing omitted -- plus rolling N-trade and rolling N-day windows).
* `costs.py` -- cost attribution (fees, slippage, spread descriptive,
  cost drag, "edge survives costs"), gross-vs-net by strategy and asset
  class, and the P&L waterfall
  `start + trading P&L(at mid) - slippage - fees + other adjustments = end`
  with the residual reported openly and a reconciliation check.
* `efficiency.py`, `events.py` (9 event types, deterministic ids,
  idempotent persistence), `provenance.py`, `report.py` (15 sections),
  `daily.py`, `dashboard.py`, `base44_sync.py`, `engine.py`.

### Attribution dimensions

strategy (`strategy_version`), asset, asset class (ETF / OPTION / CASH),
entry regime, direction, entry-signal strength, confidence, forecast
volatility, holding period (fixed buckets: <1h, 1h-<4h, 4h-<1d, 1-3d,
4-7d, 8-19d, 20d+), research period label, strategy/model version,
exit reason, regime x asset, regime x strategy.

**Bucket boundaries.** Signal-strength, confidence and forecast-volatility
buckets have **no default edges**: boundaries may only come from existing
configuration or research definitions (`PerformanceConfig.*_edges`); with
none configured the dimension is reported as `UNBUCKETED`. No boundary was
chosen from observed paper results. The holding-period buckets are fixed
and descriptive; they are not to be used to tune exits.

### Research provenance and versions

Labels (`DISCOVERY / TRAINING / VALIDATION / OUT_OF_SAMPLE /
PROSPECTIVE_PAPER`) come only from explicit `ResearchPeriod` configuration
(frozen dataclasses); anything unmatched, ambiguous (overlapping periods)
or naive is `UNCLASSIFIED`. Metrics are computed **per label**, never
blended. The report states that historical backtest and out-of-sample
results are held in their own research documents and are not recomputed
or merged with observed paper performance. Each trade keeps the
strategy/model version it entered under; `configuration_version` and
`system_version` are evaluation-level labels (the engine does not persist
a per-trade configuration version -- a stated limitation).

### Data-integrity rules enforced (and tested)

No future information (`as_of` evaluation uses only records at or before
the cutoff and is proven equal to evaluating physically truncated files);
no duplicate trades/fills/position snapshots (deduplicated, flagged, never
double counted); no double-counted P&L (every attribution table and the
waterfall reconcile to the ledger); no mixing of gross and net (names carry
their basis: `gross_pnl_mid`, `gross_pnl_fill`, `net_pnl`); no silent
missing data (`null` + status, plus an issue for missing entry fills,
orphan entries, missing open snapshots, over-closed positions, quantity
mismatches, entry-fee mismatches); no silent timezone conversion; no
retroactive version changes.

### Reports, daily integration, Base44, dashboard

* Research report: 15 fixed sections, `render_report(result)`.
* Daily report: `apex.performance.daily.build_daily_performance` /
  `render_daily_text`; carried in the optional, additive
  `DailySnapshot.performance` field (Phase 6's daily wrap-up). APEX-V1's
  own `daily_report.py` (real Alpaca paper account) is unchanged.
* **Base44 (decision needed from the user).** `base44_sync.py` posts a
  structured payload (`portfolio_snapshot`, `performance_metrics`,
  `trade_attribution`, `strategy/asset/asset_class/regime_attribution`,
  `risk_events`, `daily_report`, cost summary, reconciliation, provenance),
  labeled `simulated: true`. It posts **only** to a dedicated endpoint
  read from `BASE44_PERFORMANCE_WEBHOOK_URL` and never falls back to
  `BASE44_WEBHOOK_URL` (V1's real-account `ingestApexPortfolio`), because
  sending this simulated portfolio there would conflate two different
  portfolios on one dashboard -- the same risk `daily_snapshot.py`
  already documents. Unconfigured => `NOT_CONFIGURED`, nothing sent. The
  Base44 side still needs an endpoint/app built to receive this schema
  (`apex-intraday-performance-v1`); that was not part of this repo.
  Retry is bounded (3 attempts, capped exponential backoff; only network
  errors, 429 and 5xx retried), never raises, optionally spools failures to
  a local JSONL outbox, and can run on a background thread. It is not wired
  into any trading loop or scheduled job.
* Dashboard data: `build_dashboard_data` (overview / attribution / risk /
  execution / research / integrity). Missing data is `null`/empty, never a
  placeholder.

### Schema changes (all additive; existing columns unchanged)

* `TradeLedger` CSV: `direction, contract_multiplier, forecast_vol,
  option_symbol, underlying, expiration, strike, option_type, dte_at_entry,
  iv_at_entry, delta_at_entry`.
* `ClosedTrades` CSV: `direction, contract_multiplier, dte_at_exit,
  iv_at_exit, delta_at_exit`.
* Portfolio-state CSV: `market_timestamp`. **New table**: position
  snapshots (`append_position_snapshots` / `load_position_snapshots`) --
  one row per open position per snapshot.
* `PortfolioState`: `market_timestamp`, `positions`; `PositionRecord`:
  `entry_fees`; `EntryAuditRecord`/`ExitAuditRecord`: option/direction
  fields; `DailySnapshot.performance`.
* `apex.intraday.store.append_dedup` now handles schema evolution: a wider
  row set appended to a CSV with an older header rewrites the file with the
  union of columns (old rows get empty cells) instead of writing ragged
  rows; narrower/reordered rows are aligned to the existing header. No
  intraday CSV files existed before this phase (the engine has never been run
  prospectively, and V1's `data/prospective/trade_ledger.csv` is a different
  file), so no data migration was required.

### Bug report (Phase 4-6 defects found by this phase's reconciliation audit)

**Bug A -- entry fees never entered realized P&L.**
*Root cause:* `PositionRegistry.apply_partial_exit` charged only the exit
fee to realized P&L; the entry fee was deducted from cash at entry but
attributed to no P&L line, so `equity - initial_cash` differed from
`realized_pnl + unrealized_pnl` by exactly the entry fees (reproduced:
464.75 vs 477.25, gap = 12.50). *Fix:* `PositionRecord.entry_fees`, charged
pro rata at each exit; unrealized P&L is net of the still-open share.
*Tests:* `tests/test_intraday_accounting_reconciliation.py` (long and
short, open and closed round trips, `equity - initial == realized +
unrealized`). *Effect on prior results:* none on APEX-V1 or any research
result (separate code path). The simulated intraday engine has never run
prospectively, so no reported intraday P&L existed; had it run, reported
realized/total P&L would have been overstated by the entry fees.

**Bug B -- a short entry's cash flow added fees instead of subtracting them.**
*Root cause:* `EntryEngine` computed `actual_cost = gross + fees` for both
directions; a sale receives `gross - fees`. *Fix:* direction-aware cash
flow. *Tests:* `test_short_entry_deducts_fees_from_proceeds` and the
short round-trip reconciliation cases (no earlier test covered shorts).
*Effect on prior results:* none (same reasoning as Bug A); short entries
would have credited cash by twice the fee.

**Guard added:** `ExitAuditRecord.gross_pnl` is now defined explicitly as
price P&L only, so the Bug A fix cannot silently leak an entry-fee share
into a "gross" figure.

**Latent issue found, NOT changed (frozen research code):**
`apex.research.metrics.sharpe_ratio` returns an astronomically large number
(observed 6.9e16) for a near-constant return series, because the floating
point standard deviation is ~1e-19 rather than exactly 0, so its
`std == 0` guard does not trigger. It can only matter for degenerate,
constant-return series; no prior result is known to be affected. The
performance layer guards it (`_MIN_STD = 1e-12` => `UNDEFINED`). The
research module was left untouched because it is validated, frozen code
and changing it is a separate decision.

Defects found and fixed *inside the new package during development*
(never released): timestamp parsing that reset the input index and
misaligned filtered frames (caught by the missing-fill integrity test),
benchmark returns spanning a data gap being compared with one-day
portfolio returns, and pandas' `skew()` returning 0.0 instead of undefined
for a constant sample. Each has a regression test.

### Validation

* Full test suite: **757/757 passing** (519 pre-existing after Phase 6 + 8
  accounting + 226 performance + 4 schema-evolution tests). A hand-verifiable
  golden portfolio (`tests/fixtures/golden_portfolio.json`, generated and
  cross-checked by `tests/fixtures/generate_golden_portfolio.py` with an
  independent mini-ledger) pins returns, P&L, drawdown, Sharpe (recomputed
  with plain numpy), attribution, costs, waterfall and benchmark
  comparison for future phases. `tests/test_performance_end_to_end.py` runs the real
  `PortfolioEngine` for five days (long, short, open positions), persists through
  the real stores and verifies trade ledger <-> position ledger <->
  portfolio ledger <-> performance engine <-> daily report <-> Base44
  payload.
* Type checker / lint: **neither is configured in this repository** (none
  before or after this phase). As an ad-hoc, non-repo-configured check the
  new package was run through `mypy` (default settings,
  `--ignore-missing-imports`): no issues in 19 source files; and through
  `ruff` (rules E9, F, B) over the new package and tests: clean. These
  were run with ephemeral `uvx` environments and are not part of the repo.
* Production build / database migration: not applicable (script-based
  research codebase, CSV persistence, no build step, no database).

### Remaining limitations

* The simulated intraday engine has produced no prospective history, so
  every risk-adjusted metric needs >= 30 daily observations before it
  reports a number; until then reports show INSUFFICIENT_DATA.
* Regime *probability* is not persisted with entries, so attribution by it
  is unavailable; signal/confidence/forecast-vol buckets exist only when
  edges are configured.
* Per-trade configuration/system version is not persisted (evaluation-level
  labels only).
* No cash yield or short-financing model exists in the simulator (CASH P&L
  is 0 by construction).
* Base44 receiving endpoint/schema is not built; the sync is not wired
  into any scheduled job.
* Sleeve-level Sharpe/volatility are contribution returns on portfolio
  equity, not returns on sleeve capital.
* Option Greeks/IV exist only for records written after this phase's
  schema addition.

**No trading strategy, model, threshold, cost assumption, benchmark choice
or OOS boundary was modified in Phase 7.**

## Phase 8 scope (this commit): Continuous Research, Experiment Registry & Controlled Model Evolution

Full description: `research/model_governance_spec.md`. Summary of what changed in the repository:

* **New package `apex/research_lab/`** (28 modules): preregistered experiment specification + registry, dataset registry and OOS lock,
  leakage checks, whitelisted challenger-model adapters with content-addressed JSON artifacts, feature-set registry (research-only until
  promoted), walk-forward engine, statistical battery and multiple-testing control, descriptive comparison, drift + performance-drift
  detectors, triggers, restart-safe research queue and worker, deterministic runner with stage checkpoints, reproducibility check,
  structured report, shadow mode and shadow portfolio, model lifecycle + lineage, hash-chained active-model manifest, promotion gate /
  explicit approval / rollback, research reporting categories and Base44 research payload, research scheduler and resource limits.
* **Modified (additive; default behavior unchanged):** `PortfolioEngine(active_manifest=None)` -- when given, observations from any model
  version other than the FROZEN_ACTIVE one are rejected before they reach the signal state machine (new event
  `SIGNAL_REJECTED_INACTIVE_MODEL`, new `PortfolioCycleResult.rejected_observations`); Phase 7's `build_performance_payload` gains
  `reporting_category: "ACTIVE_PAPER"`.
* **Schema:** no existing CSV changed. New append-only JSONL stores live under a research root directory (listed in the governance spec).
* **Not touched:** APEX-V1's daily job, the paper strategy/model/thresholds/regime labeling/sizing/risk limits/cost assumptions, Phases 1-7 logic.

### Bugs found while building Phase 8 (all in the new package or in this phase's own edits; none in committed Phase 1-7 code)

1. **PSI false alarms on small windows.** The conventional PSI cut-off (0.10) alone flagged a no-change 200-observation window (PSI 0.106).
   PSI is only reported now when it also exceeds sampling noise (PSI x N_eff ~ chi-square(k-1)); regression test runs 25 seeds.
2. **APEX-V1 could not be rolled back to.** V1's baseline "artifact" was an unverifiable configuration hash, so the rollback verification
   refused it. V1's frozen configuration is now stored as a content-addressed, verifiable artifact.
3. **Malformed (valid-JSON) stage checkpoint raised `KeyError`** instead of the intended integrity error; now `IntegrityError` and the stage is recomputed.
4. **A comment I added to the Phase 7 payload builder swallowed the `test` and `portfolio_id` keys on the same line.** Caught in diff review
   before commit (the existing tests did not cover them); fixed and covered by a new test.

### Validation

* Full suite: **1003 passed** (757 baseline + 246 new `tests/test_lab_*.py`). Includes a golden experiment fixture
  (`tests/fixtures/golden_experiment.json`, generated by `generate_golden_experiment.py`; structure exact, numbers to 1e-6; one fold is
  additionally rebuilt independently by hand from the existing model/sizing/accounting code) and one complete end-to-end scenario:
  active V1 -> performance drift -> research task -> preregistered experiment -> dataset -> leakage checks -> baseline/challenger ->
  walk-forward -> OOS -> robustness -> report -> shadow -> PROMOTION_PENDING -> explicit approval -> FROZEN_ACTIVE V2 (paper portfolio
  verified unchanged until the approval), then rollback.
* Type checker / lint: neither is configured in this repository. Ad hoc (ephemeral `uvx`, not part of the repo): `mypy` (default settings,
  `--ignore-missing-imports`) clean on `apex/research_lab`; `ruff` (E9, F, B) clean on the package, its script and tests.
* Build / database migration: not applicable (script-based codebase, file persistence).

### Remaining limitations

* EXECUTION_TEST and OPTIONS_RESEARCH have no handler (no research interface to intraday fills / option chains exists yet).
* Challenger evaluation is daily-bar based with a flat basis-point cost; multi-asset results are an equal-weight sleeve average.
* Only the existing linear families and a numpy ridge are challengers; HMM/GMM regime detectors are not challenger families.
* The approver is a named string, not an authenticated identity; the hash chain detects edits but not a chain forged by someone with file write access.
* The active-model guard is opt-in: nothing in the repository yet builds the paper engine from the manifest by default, and the frozen V1 daily job does not read it.
* Shadow observations must be fed by a caller; shadow accounting is fraction-of-equity daily accounting, not the intraday execution simulator.
* The Base44 research endpoint does not exist; the sync is unused.
* Resource limits are cooperative (checked between stages/folds), not preemptive; memory uses process peak RSS.
* Code-version reproducibility uses git HEAD and does not detect a dirty working tree.

**No trading strategy, model, threshold, cost assumption, universe or risk limit was modified in Phase 8.**

## Phase 9 scope (this commit): System Integration, Governance Hardening & Operational Readiness

Strictly infrastructure. Full operator documentation: `research/apex_operations.md`. Code: `apex/ops/`.

**Phase 8 limitations resolved here.** (1) The active-model guard is no longer opt-in: `PortfolioEngine` raises `ManifestRequiredError`
unless it is given a verified active manifest (`allow_unmanifested=True` exists only for the pre-existing engine tests and is asserted absent
from production code); `PaperRuntime` is the sanctioned entry point and never sets it. (2) Code-version reproducibility now records
`git_commit`, `working_tree_clean` and `uncommitted_file_hash`; activation requires a clean tree by default and a dirty-tree experiment is
labeled as such rather than reproducible.

**Delivered.** APEX-V1 registered as FROZEN_ACTIVE from a content-addressed artifact of its real definition; fail-closed manifest verification
(no "latest" fallback); persisted paper session lifecycle with write-ahead journal, content-hashed snapshots and validate -> reconcile -> resume
recovery; deterministic ids so replay is idempotent; 14-component health model with append-only events and heartbeats; deterministic degraded-mode
policy; seven-section configuration registry; session/config/model/strategy/system provenance on every order, fill, position and snapshot;
hash-chained operational audit log; restart-safe research worker with checkpoint recovery; shadow scheduling; shadow -> promotion workflow with no
automatic promotion and a hash-linked approval audit trail; immutable experiment results; Base44 reporting in four separated categories that can
never block local operation; system status report, daily operational summary and diagnostics; four CLI scripts; static safety checks; fault
injection; a long-running paper harness; a golden end-to-end scenario and an operational readiness test.

**Defects found in committed Phase 3-6 code and fixed (behavior-affecting; flagged for review).**
1. *A ticker could trade only one round trip per engine lifetime.* After a full exit the exit engine set the signal `position_state` to `CLOSED`,
   whose only legal successor (`CLOSED -> FLAT`) nothing ever performed, so the signal engine never produced another entry candidate for that
   ticker. `PortfolioEngine.process_cycle` now re-arms a fully closed ticker to `FLAT` after exits (never within the same cycle's entries; the
   debounce streak, reset by the exit, must still be re-earned). Signal thresholds, the strategy gate, risk limits and exit rules are unchanged.
   Existing single-round-trip tests are unaffected; the V1 identity test now shows one round trip per ticker per day over two days.
2. *Random uuid4 ids made crash replay non-idempotent.* Replaced by `apex.intraday.ids.new_id`, which is random by default and deterministic
   inside a journaled cycle. No behavior change outside recovery.

**Defects in this phase's own code, found by its tests:** codec forward-reference `KeyError`; enums decaying to `str` after restore; snapshot
fingerprint differing only by object ids (unsorted traversal); reports made immutable broke a Phase 8 tamper test that wrote through the store;
`__import__("pandas")` in the baseline module; NaN in a hand-built payload raised `ValueError` instead of a governance error; the worker
could not be restarted after a crash (persisted RUNNING state); the preregistration invariant missed records whose JSON spacing differed.

**Limitations.** See `research/apex_operations.md`, "Limitations".

**No trading strategy, model, threshold, cost assumption, universe, regime definition or risk limit was modified in Phase 9.**

## Phase 10 scope (this commit): Continuous Paper Operation, Full-System Validation & Release Readiness

Validation, reliability, observability and continuous operation; **no strategy change**. Operator documents: `research/apex_operations.md`, `research/apex_runbook.md`.

**Audit at the start (commit 1551e3e, clean tree, 1376 tests passing).** The production path had no market loop: nothing produced `SignalObservation`s (Phase 3 said "an
upstream caller, not yet built"), nothing validated a provider's data, nothing owned the day, and Phase 9's `PaperRuntime` was driven only by tests. Findings:
*duplicate logic* -- the frozen V1 rule exists twice (`strategy_gate.py` and `scripts/prospective_daily_job.py`, cross-checked at baseline registration), three Base44
payload builders (V1 mapper, Phase 7 performance sync, Phase 9 reporting), bar de-duplication in both the Phase 2 `MarketDataEngine` and the new feed;
*dead / unreachable code* -- 25 modules are not reachable from any script or CLI entry point, chiefly the Phase 1-3 scaffolding the paper loop does not use
(`intraday.engine`, `scheduler`, `cache`, `latency`, `freshness`, `events`, `signal_store`, `options_state`, `daily_snapshot`, `providers.yfinance_options`) plus older
research helpers; *inconsistent state models* -- three overlapping persistences (engine snapshot, CSV stores, journal) which is deliberate redundancy for recovery, and
`signal_store` which the runtime does not use; *configuration conflicts* -- `max_data_age_seconds` (900) is declared in four places (SignalStateConfig, EntryConfig,
RiskLimits, RuntimeConfig) and `max_spread_fraction` in two, all currently equal; the registered `data.bar_frequency` says `1d` while sessions run intraday bars;
*untested boundaries* -- the live yfinance providers (network) and any non-V1 model's signal source. Stable components were reused, not rewritten.

**Delivered.** `apex/ops/`: official entry point (`apex-paper run`), twelve-check startup gate with reason codes, full lifecycle (VALIDATING, PRE_MARKET added), `PaperSystem` loop and
daily close, validated feed (per-asset failure isolation, backfill, continuity), frozen-V1 signal source built from the ACTIVE artifact, centralized time integrity, exact
accounting reconciliation that fails a session, evidence packages, operational metrics and availability, durable Base44 sync queue with idempotent keys, release manifest /
integrity / criteria, fault matrix, soak harness over a labeled synthetic market, static architecture and security audits, OPTIONS_RESEARCH = UNAVAILABLE, governance trace.

**Defects found and fixed (several are behaviour-affecting in committed Phase 3-9 code; flagged for review).**
1. *A buy reserved only its notional*, not slippage and fees, so a fully invested portfolio overspent cash (available cash -7.01) and the reconciliation halted the run. The
   entry engine now reserves the expected (deterministic) cost. (Phase 4)
2. *"Daily" loss was cumulative.* `PortfolioStateTracker.start_new_day` was never called, so `MAX_DAILY_LOSS` measured loss since the engine was created and the `daily_pnl`
   column was cumulative. Every session now re-bases day-start equity to the previous close. Halts still need an explicit human resume. (Phase 6)
3. *Options were marked at the underlying ETF's bar close.* An OPTION position is now marked from its own quote mid; without a quote it is carried at entry price. (Phase 6)
4. *Recovery re-ran the last committed cycle* because the market-loop position came from a state file that can lag the journal by one cycle; recovery now derives it from
   the journal. (Phase 9)
5. *Re-running a past trading date would have restarted its session*; a date's session is never overwritten. (Phase 9 runtime, found by the entry-point test)
6. *A torn JSONL tail fused with the next append into a corrupt record mid-file*; the tail is now repaired before appending. (research_lab `JsonlStore`)
7. *Audit appends re-parsed the whole log*, making a long run quadratic; the tail and idempotency index are now incremental. (Phase 9)
8. *A sink's error text (quoting the endpoint and key) was persisted verbatim in the sync queue*; queue errors are redacted. Found by the every-file secret scan.
9. *The startup gate passed dependent checks vacuously when no manifest existed*; an unevaluable check now fails.
10. *A duplicate-only feed looked like a total outage*, and the startup probe consumed the first real bar as a "duplicate"; both fixed.
11. The `daily operational summary` and research-invariant scan were unreachable from any entry point; both now run at every close.
12. Reporting labeled walk-forward and out-of-sample numbers in one record; they are separate records with a `period_type`.

**Limitations.** See `research/apex_operations.md`, "Limitations" (notably: no production signal source for research-promoted models, whole-order fills only, risk limits
reject rather than resize, options never traded by the loop and OPTIONS_RESEARCH unavailable, live providers not exercisable offline).

**No trading strategy, model, threshold, cost assumption, universe, regime definition or portfolio limit was tuned in Phase 10.** The defect fixes above correct
implementation errors in accounting, day-boundary, marking and recovery; none touches signal logic, eligibility, sizing or exit rules.

## Phase 11 scope (this commit): Prospective Paper Deployment & Evidence Collection

Deployment, provenance and evidence collection; **no strategy change**. Operator documents: `research/apex_operations.md` ("Prospective paper deployment"), `research/apex_runbook.md`.

**Audit at the start (commit fb84b3a, clean tree, 1684 tests passing, release candidate `apex-rc-3` READY_FOR_CONTINUOUS_PAPER).** Nothing distinguished a session run on the real
provider on a real trading day from a simulated or replayed one, the frozen baseline was registered only in scratch homes, sessions carried no release / commit / configuration
provenance, closed evidence was hash-verified but not locked, there was no incident record, no continuity check across days, no research isolation from paper data, no drift monitoring
against a frozen reference, and no milestone reporting.

**Delivered (`apex/ops/`).** `prospective.py` (12-item preflight recorded immutably, deployment record, baseline registration, research boundary, the `ProspectiveService` attached to
`PaperSystem`), `incidents.py` (hash-chained incident log, nine configurable operational alert kinds, correction log), `continuity.py` (multi-day continuity and per-session validation),
`drift_monitor.py` (frozen hashed reference, one closing observation per asset per session, results only as research events / queued tasks), `prospective_reports.py`
(milestone / weekly / monthly, immutable), `resources.py` (soak monitoring); the CLI commands `preflight`, `deploy`, `prospective-status`, `report`, `validate`, `incident`, `correct`.
`PROSPECTIVE_PAPER` is a reporting category and evidence class of its own; every session records `period_type`, `release_version`, `git_commit`, `active_manifest_hash`, `configuration_hash`
and `deployment_id`. Evidence lives at `evidence/YYYY/MM/YYYY-MM-DD-session-id/` and is finalized (hashed, read-only, chained) at the close.

**Guarantees.** A session is prospective only in a deployed home, on the deployed real provider, for today's wall-clock ET date on or after the first eligible date, at the deployed
commit with a clean tree, with no unresolved CRITICAL incident and intact continuity; a simulated feed is refused in a deployed home. The V1 universe is OOS-locked from the first
eligible date, a static audit checks research modules never read paper or prospective data, and `PROSPECTIVE_SAMPLE_LOCKED` is recorded at five finalized sessions.

**Defects found and fixed in this phase.** (1) `EntryEngine` recorded only the approved size; the requested size is now kept in the entry record (`requested_size`) so a size the risk
engine cut is visible in evidence. (2) Startup with the market closed probed for an intraday bar that cannot exist; the gate now verifies provider connectivity instead. (3) Evidence
`ACTIVE_PAPER` sessions were indistinguishable from prospective ones; evidence classes are now `PAPER_NON_PROSPECTIVE` and `PROSPECTIVE_PAPER`. (4) Session-to-session continuity could not be
checked after snapshot pruning; the session's starting state is now recorded in its counters. (5) `validate_session` compared a session against the last position snapshot of a *later* session
and crashed on an empty store; both fixed after the multi-day soak exposed them. (6) **The validated feed could not consume the real provider.** Found by replaying a completed session's real yfinance bars through the real feed: the provider answers a 30-minute lookback
window, so every poll re-delivers bars an earlier poll already processed, and the feed classified each older bar as OUT_OF_ORDER and excluded the asset -- with the real provider most cycles would
have had no usable data. The Phase 10 tests used a source that returns only the newest bar, so nothing covered it. The feed now remembers processed bars per ticker (bounded to 256) and skips
re-deliveries silently; a never-processed older bar is still OUT_OF_ORDER, an in-response duplicate and a poll with nothing new are still DUPLICATE_BAR, real gaps still backfill or report
MISSING_BARS (regression tests in `tests/test_p11_live_feed.py` fail on the old code). On the real bars of 2026-09-18 the rehearsal went from 256 data-quality events and 16 outage onsets to 2
and 0. This is a defect in committed Phase 10 code. (7) **The first real session was data-starved by a second live-path defect** (2026-09-24, deployment on `apex-rc-5`): a live provider stamps `received_timestamp` with the wall clock at delivery, always a
moment after the scheduled cycle instant the feed is polled for, and the feed rejected `received > cycle instant` as TIME_INTEGRITY -- every bar of every asset, all morning, no entries possible. The
replay rehearsal had stamped receipts equal to the cycle instant and so masked it. `ValidatedFeed` now takes an explicit receive tolerance (default 0; production 120 s); a bar's own market time gets none
and a delivery minutes late is still rejected. A second, downstream face of the same defect appeared on `apex-rc-6`: the engine's own look-ahead check rejected bars and quotes stamped 0.2-0.8 s after
the evaluation instant. A delivery within the tolerance is now treated as available at the instant it was polled for (the bar was already complete; the real lag is reported in `FeedResult.delivery_lag`), and
an unusable quote is dropped without excluding the asset. A third live-only problem then surfaced with real data: Yahoo's daily history for one ETF was missing a session, the loader failed closed (correct
for that asset), but the signal source let the one asset's error disable the whole signal engine; it now skips only that asset (reason recorded) and the others keep trading. Those sessions (`SES-20260924` in the archived rc-5 and rc-6 homes) is a failed shakedown with no decisions, kept for audit, and is not part of the new deployment's record.
(8) The static secrets audit correctly rejected a secret-shaped literal in a new test, which was then built
at run time. None of these touches signal logic, eligibility, sizing limits or exit rules.

**Rehearsal on real bars (scratch home, NOT prospective, NOT evidence).** One full session over the real 5-minute yfinance bars of the last completed session (2026-09-18) ran through the real feed, the
frozen V1 signal source (real daily history) and the paper engine: 78 cycles, reconciled, evidence package written. The frozen rule produced no entries that day. The replay cannot reproduce live-only
behavior (the forming bar, quotes -- yfinance gives no bid/ask, arrival latency).

**What this phase could not do.** Prospective evidence exists only after real trading days. Phase 11 was built and validated offline over the labeled synthetic market, which STANDS IN for the
provider in tests and is never presented as evidence. The first real prospective session is also the first end-to-end run of the yfinance live path (intraday bars are stamped at the bar start,
quotes have no bid/ask, cycle cadence has not been observed); expect that shakedown to surface provider-specific issues, which are recorded as incidents, not hidden. Type-check, lint and build are
not configured in this repository; ad hoc `mypy` reports 24 pre-existing errors in six Phase 1-9 files and none in Phase 11 code, ad hoc `ruff` (E9, F) is clean on changed files.

**No trading strategy, model, threshold, cost assumption, universe, regime definition or portfolio limit was tuned in Phase 11.**

## Phase 12 scope (this commit): Quant Architecture Unification

Requested as a five-phase program (Phases 12-16D) inspired by FinRL-X, Qlib, NautilusTrader, VectorBT, RD-Agent(Q),
TradingAgents, FinRobot and Fincept Terminal -- architectural references only, nothing forked or copied in. Built one
phase at a time, on branch `phase12-quant-architecture` in a separate git worktree, so the running prospective deployment
(release apex-rc-8, commit `38c784b`) is never disturbed by in-progress work; nothing here is merged to `main` or
redeployed yet. Everything is additive: no existing module was rewritten, and the live entry/exit/order path is untouched.

**Audit before modifying.** Read `apex.intraday.signal_state.SignalObservation`, `apex.intraday.order.{PaperOrder,Fill}`,
`apex.intraday.position_registry.PositionRecord`, `apex.intraday.portfolio_state.PortfolioState`, `apex.intraday.risk_engine.{RiskDecision,RiskLimits}`,
`apex.research_lab.drift.ResearchEvent`, `apex.research_lab.shadow` (the existing SHADOW isolation pattern this phase's ANALYSIS label follows), and
`apex.research_lab.spec` (`DatasetDefinition`, `FeatureSetSpec`, `LabelSpec`, `ArmSpec`, `ExperimentSpec`) before writing anything, to avoid duplicating
what already exists. None of those modules changed.

**Delivered (`apex/quant/`).** `events.py`: a common typed envelope (id/timestamp/market_timestamp/source/version) with content-derived,
deterministic event ids (never `uuid4`), and `from_*` adapters projecting the existing objects above into SIGNAL / ORDER / FILL / POSITION /
PORTFOLIO / RESEARCH / GOVERNANCE events -- read-only, no new authoritative storage. `event_bus.py`: an idempotent, strictly-ordered persisted
event log (`EventBus.append` de-duplicates by id; `verify_order` checks market_timestamp never goes backwards within a stream). `replay.py`:
`project_session` builds a session's full event sequence from its existing journal and stores (each event auto-stamped with the session's own
`VersionStamp`, derived from its `PaperSessionManifest`, not a caller-supplied guess); `replay_session` reconstructs signals/orders/fills/positions/
portfolio from *only* that event sequence; `verify_against_stores` proves the reconstruction matches the session's own authoritative CSVs.
`target_weights.py`: `TargetPortfolio` / `TargetWeightTranslator` / `PortfolioAdjustment`, all labeled `TARGET_WEIGHT_ANALYSIS` (a new label, deliberately
distinct from `PortfolioType.{ACTIVE_PAPER,SHADOW,HISTORICAL_RESEARCH}`) -- an independent, explicitly-non-authoritative weight construction
(`naive_vol_target_weights`), never a substitute for the frozen V1 sizing rule in `apex.intraday.strategy_gate`. `pipeline.py`: `Protocol` interfaces
(Dataset, FeatureSet, LabelSet, Model, SignalModel, Strategy, PortfolioConstructor, RiskModel, ExecutionModel, Evaluator, Experiment), proven by
`isinstance()` against real, unmodified instances of the existing spec classes, plus three adapters (`RiskModelAdapter`, `ExecutionModelAdapter`,
`Phase7Evaluator`) that delegate to the existing `RiskEngine.evaluate_entry`, `simulate_fill` and `apex.performance.metrics` functions verbatim.
`provenance.py`: the six-field `VersionStamp` used by every new artifact from this phase on (the request's cross-phase versioning rule).

**Isolation, proven, not asserted.** `apex.ops.static_audit.quant_analysis_cannot_submit_orders` (added alongside the existing `research_cannot_read_prospective`
/ `live_order_paths` checks, and folded into `full_audit`) proves by import-closure that `apex.quant.target_weights` and `apex.quant.pipeline` cannot reach
`apex.intraday.entry_engine`, `apex.intraday.exit_engine`, `apex.ops.runtime` or the paper broker adapter. `live_order_submission_possible` is still `False`.

**Tests.** `tests/test_p12_quant_architecture.py`, 24 tests: event envelope validation and deterministic ids, timestamp-integrity rejection (naive/future),
idempotent append and duplicate-event handling, per-stream ordering (and a genuine ordering violation caught), a real short session projected and replayed
with the reconstruction verified byte-for-byte against its own stores (twice -- once confirming idempotent re-projection), multi-asset independence,
version provenance derived from a real session (not a default), target-weight construction and validation (sum-to-one, max-weight, zero-confidence/zero-
signal skip, gross-exposure scaled down never up), the translator's risk-limit overlay (per-asset clip, max-single-position-value clip, whole-book gross
scaling), protocol structural fit via `isinstance()`, the adapters' delegation verified against direct calls to the wrapped functions, and the new static
audit check.

**Verification.** Full regression suite (run inside the separate worktree, never against the deployed home): **1843 passed** (1819 before Phase 12 + 24 new),
0 failed. Ad hoc `ruff` (E9, F): clean on every Phase 12 file. Ad hoc `mypy` on `apex/quant`: 0 errors (the 2 errors `mypy` reports when the whole package is
scanned are the same pre-existing `apex/intraday/execution_model.py` errors noted in the Phase 11 section, unrelated to this work).

**What Phase 12 could not do (yet).** The Strategy/Dataset/FeatureSet/LabelSet protocols are proven structurally against the existing spec classes but have
no adapter class of their own (unlike RiskModel/ExecutionModel/Evaluator) -- there was nothing to adapt: those spec classes are already plain data, not
services with a method to wrap. The target-weight layer is not wired into `PaperSystem`'s close path at all yet (deliberately: it is exercised only in
tests, on data from already-completed sessions) -- a live hook is a Phase 13+ decision, not assumed here. Event replay currently covers one session at a
time; a multi-session, whole-deployment replay was not attempted.

**No trading strategy, model, threshold, cost assumption, universe, regime definition or portfolio limit was tuned or touched in Phase 12. Nothing here is
merged or deployed.**

## Phase 13 scope (this commit): Vectorized Research Accelerator

Also built in the `phase12-quant-architecture` worktree, undeployed. A RESEARCH ACCELERATOR, not the authoritative evaluator: `apex/quant/vector_research.py`
screens broad parameter grids as whole-array pandas/numpy operations (rolling returns, rolling z-scores, vectorized comparisons) -- no per-bar loop and,
critically, no per-candidate model refit, which is what makes it fast and also what makes it preliminary. The existing, authoritative research runner
(`apex.research.backtest.walk_forward_backtest`, which retrains `EnsembleModel` on an expanding window every `retrain_every` bars) is untouched and reused
as the comparison baseline, never reimplemented.

**The screened signal is a deliberately simple, closed-form technical proxy** (rank-normalized rolling-return momentum plus rolling mean-reversion z-score,
thresholded into a position, optionally gated by the existing `apex.regime.labeling.threshold_regime`) -- explicitly NOT the frozen APEX-V1 ensemble's own
model output, and the module's own docstring says so plainly so it is never mistaken for it. P&L reuses `apex.research.backtest.net_strategy_returns`
verbatim (the same turnover-cost formula the existing backtest and its permutation test use), so the preliminary and eventual walk-forward numbers are at
least accounted for identically even though the signal differs.

**Mandatory separation, proven.** Every `CandidateResult` carries `label = PRELIMINARY_RESEARCH` (a `ValueError` on construction with any other label);
`apex.ops.static_audit.vector_research_cannot_activate_models` (registered in `full_audit`) proves by import closure that the module cannot reach
`apex.research_lab.promotion`, `apex.research_lab.lifecycle`, `apex.ops.v1_baseline`, the entry/exit engines, `apex.ops.runtime`, or the broker adapter. The
only sanctioned path onward is `promote_to_experiment_draft`, which returns a plain `ExperimentDraft` (hypothesis text and suggested hyperparameters only --
deliberately no walk-forward window, acceptance criteria, or statistical plan, since inventing those from a preliminary screen is exactly the "post-hoc
success criteria" discipline Phase 14 explicitly forbids) for a human to turn into a real, pre-registered `ExperimentSpec` through the existing, untouched
registry. `VectorResearchAdapter.screen` retains every candidate evaluated, not only the winners; `to_shortlist` is a read-only ranking view over that full
set, so nothing is silently discarded before a human sees it (section 13.5).

**Verified.** `tests/test_p13_vector_research.py`, 17 tests: parameter-grid generation (including a genuine >1,000-candidate sweep), deterministic
content-hashed candidate ids and byte-identical results on re-run, an asset with no data skipped without stopping the others, a short series handled without
inventing a statistic, transaction cost strictly non-decreasing the return for an identical signal, the regime filter only ever reducing trade count, full
candidate retention plus a promotion handoff that returns data (never calls `preregister`), the static isolation audit, and a genuine 13.6 benchmark against
`walk_forward_backtest` on the same series (faster, and its own repeated screen is byte-identical -- reproducibility, not just speed). Full regression suite:
**1860 passed** (1843 before Phase 13 + 17 new), 0 failed. Ad hoc `ruff` (E9, F) and `mypy`: clean on every Phase 13 file (the same 2 pre-existing
`apex/intraday/execution_model.py` errors as Phase 11/12 remain, unrelated).

**What Phase 13 could not do (yet).** The accelerator screens one signal family (the momentum/mean-reversion technical proxy above); it has no plug-in point
yet for an arbitrary `SignalModel` from Phase 12's pipeline protocols. Multiple-testing correction itself (Bonferroni/Holm, as the existing research already
applies) is deliberately left to the receiving experiment, not computed here, since the accelerator's job is retention and lineage, not the statistical
verdict.

**No trading strategy, model, threshold, cost assumption, universe, regime definition or portfolio limit was tuned or touched in Phase 13. Nothing here is
merged or deployed.**

## Phase 14 scope (this commit): APEX Quant Research Factory

Also built in the `phase12-quant-architecture` worktree, undeployed. Audited first: `apex.research_lab.triggers.ResearchTrigger` / `trigger_from_event` /
`ResearchQueue` already provide idempotent, restart-safe drift-to-task queueing, and `apex.research_lab.registry.ExperimentRegistry` already provides
governed, OOS-lock-and-leakage-checked preregistration -- both untouched and reused verbatim. What did not exist: a STRUCTURED hypothesis (section 14.2's
why / what-data / what-population / what-outcome / how-measured, not the existing queue's one-line canned sentence), duplicate detection against the full
population of already-preregistered experiments (the queue only dedups against open tasks), mechanical `ExperimentSpec` drafting from a hypothesis, and a
persistent, searchable memory of hypotheses and their outcomes.

**Delivered (`apex/quant/research_factory.py`).** `StructuredHypothesis` rejects construction if any of the seven required fields is blank -- vague ideas
are refused, not filtered downstream. `ResearchIdeaGenerator.from_drift_event` deterministically expands an existing `ResearchEvent` (drift already computed
and recorded by the Phase 11 monitor) into the full structured form, tracing every field to the source event; `from_finding` assembles a human-supplied
finding (a strategy limitation, an asset-behaviour observation) the same way, inventing none of the content itself -- no LLM is used anywhere in this phase,
by design (a clean-room reimplementation of RD-Agent(Q)'s automation CONCEPT, not its code or a model dependency). `classify_hypothesis` (NEW / RELATED /
DUPLICATE) is a deterministic, inspectable word-overlap comparison against the existing hypothesis population and the registry's own `Experiment.all()` --
not an opaque model. `ResearchMemory` persists hypotheses and outcomes (idempotent by content hash) and links a drafted spec back to the hypothesis that
produced it, so `submit()` can record an outcome even though it only receives the `ExperimentSpec`. `ResearchFactory.draft_experiment` assembles a real,
valid `ExperimentSpec` from a hypothesis plus a caller-supplied `ResearchDesign` (dataset, arms, periods, walk-forward, acceptance, statistics) -- the
factory assembles, it does not invent the design's own numbers, since doing so would be exactly the post-hoc success criteria section 14.2 forbids.
`validate_prerequisites` reuses the existing spec validator and leakage checks, plus the existing OOS-lock check, verbatim. `research_schedule_decision`
implements section 14.6 (run after close, after new data, or after drift events; never when `apex.ops.resources.assess`'s own concern list is non-empty).

**Human-named submission, by design.** `ResearchFactory.submit()` requires a non-blank `created_by` and is nothing more than `registry.preregister(spec,
created_by)` -- the SAME governed, human-named call every other consequential APEX action already uses (deployment, baseline registration, incident
resolution). This is a deliberate reading of section 14.3's "Preregistration" pipeline stage: preregistering is not activating (the resulting experiment
still goes through the untouched walk-forward / OOS / shadow / explicit-approval path), but every registry-changing action in this codebase already names a
real human, and this phase preserves that discipline rather than introducing the first exception to it.

**Isolation, proven.** `apex.ops.static_audit.research_factory_cannot_activate_models` (registered in `full_audit`) proves by import closure that the module
cannot reach `apex.research_lab.promotion`, `apex.research_lab.lifecycle`, `apex.ops.v1_baseline`, the entry/exit engines, `apex.ops.runtime`, or the broker
adapter.

**Defect found and fixed within this phase's own code.** `submit()` first tried to record a hypothesis outcome keyed by `spec.preregistration_hash()` --
the SPEC's own hash, not the `StructuredHypothesis.hypothesis_id` those two are computed over different, disjoint fields and are never equal. Fixed by
recording an explicit spec-to-hypothesis link at draft time (`ResearchMemory.link_spec_to_hypothesis`), found by a test that actually checked the outcome
was recorded rather than only that `submit()` returned successfully.

**Verified.** `tests/test_p14_research_factory.py`, 17 tests: hypothesis rejection on any missing field, deterministic hypothesis ids, drift-to-hypothesis
generation tracing to its source event, a below-threshold event producing nothing, human-supplied findings, NEW/RELATED/DUPLICATE classification (each band
verified against the actual computed word-overlap ratio, not a guessed string), a duplicate never auto-rerunning, idempotent memory recording, drafting a
real valid `ExperimentSpec`, a genuine leakage failure (swapped research/validation periods) caught identically to how `preregister()` itself would catch
it, `submit()` requiring a named human and actually preregistering through the real, unmodified registry (idempotently, on a second identical submission),
refusing a spec with failing prerequisites before the registry is ever touched, an OOS lock refusing fitting on a locked window, the scheduling decision
across all four conditions, and the static isolation audit. Full regression suite: **1877 passed** (1860 before Phase 14 + 17 new), 0 failed. Ad hoc `ruff`
(E9, F) and `mypy`: clean on every Phase 14 file (the same 2 pre-existing `apex/intraday/execution_model.py` errors as Phases 11-13 remain, unrelated).

**What Phase 14 could not do (yet).** The idea generator's `from_finding` path still requires a human (or a later, evidence-grounded system) to supply the
concrete finding; nothing here observes "asset behaviour" or "research history" on its own and turns it into a finding -- that synthesis is Phase 15's job
(the AI Research Council), not this one's. Resource-aware scheduling is a pure decision function; nothing in this phase actually schedules or runs a job
(that is `apex.research_lab.triggers.ResearchQueue`'s and the existing research worker's job, both untouched and still the actual execution path).

**No trading strategy, model, threshold, cost assumption, universe, regime definition or portfolio limit was tuned or touched in Phase 14. Nothing here is
merged or deployed.**

## Phase 15 scope (this commit): APEX AI Research Council

Also built in the `phase12-quant-architecture` worktree, undeployed. Per an explicit decision at this phase's start, every "agent" is a DETERMINISTIC,
template-driven function -- **no LLM call exists anywhere in this module, no API key, no per-call cost.** This is the strictest possible reading of section
15.4's own principle ("code calculates financial facts... the LLM must not be the authoritative calculator"): with no LLM in the loop at all, there is
structurally nothing that can invent a number. A real model-backed analyst could replace an analyst class later without changing the contract
(`ResearchTask` in, `AgentOutput` out).

**Delivered (`apex/quant/research_council.py`).** `ResearchTools` implements all eleven read-only tools of section 15.5 (`get_market_data`,
`get_portfolio_snapshot`, `get_position`, `get_trade_history`, `get_performance`, `get_research_experiment`, `get_regime_history`, `get_drift_events`,
`get_benchmark`, `get_model_metadata`, `get_evidence`), each a thin wrapper reading an EXISTING store (drift observations, portfolio/position CSVs, the
finalized evidence package, daily performance, benchmarks, the manifest registry) -- nothing here computes a new number, and every call is logged
(`ToolLog`). `RestrictedTools` enforces `AllowedTools` per agent: calling a tool outside an agent's allowed list raises `PermissionError` rather than
silently no-opping. `Evidence` and `AgentOutput` implement the evidence-first design (15.3) and the exact output schema of 15.7 (Claim / Evidence /
Confidence / Contradictory Evidence / Limitations / Research Recommendation); `AgentOutput.assert_grounded` verifies every evidence reference against the
REAL tool log, so a hand-built or altered `ToolCallRecord` -- the hallucinated-data rejection mechanism -- is rejected. `AgentOutput.__post_init__` also
rejects a recommendation phrased as a trade or activation action (15.10), checked against a fixed phrase list, not merely documented as forbidden.

**Analysts (15.1).** `QuantitativeAnalyst` and `RiskAnalyst` are fully real, reading actual recorded performance/portfolio data. `TechnicalMarketAnalyst`
reports the actually-recorded regime history. Macro, Fundamental and News/Sentiment analysts report `UNAVAILABLE` and say exactly why (APEX has no macro,
fundamental or news data source at all) -- matching the project's own `OPTIONS_RESEARCH = UNAVAILABLE` precedent rather than fabricating an opinion from a
data source that does not exist. `ResearchCritic` checks for missing evidence, look-ahead (evidence whose timestamp postdates the task's `TimeBoundary`) and
causal overreach (causal language without a correlation-vs-causation caveat) -- three of the seven things section 15.6 names, chosen because they are the
three this system can check mechanically rather than merely gesture at; `ResearchSynthesizer` combines analyst outputs, takes the WEAKEST confidence among
them (never the strongest), and carries every limitation and critic finding forward rather than silently resolving a disagreement.

**Reports (15.8).** `daily_market_research_report`, `asset_review_report` and `drift_investigation_report` are fully implemented, orchestrating the
analysts/critic/synthesizer over real session data end to end. Strategy Review, Performance Review, Experiment Review and Model Review use the identical
mechanism with a different `ResearchTask`/target and were not built out individually in this phase.

**Handoff (15.9).** `council_output_to_hypothesis` hands a synthesized `AgentOutput` to the Phase 14 factory via `ResearchIdeaGenerator.from_finding`
verbatim -- the Council supplies the claim and its own limitations; it still cannot invent the four required test-definition fields any more than a human
calling `from_finding` directly could.

**Isolation, proven -- and a real defect found by it.** The static-audit check (`apex.ops.static_audit.research_council_cannot_activate_models_or_trade`,
registered in `full_audit`) initially FAILED: the module's convenience imports of `apex.ops.evidence` and (via the `OpsContext` type hint) `apex.ops.context`
transitively reached the entry/exit engine cluster and `apex.research_lab.lifecycle`. Fixed by reading the finalized evidence package and the paper stores
directly (the same discipline `apex.quant.replay` already uses) and by typing the ops parameter as `Any` rather than importing the concrete `OpsContext`
class purely for a type hint. The check now passes; this is a real instance of section 15.10 catching what it was built to catch, not a hypothetical one.

**Verified.** `tests/test_p15_research_council.py`, 25 tests: every named tool exercised and logged, `AllowedTools` enforcement, output-schema validation
(blank claim, invalid confidence, forbidden recommendation phrases), grounding (a real logged call passes, a fabricated `ToolCallRecord` is rejected, a
confident-but-unevidenced claim is rejected), each real analyst against real session data, the unavailable-data analysts saying so rather than inventing an
opinion, the critic catching look-ahead and causal overreach, the synthesizer taking the weakest confidence and surfacing disagreement rather than
resolving it silently, all three report generators end to end, the research-to-experiment handoff, and the static isolation audit. Full regression suite:
**1902 passed** (1877 before Phase 15 + 25 new), 0 failed. Ad hoc `ruff` (E9, F) and `mypy`: clean on every Phase 15 file (the same 2 pre-existing
`apex/intraday/execution_model.py` errors as Phases 11-14 remain, unrelated).

**What Phase 15 could not do (yet).** Selection bias, data leakage and overfitting (the remaining three of section 15.6's seven critic checks) are not
mechanically checkable from what a deterministic template-based analyst produces here -- they are properties of a research PROCESS (how a dataset was
chosen, whether a period was reused) that Phase 14's leakage/OOS-lock checks already cover at the experiment level; the critic does not duplicate them.
Strategy/Performance/Experiment/Model Review reports use the same orchestration mechanism as the three built reports but were not written out individually.

**No trading strategy, model, threshold, cost assumption, universe, regime definition or portfolio limit was tuned or touched in Phase 15. Nothing here is
merged or deployed.**

## Phase 16 scope (this commit): local read-only API, unified research object, and evidence graph -- Fincept itself explicitly skipped

Also built in the `phase12-quant-architecture` worktree, undeployed. **The user explicitly asked to skip the Fincept Terminal integration** (sections
16.3-16.8, 16A, 16C's Fincept framing): there is no Fincept Terminal attached to this deployment, so building screens/adapters for it would have nothing to
attach to. What was built instead is the two parts of Phase 16 that stand on their own regardless of Fincept: the local read-only API (16.1-16.2) any future
terminal or dashboard could read, and the unified research object plus evidence graph (16B/16D), proven with a full worked example (16C) that needs no
Fincept UI at all.

**Delivered (`apex/quant/api_server.py`).** All 14 endpoints of section 16.1 (`status, session, portfolio, positions, trades, signals, regimes,
performance, attribution, research, experiments, drift, governance, health`), versioned at `/api/v1/apex/...` (16.2), every response carrying the
required envelope (`timestamp, system_version, strategy_version, data_period, reporting_category, data`). Standard library only (`http.server`) -- no new
dependency was added for a single local, single-user, read-only API. `route()` is the pure core (ops, path, query -> response dict); `ApexApiServer` is a
thin, localhost-only (`127.0.0.1`) adapter around it, not started automatically anywhere. Unlike the Phase 12-15 modules, this one is DELIBERATELY allowed
broad read access to paper/session/governance state -- that is its whole purpose -- so import-closure is the wrong isolation tool here (it would have to
allow the whole module through anyway, since `/governance` legitimately needs `ops.gov.versions.all()`, a read call, from a module that ALSO contains write
methods). Its isolation is instead proven BEHAVIORALLY: `tests/test_p16_api_server.py::test_hitting_every_endpoint_changes_nothing_on_disk` hashes every
file under the deployment root, hits all 14 endpoints, and asserts the hash set is unchanged -- a concrete demonstration of section 16.8's "Fincept cannot
mutate source-of-truth state" that needed no Fincept to verify. A second test proves only GET is accepted (POST/PUT/PATCH/DELETE all return 405).

**Delivered (`apex/quant/research_case.py`).** `APEXResearchCase` (16B) links, BY ID ONLY, a trigger event, a hypothesis, an experiment, a shadow model
version and an activation -- it never copies data from those stores, so it cannot go stale or disagree with them. `ResearchCaseStore` is append-only
(idempotent `open_case`, an `update` that appends rather than overwrites, preserving the full immutable history). `trace_case` (16D, "the unified evidence
graph") walks a case's ids through the REAL stores and reports what it actually finds, stage by stage, rather than assuming a linked id is valid.

**Verified, including the full worked example (16C).** `tests/test_p16_research_case.py::test_the_full_story_drift_to_council_to_hypothesis_to_experiment_to_case_every_stage_linked_by_id`
builds the request's own example end to end with real objects, no Fincept UI required: a `ResearchEvent` is persisted exactly as the Phase 11 drift monitor
would persist one; the Phase 15 `QuantitativeAnalyst` investigates the real session's real performance data and its output is verified grounded; the Phase
14 `ResearchIdeaGenerator` turns the drift event into a structured hypothesis (and the Council's finding into a second one, via
`council_output_to_hypothesis`); the Phase 14 `ResearchFactory` drafts and submits a real, valid `ExperimentSpec` through the actual governance registry;
a case links the trigger, hypothesis and experiment ids; `trace_case` reconstructs all three stages purely from those ids, reading only the real stores,
and confirms the experiment it finds carries the exact hypothesis text the factory drafted from. `tests/test_p16_api_server.py` (12 tests) and
`tests/test_p16_research_case.py` (8 tests) together: 20 new tests. Full regression suite: **1922 passed** (1902 before Phase 16 + 20 new), 0 failed. Ad hoc
`ruff` (E9, F) and `mypy`: clean on every Phase 16 file (the same 2 pre-existing `apex/intraday/execution_model.py` errors as Phases 11-15 remain,
unrelated).

**A real bug found and fixed within this phase's own code.** `ApexApiServer.shutdown()` called `http.server.BaseServer.shutdown()` unconditionally, which
blocks forever waiting for a `serve_forever()` loop to acknowledge a shutdown request -- and hangs indefinitely if `serve_forever()` was never actually
started (a server constructed, inspected, and torn down without ever being run, exactly what one of this phase's own tests did). Fixed by tracking whether
serving actually began and only calling the blocking `shutdown()` in that case; `server_close()` alone is always safe. Found by a test that genuinely hung
the test run, not by inspection.

**What Phase 16 could not do (yet), and what was explicitly not attempted.** No Fincept Terminal integration exists (explicit scope decision, this session).
The API is read-only by construction; a future write-capable Fincept integration would need its own explicit architecture approval, per section 16.8, and
is not assumed here. `ResearchCaseStore`/`trace_case` are not wired into any automatic case-opening hook (a drift event does not automatically open a case
today); the worked example constructs one by hand, proving the mechanism works, not that it runs unattended.

**No trading strategy, model, threshold, cost assumption, universe, regime definition or portfolio limit was tuned or touched in Phase 16. Nothing here is
merged or deployed.**

## Phase 17 scope (this commit): core integration & shadow validation

Also built in the `phase12-quant-architecture` worktree, undeployed. Unlike Phases 12-16 (purely additive, offline, never touching the live path), Phase 17 wires
that architecture INTO the real `PaperSystem` -- so the audit (section 1 of the request) was redone from the actual current code, not assumed from earlier reports:
the prospective deployment's real entry point is `PaperSystem.run_session` (`apex/ops/system.py`), the real pipeline is market data -> `ValidatedFeed.poll` ->
`source.observations` -> `PaperRuntime.run_cycle` (risk/entry/exit/order/fill/position/portfolio, inside `apex.intraday.portfolio_engine.PortfolioEngine`) ->
`_daily_close` (performance/accounting/evidence). The audit also found that Phase 11's drift monitor ALREADY runs drift -> `ResearchTrigger` -> `ResearchQueue`
automatically at every close (`apex.ops.drift_monitor.DriftMonitor.run`) -- Phase 17 does not rebuild that chain, it adds the structured-hypothesis and linked-case
layer on top of it. Baseline before this phase: 1922 tests passing, deployed release `apex-rc-8` at commit `38c784b`, clean tree.

**Integration boundary.** `PaperSystem` gains `self.integration: Phase17Integration | None` (`None` by default, mirroring `self.prospective`'s own Phase 11 pattern
exactly). `on_cycle` is called AFTER the cycle's outcome is already decided (`rt.run_cycle` has returned); it can only READ `out`/`rt`, so it is structurally
incapable of influencing the decision that already happened. `on_close` is called from `_daily_close`'s existing extras-building step, additively (`_extras` now
merges `self.prospective`'s output with `self.integration`'s, never replacing either).

**Live event projection (sections 3-6).** `Phase17Integration.on_cycle` projects SIGNAL, ORDER, FILL, POSITION and PORTFOLIO events per cycle (MARKET/FEATURE/REGIME
are not separately modeled by the existing engine and are not fabricated; RISK is carried inside the ORDER/portfolio events' own risk state, not invented as a
separate type) into a per-session, content-hashed, idempotent `EventBus` -- the SAME `apex.quant.events`/`apex.quant.event_bus` from Phase 12, unmodified except for
one real bug each fixed while wiring them into a real session (see below). `HISTORICAL_REPLAY` (`apex.quant.replay.project_session`, unchanged) and
`LIVE_SESSION_PROJECTION` are proven equivalent: `tests/test_p17_integration.py::test_live_projection_and_historical_replay_agree_on_a_completed_session` runs both
over the same real session and requires the live log to verify against the real stores exactly like the offline replay does.

**Target-weight shadow (sections 7-10).** Every cycle, `_shadow_cycle` computes `naive_vol_target_weights` + `TargetWeightTranslator` from the SAME signal
observations the real engine just used, against the REAL current portfolio state (read-only: `rt.engine.position_registry`, the cycle's own already-computed
`portfolio_state`) -- and persists a `TargetWeightShadowRecord` (`mode = TARGET_WEIGHT_SHADOW`, a class deliberately separate from `apex.research_lab.shadow.
ShadowRecord`'s different, pre-existing candidate-model concept) plus a deterministic `classify_shadow_difference` verdict (`NO_DIFFERENCE / WEIGHT_SIZING_DIFFERENCE
/ RISK_DIFFERENCE / TIMING_DIFFERENCE / POSITION_STATE_DIFFERENCE / DATA_DIFFERENCE / SIGNAL_DIFFERENCE / UNAVAILABLE`). It never touches the order engine; proven
both by construction (the code path never imports it) and behaviorally (`test_target_weight_shadow_never_reaches_the_order_engine`: identical real stores with and
without it enabled).

**The critical success criterion (sections 11, 39, 49).**
`tests/test_p17_integration.py::test_a_deterministic_session_is_byte_identical_with_integration_on_or_off` runs the identical deterministic session twice -- once
with `integration=None`, once with every one of the seven kill switches on -- and asserts every real paper store (orders, fills, positions, portfolio state) is
byte-identical, excluding only the one column that is non-deterministic by design in EVERY rerun regardless of Phase 17 (`created_at`, a real wall-clock "row
written" stamp -- Phase 10's own documented limitation, not something this phase is allowed to change either). The active manifest hash is confirmed unchanged.
**This test passes.**

**Research triggers, cases, factory, Council, accelerator (sections 13-25).** `on_close` reads the `new_events` ids Phase 11's OWN drift run just recorded (never
recomputed) and, only for those, calls `ResearchIdeaGenerator.from_drift_event` (Phase 14, unmodified) and `ResearchCaseStore.open_case` (Phase 16, unmodified) --
idempotent by construction, so reprocessing the same trigger never creates a duplicate case. Research EXECUTION never runs inside the close (section 26): `on_close`
only queues; `apex/quant/research_workflow.py::investigate_case` is the OFFLINE entry point (no import of the paper engine at all -- checked directly in
`test_a_runaway_screen_cannot_reach_the_paper_engine`) a separate process calls to actually run the Council (bounded by an explicit `observation_cutoff`, section 18)
and, optionally, the vectorized accelerator as a preliminary screen (section 23-24; its own `PRELIMINARY_RESEARCH` label and the existing registry stay the only path
to a real experiment). A frozen, hashed `EvidenceBundle` (section 19) makes each investigation reproducible.

**Operations.** Evidence packages for sessions with integration attached gain one new, always-present file, `integration.json` (`{"status": "NOT_INTEGRATED"}` for
every session that never attached one -- old packages are never rewritten, `build_package` returns early for one that already has a `MANIFEST.json`). A SEPARATE
`HealthRegistry` (reusing the class, not duplicating it -- `apex.ops.health.HealthRegistry` gained an optional `components` parameter, default unchanged) tracks the
eight Phase 17 sub-systems independently of the paper engine's own health. `apex.quant.integration.IntegrationConfig`'s seven kill switches all default OFF; every
session records `integration_config_version` in its manifest (an additive, defaulted dataclass field). Four new read-only API endpoints (`/events`, `/target-
weights`, `/research-cases`, `/research-queue`) join Phase 16's, proven read-only the same way (file-tree hash unchanged across every endpoint). Failure isolation
is real, not assumed: every integration hook is wrapped so a failure is recorded as an incident and the real session proceeds exactly as if `integration=None`
(tested by deliberately sabotaging a hook mid-session). Restart/recovery reuses the same idempotent, content-hashed stores every other Phase 11+ recovery relies on.

**Defects found and fixed while wiring real data through this (not found by any offline Phase 12-16 test).**
1. `apex.quant.events.from_paper_order` serialized `order.status` with Python's `str(Enum)` (`"OrderStatus.FILLED"`) instead of `.value` (`"FILLED"`) -- every
   isolated Phase 12 test used a synthetic order stand-in that never exercised a real `OrderStatus` enum through this path. Fixed; `from_paper_order` now matches
   the CSV's own values exactly.
2. `_project_cycle`'s first draft projected SIGNAL/ORDER/FILL only, omitting POSITION and PORTFOLIO even though that information exists every cycle -- caught by
   the live-vs-replay equivalence test (event counts disagreed: 112 vs 159). Fixed.
3. `Phase17Integration.__init__` accepted a `version` parameter that stayed `None` in every real call, since the session manifest does not exist at construction
   time (before `run_session` starts) -- version provenance is now derived lazily from `rt.session` on first real use, matching Phase 12's own "derived from
   session state, never guessed" principle properly instead of only in its docstring.

**Verified.** `tests/test_p17_integration.py` (30 tests) and `tests/test_p17_research_workflow.py` (7 tests, folded into the same count below): the critical
zero-behavior-change test, live/replay equivalence, event provenance, cycle-projection idempotency, target-weight shadow generation and classification, drift-to-
case linking and its idempotency, health/scorecard/kill-switches, failure isolation, crash recovery, the 4 new API endpoints (content and read-only proof), a
5-session multi-day canary (no duplicate/out-of-order events, bounded growth of the shared stores), an honest latency benchmark (measures and reports overhead,
never claims zero), the evidence bundle's reproducibility, offline investigation, vector-screen isolation, and shadow reconciliation. Full regression suite:
**1952 passed** (1922 before Phase 17 + 30 new... plus the pre-existing suite unchanged), 0 failed. Ad hoc `ruff` (E9, F) and `mypy`: clean on every Phase 17 file
(the same 2 pre-existing `apex/intraday/execution_model.py` errors as Phases 11-16 remain, unrelated).

**Security.** `apex.ops.static_audit.integration_cannot_submit_orders` (new) proves `apex.quant.integration` cannot reach `apex.intraday.entry_engine`,
`apex.intraday.exit_engine`, `apex.ops.runtime`, or the broker adapter by import closure. `live_order_submission_possible()` remains **False**. `full_audit()`
reports zero failing checks across all 20 isolation/security checks accumulated since Phase 12.

**What Phase 17 could not do (yet), stated plainly.** Every "real prospective session" this phase actually ran was the labeled synthetic market standing in for the
real provider (the same, established discipline every phase since 11 has used for offline verification) -- nothing here has run against the real live deployment
yet; that is a separate, explicit redeploy decision, not assumed by this work. Section 40's full governance-chain regression (research -> candidate -> validated ->
shadow -> promotion pending -> explicit approval -> frozen active) was not re-run end-to-end in this phase's own tests, because Phase 8's own, already-exhaustive
test suite covers exactly that chain, untouched by anything in Phase 17 -- re-testing it here would duplicate that coverage rather than add confidence; what IS
tested here is that Phase 17's own code cannot reach any part of it (the static audit) and does not change its outcome (governance spec doc addition, this commit).
MARKET/FEATURE/REGIME are not projected as separate event types since the existing engine does not model them as separate objects; SIGNAL/ORDER/FILL/POSITION/
PORTFOLIO are, which is everything the existing pipeline actually produces. The scorecard and shadow-reconciliation-report functions exist and are tested in
isolation; nothing schedules them to run automatically yet.

**No trading strategy, model, threshold, cost assumption, universe, regime definition or portfolio limit was tuned or touched in Phase 17. Nothing here is merged
or deployed.**

## Phase 18 scope (this commit): continuous learning & adaptive strategy loop

Also built in the `phase12-quant-architecture` worktree, undeployed, purely additive. Baseline before this phase: 1952 tests passing (Phase 17's own count). Phase
18 turns completed paper trades into research WITHOUT ever letting a trade outcome directly alter the active strategy: every module here either reads
already-recorded, already-completed data, or plugs into Phase 8/14/16's existing governance chain by id -- nothing invents a second copy of hypothesis, case,
lifecycle or shadow-portfolio machinery.

**Trade-level observation, disjoint by construction (`apex/quant/trade_learning.py`).** `TradeLearningRecord` splits `EntryState` (only what was known at entry),
`OutcomeState` (what happened) and `PostTradeAnalysis` (computed afterward) into three separate, disjoint dataclasses -- literally different Python types, so
look-ahead is a `TypeError`, not a convention. `build_trade_learning_record` joins `trade_ledger.csv` and `closed_trades.csv` through `entry_candidate_id`, with NO
session-id filter on the entry-side lookup, because a position can be entered in one session and closed in a later one (a real multi-day-hold case was found in the
6-session test fixture and is asserted on directly). `classify_outcome` gives WIN/LOSS/BREAKEVEN.

**Error/success attribution, evidence-typed (`apex/quant/trade_diagnosis.py`).** `TradeErrorAnalyzer.diagnose` is deterministic and rule-based (no model, no LLM)
and returns a `TradeDiagnosis` whose every `DiagnosisStatement` is tagged `OBSERVED_FACT` (always `CERTAIN`), `INFERENCE`, or `HYPOTHESIS` (never `CERTAIN`) --
enforced at construction. A trade can surface multiple `primary_factors` at once (never forced into one explanation); `RISK_BLOCK_SIDE_EFFECT` only fires when a
position's approved size falls well below this strategy's own typical ~50% vol-target reduction (an early draft flagged every single trade before this was
tightened against real data); benchmark-relative underperformance is recorded as a named uncertainty, never treated as proof; a win gets the identical evidentiary
rigor as a loss, including an explicit "does not by itself confirm the signal" hypothesis.

**Counterfactuals, always labeled (`apex/quant/counterfactuals.py`).** Six kinds (`ENTRY_ONE_BAR_LATER/EARLIER`, `SMALLER_SIZE`, `STAYED_FLAT`, `ALTERNATE_EXIT`,
`POST_EXIT_DRIFT`), every result carrying `label = "COUNTERFACTUAL"` (enforced at construction) over the session's own already-recorded intraday bars
(`apex.ops.session.SessionStore`'s journal -- the same decode path `apex.ops.prospective` already uses, not a new market-data source). A static test confirms this
module has no import of `StructuredHypothesis`, `ResearchFactory`, or `preregister` at all -- a `CounterfactualResult` is inert data a human or the hypothesis
generator turns into evidence later, never automatically.

**Pattern detection, minimum-evidence gated (`apex/quant/trade_patterns.py`).** A `TradePattern` groups trades sharing an explanatory factor and a dimension
already recorded on the trade (entry regime, asset class) -- never a regime invented by clustering outcomes. `actionable` requires clearing EVERY configured
threshold in `LearningWindowConfig` (observation count, distinct sessions, distinct trades, distinct assets) -- a test constructs 8 observations from one session
and one asset and confirms it is still refused. Stationarity across recent/medium/long windows reuses Phase 8's own PSI+KS drift primitive
(`apex.research_lab.drift.continuous_drift`) verbatim and is recorded as evidence, never a silent override of the configured thresholds.

**The permanent learning record (`apex/quant/learning_memory.py`).** `LearningEpisode` is the missing front half of the lineage `apex.quant.research_case`
already tracks: it holds `pattern_id`/`trade_learning_ids`/`diagnosis_ids`/`hypothesis_id`/`case_id` by id only, identified by its PATTERN (never a bare trade set,
since a broad and a narrower pattern can share identical trades and are still two distinct things). Ordering (hypothesis only after pattern, case only after
hypothesis) is enforced at construction. `episode_lineage` composes this module's own front half with Phase 16's unmodified `trace_case` for the hypothesis ->
experiment -> shadow -> activation back half -- reconstructed on demand, never a second copy of any store.

**Hypothesis generation, cooldown- and family-throttled (`apex/quant/adaptive_hypothesis.py`).** `AdaptiveHypothesisGenerator` produces Phase 14's OWN
`StructuredHypothesis` (no second schema) via `ResearchIdeaGenerator.from_finding`, every field grounded in a real `TradePattern`'s own numbers. Duplicate detection
reuses Phase 14.5's `classify_hypothesis` verbatim. Two independent, deterministic (no wall-clock) throttles: a per-pattern cooldown requiring
`min_new_observations` of NEW evidence before a pattern may attempt again, and a per-batch family throttle drafting at most one hypothesis per leading
explanatory-category family per call. `rank_patterns_for_research` orders strictly by evidence breadth (distinct sessions, distinct assets, observation count) --
a test constructs a pattern with a much worse P&L and win rate but broader evidence and confirms it still ranks first. `UNEXPLAINED` has no mapped improvement
category on purpose (forcing one would fabricate a mechanism).

**Strategy candidates, one atomic diff each (`apex/quant/strategy_candidate.py`).** `StrategyCandidate` is a thin wrapper around Phase 8's own
`apex.research_lab.lifecycle.ModelVersionRegistry` -- it can create a `ModelVersion` (landing in `ModelState.RESEARCH`, same as any hand-drafted version) and point
at one by id, but has ZERO import of `apex.research_lab.promotion`, the only module that can reach `SHADOW`/`PROMOTION_PENDING`/`FROZEN_ACTIVE` (checked both by
static closure and by direct source inspection in its own test). `CandidateDiff` is a single dataclass, not a list -- atomicity is the type, not a convention.
`RETRAINING` candidates must carry a `RETRAIN_ONLY` diff and nothing else; `STRATEGY_CHANGE` candidates must carry anything else -- enforced at construction, so
the two are never confused. `strategy_id` is always an explicit parameter, never guessed from a `model_version` string (a real risk caught while building this: no
other caller of `ModelVersionRegistry.create` in the codebase derives it that way either).

**Shadow ADAPTIVE portfolio, ACTIVE vs CANDIDATE (`apex/quant/shadow_adaptive.py`).** Reuses Phase 8's `ShadowPortfolio.step`/`ShadowRecord`/`ShadowStore`/
`shadow_performance` verbatim for BOTH sides. The candidate side runs through the real, state-gated `ShadowRunner.record_bar` (still refuses to run outside
`ModelState.SHADOW`, unmodified); the active side is `ActiveShadowMirror`, replaying the strategy's OWN realized target positions through the identical
accounting formula (there is no "shadow state" for an already-`FROZEN_ACTIVE` strategy to satisfy). `step_pair` refuses to run if the two sides are given
different `cost_bps` -- "identical costs" is checked, not assumed. `AdaptiveScorecard` holds two metrics dicts side by side and computes no blended score.

**Kill switches and the emergency halt (`apex/quant/learning_safety.py`).** `LearningConfig` mirrors Phase 17's `IntegrationConfig` exactly: `enable_continuous_
learning`, `enable_auto_hypothesis_generation`, `enable_shadow_adaptation`, `enable_adaptive_research`, all defaulting OFF. `LearningHaltSwitch` has no import of
any paper-engine or order-submission code -- it can only ever stop new hypotheses from being minted (wired as an optional constructor argument into
`AdaptiveHypothesisGenerator.generate`, defaulting to no switch so existing callers are unaffected), never a running paper session. `learning_activity_report` is
pure counting (generated/cooling-down/throttled/suppressed-as-duplicate) -- reports saturation, adjusts nothing.

**The critical safety properties (`tests/test_p18_governance_safety.py`).** A single losing trade cannot clear the configured minimum-evidence thresholds, so
`AdaptiveHypothesisGenerator.generate` returns `NOT_ACTIONABLE` and nothing is ever recorded (`test_a_single_losing_trade_cannot_alter_the_active_strategy`).
Feedback contamination is blocked by Phase 8's own, unmodified `apex.research_lab.datasets.OOSLockRegistry`: a period the observed trades came from is locked, and
`assert_period_usable(..., purpose="FITTING", ...)` for that same period raises `OOSLockedError` -- only `purpose="EVALUATION"` of an already-frozen model may
touch it, and every access is recorded (`test_a_hypothesis_born_from_an_observed_period_cannot_be_evaluated_against_that_same_period`). A golden, 10-trade
deterministic fixture produces a reproducible `pattern_id` across repeated detection runs, and its full lineage (trade -> diagnosis -> pattern -> episode ->
hypothesis -> case) resolves end to end (`test_the_golden_learning_episode_has_a_deterministic_reproducible_lineage`). The full chain -- trade, loss, diagnosis,
pattern, hypothesis, candidate, the real (unmodified) `apex.research_lab.promotion` gate, shadow, scorecard, `PROMOTION_PENDING`, an explicit human `approve()` --
asserts `ctx.versions.active_version("APEX-V1")` is unchanged at every single stage until that last, explicitly-named approval call, and that an automated
approver is refused (`test_the_full_chain_leaves_the_active_strategy_untouched_until_explicit_approval`). A 150-trade, 15-batch continuous simulation (mixed
wins/losses/regimes/assets) confirms the loop never raises and that the cooldown/family-throttle mechanisms actually engage -- generated hypotheses stay a small
fraction of trades considered (`test_a_continuous_multi_session_simulation_remains_stable_and_never_floods_the_queue`).

**Security.** `apex.ops.static_audit.phase18_offline_modules_cannot_activate_models` (new) proves the seven purely-offline Phase 18 modules (trade_learning,
trade_diagnosis, counterfactuals, trade_patterns, learning_memory, adaptive_hypothesis, learning_safety) have zero import-closure reach into model activation or
order submission. `strategy_candidate` and `shadow_adaptive` legitimately import `apex.research_lab.lifecycle` (to create a RESEARCH-state `ModelVersion` and to
check a candidate's shadow state) -- exactly the same situation already documented for `apex.quant.integration` -- so
`phase18_lifecycle_modules_cannot_submit_orders_or_promote` (new) instead proves those two have zero reach into order submission OR `apex.research_lab.promotion`
specifically. `live_order_submission_possible()` remains **False**. `full_audit()` reports zero failing checks across all 22 isolation/security checks accumulated
since Phase 12.

**What Phase 18 could not do (yet), stated plainly.** No API endpoints were added: unlike Phase 17's section 28, nothing in this phase's own spec asked for one,
and every Phase 18 module is offline research over already-recorded data, not something a live session needs to expose. `StrategyCandidate` never drafts a real
`ExperimentSpec` from a diff (that remains a human or `ResearchFactory`'s own job) -- this phase's job was proving the candidate's identity, atomicity and
RETRAINING/STRATEGY_CHANGE distinction, not automating spec authorship. Nothing here is wired into a live session (`PaperSystem`/`Phase17Integration`) the way
Phase 17 wired its own modules in; Phase 18 stays a fully offline, additive layer, matching this phase's own explicit three-layer (OBSERVATION -> LEARNING ->
TRADING) separation requirement rather than an integration requirement. No daily/weekly adaptive report or dashboard was scheduled to run automatically -- the
underlying data (`learning_activity_report`, `AdaptiveScorecard`, `episode_lineage`) all exist and are tested in isolation, exactly the same caveat Phase 17
recorded for its own scorecard functions.

**Verified.** 113 new tests across 11 files (`test_p18_trade_learning.py`, `test_p18_trade_diagnosis.py`, `test_p18_counterfactuals.py`, `test_p18_trade_patterns.py`,
`test_p18_learning_memory.py`, `test_p18_adaptive_hypothesis.py`, `test_p18_strategy_candidate.py`, `test_p18_shadow_adaptive.py`, `test_p18_learning_safety.py`,
`test_p18_static_audit.py`, `test_p18_governance_safety.py`). Full regression suite: **2065 passed** (1952 before Phase 18 + 113 new), 0 failed. Ad hoc `ruff`
(E9, F) and `mypy`: clean on every Phase 18 file (the same 2 pre-existing `apex/intraday/execution_model.py` errors as Phases 11-17 remain, unrelated).

**No trading strategy, model, threshold, cost assumption, universe, regime definition, portfolio limit, or active model version was tuned, touched, or changed by
Phase 18 itself. Nothing here is merged or deployed.**

## Evaluation schedule

Deferred until Phase 10. The 30/60/90/180/252-trading-day evaluation
(originating request Section 30) cannot begin before the full engine
(Phases 1-9) is operational and has actually traded prospectively — no
partial-phase results are used to draw conclusions about whether continuous
monitoring improves performance.

## What this specification does NOT cover

Everything in Phases 2-10 of the table above. Each phase, when built, adds
its own section to this document (or a phase-specific frozen sub-spec,
following the same pattern `prospective_v1_spec.md` set for APEX-V1) rather
than silently expanding scope without a written record.

---
*This specification is the first commit of the APEX-INTRADAY-V1 era. All
subsequent intraday-engine commits reference this document and record which
phase they deliver.*
