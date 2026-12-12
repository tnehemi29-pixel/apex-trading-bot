# APEX-PROSPECTIVE-V1 — Frozen Specification

**This document freezes the strategy before any prospective (forward,
genuinely out-of-sample) paper-trading day runs under it.** Anchored at git
commit `c75d151bc048367656c0fa64ac0587d695bd5cc4` (all research through the
TLT structural-break investigation) — this spec's own commit is the first
APEX-V1 commit. From this point forward, per Section 33 of the originating
request: **DISCOVER → FREEZE → OBSERVE → EVALUATE, not
DISCOVER → TRADE → MODIFY → BACKTEST → REPEAT.**

## Version

**APEX-V1**. Any future change of any kind becomes APEX-V2 (or later),
separately documented in `research/version_history.md`, separately validated,
never silently merged into V1's history.

## Universe (frozen, no opportunistic additions/removals)

VEA, XLF, SPY, IWM, TLT, IEF, SHY, AGG — exactly the 8 instruments specified.
If any instrument produces no valid signal on a given day, the record is
`NO SIGNAL` — no trade is forced.

## Design decision: uniform rule across the universe (stated explicitly)

Earlier research validated *different* regime/ticker pairs individually (e.g.
SPY and IWM's original near-miss was Bull/High-Vol; VEA, XLF, TLT's tested
pairs were Bull/Low-Vol). **V1 does not assign each ticker its own
"historically best" regime.** Doing so now, after seeing which regime worked
best per ticker, would be exactly the retroactive per-asset optimization
Section 2 prohibits. Instead, **V1 applies one single, uniform rule to the
entire 8-ticker universe: gate on Bull/Low-Volatility only** — the regime this
whole research thread has centered on, tested (with varying success) on VEA,
XLF, and TLT, and one of IWM's two significant original pairs. This makes V1 a
clean, honest test of whether the Bull/Low-Vol signal generalizes across a
fixed universe going forward, not a cherry-picked configuration.

**Consequence for SPY and IWM, stated per Section 21 of the originating
request:** they were not cleanly validated OR invalidated in the near-miss
reassessment (data exhaustion, not weak evidence). Their V1 performance under
the uniform Bull/Low-Vol rule is genuinely new prospective evidence, not a
retest of their original Bull/High-Vol finding — this is a related but
distinct question, stated plainly so results aren't misread later as
confirming or refuting the original SPY/IWM near-miss.

**Consequence for IEF/SHY/AGG:** these were only examined as duration-effect
context in the TLT investigation, never run through the full validation
pipeline. Their V1 performance is entirely new evidence, gathered
prospectively rather than retrospectively for the first time in this project.

## Frozen strategy definition

- **Regime:** Bull / Low Vol only, via the existing, unmodified
  `threshold_regime` classifier (rule-based: trailing 20-day return sign,
  realized 20-day vol vs. its own expanding median).
- **Alpha models:** `MomentumModel(lookback=20, horizon=5)` +
  `MeanReversionModel(window=20, horizon=5)`, combined in `EnsembleModel`
  (precision-weighted, weights fit on training data only, frozen per refit).
- **Walk-forward:** expanding window, `min_train_periods=756` (~3 years),
  `retrain_every=21` (~monthly), per ticker independently.
- **Position sizing:** `volatility_target_sizing`, `target_annual_vol=0.05`,
  `max_leverage=0.5`, `min_confidence=0.05` — the reduced live-trading size
  already in use for SPY since the "smaller trades" decision earlier in this
  project, applied uniformly now to the full universe. (Sharpe is invariant to
  uniform position scaling — this differs from the research parameterization
  [0.10/1.0] used in the validation reports only by a constant scalar, not a
  different hypothesis.)
- **Transaction cost:** 5 bps one-way, per instrument.
- **Data source:** Yahoo Finance via `YFinanceProvider` (research-grade, as
  labeled throughout this project).
- **Execution:** `AlpacaPaperBroker` — paper account only, `paper=True`
  hard-coded, no live-money path exists anywhere in this codebase.
- **Cadence:** once per trading day (matches the signal's own daily-decision,
  5-day-horizon design — not intraday, per the reasoning already established
  when the daily job was first built).
- **Duplicate-order guard:** unchanged (checks open/pending orders per
  symbol before submitting, per the fix in commit `4b0c434`).

## No retroactive modification (binding, restated)

Once V1 begins: no change to thresholds, features, indicators, holding
period, position sizing, universe membership, or any parameter — regardless
of observed performance, for any duration (a day, a week, months). A losing
stretch does not trigger a change; a winning stretch does not trigger
increased risk. Any proposed change is a new, separately pre-registered
hypothesis, tested on historical data first, becoming APEX-V2 only after its
own validation — never a live edit to V1 mid-flight.

## Evaluation schedule (fixed now, not adjusted for performance)

Formal evaluations at **30, 60, 90, 180, and 252 trading days** of prospective
operation, counted from V1's first live trading day. None of these have
occurred yet — V1 has not traded a single prospective day as of this
document's commit. Final classification (PROMISING / INCONCLUSIVE / FAILED /
ROBUST) is made only at the 252-day mark, per the originating request's
Section 32 criteria — "ROBUST" requires demonstrated persistent risk-adjusted
outperformance after costs, not merely a positive return.

## Benchmarks

Each instrument's own buy-and-hold, plus SPY buy-and-hold as the project's
primary broad-market reference throughout.

## What this specification does NOT cover (deferred, stated honestly)

- A live interactive web dashboard (Section 26) — out of scope for the same
  reason stated when the original daily job was built: this project produces
  file-based reports (markdown/CSV), not a hosted web application. A
  structured markdown "dashboard snapshot" is produced instead, clearly
  labeled **PAPER TRADING — NOT REAL MONEY**.
- Weekly and monthly report *content* — the code to generate them is built
  alongside V1, but there is no data to report until enough prospective
  trading days actually occur.
- The 252-day final evaluation itself — cannot happen before 252 trading days
  have genuinely passed.

---
*This specification is the first commit of the APEX-V1 era. All subsequent
prospective-trading commits reference this document.*
