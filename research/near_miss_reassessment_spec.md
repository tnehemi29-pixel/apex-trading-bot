# APEX Pre-Registration — First OOS Near-Miss Reassessment

**Frozen before any new analysis was run.** Committed prior to running the
evaluation script(s); commit hash/timestamp is the verifiable record.

**Object of investigation:** whether the three near-misses from
`research/2021_2024_oos_validation_report.md` contain enough evidence to justify
a new, separately pre-registered hypothesis — not an attempt to modify, tune, or
rescue them. No regime threshold, feature, signal, entry/exit rule, position
sizing, or trading frequency is changed anywhere in this experiment.

## Candidates and their unchanged current status

| Candidate | Original finding | Status (does not change here) |
|---|---|---|
| SPY / Bull-High-Vol | Sharpe 1.15, permutation p=0.0002, but bootstrap CI [-0.36, 2.67] crosses zero | NOT SUPPORTED (inconclusive-leaning) |
| IWM / Bull-High-Vol | Sharpe 0.92, permutation p=0.0002, bootstrap CI [-0.33, 2.25] crosses zero | NOT SUPPORTED (inconclusive-leaning) |
| XLF / Bull-Low-Vol | Sharpe 1.46, bootstrap CI [0.22, 2.98] (excludes zero), permutation p=0.0084 vs. 0.00833 bar | NOT SUPPORTED (missed by 0.00007) |

## Critical pre-analysis finding: data-availability check (Section 4)

Before any statistic was computed for this experiment, the available-period
question was checked honestly, per the instruction to stop rather than reuse
already-seen data:

- **SPY and IWM: no genuinely independent period is currently available.**
  `research/regime_purity_cross_asset_report.md` (commit `2103a25`) already
  computed and reported quarterly return statistics for SPY and IWM across
  their full available history, **including 2025–2026** — the only calendar
  window that would otherwise be untouched. That exposure, even though for a
  different analytical question (regime purity, not Bull/High-Vol
  significance), means a "blind" replication test for SPY/IWM Bull/High-Vol
  cannot honestly be constructed right now. **Per Section 4's explicit
  instruction, this experiment STOPS for SPY and IWM** rather than manufacture
  a test on data already seen. Both are classified INCONCLUSIVE **due to data
  exhaustion, not weak evidence** — a different, more specific reason than
  their original "bootstrap CI crosses zero" finding, and that original finding
  is not altered.
- **XLF was never touched by the regime-purity investigation** (only SPY, IWM,
  and VEA-as-reference were examined there). XLF's 2025–2026 window is
  genuinely untouched. **This experiment proceeds with a real replication test
  for XLF only.**

## XLF replication test specification

Identical construction to the VEA second-OOS test
(`research/vea_second_oos_spec.md`): frozen signal (momentum+mean-reversion
ensemble, 20-day lookback, 5-day horizon), frozen sizing (10% vol target, 1.0x
leverage), frozen regime (Bull/Low-Vol only, unmodified `threshold_regime`),
primary cost 5bps. **Independent period: 2025-01-01 to the last available
complete trading day.** No parameter is tuned using this new data.

## Primary question

Does the XLF Bull/Low-Vol effect (which missed the original threshold by
0.00007) replicate on genuinely independent 2025–2026 data? This is a
replication test, not an optimization exercise — the question is whether the
effect is real, not whether it can be made to look profitable.

## Minimum sample size

Same floor as every prior test in this line of work: **60 regime-observations**.
Below that, XLF's result is INCONCLUSIVE regardless of point estimate.

## Statistical tests

Sharpe, bootstrap 90% CI (n=2000, block=10), permutation test (**n=5000**,
floor p≈0.0002), max drawdown, profit factor, win rate, annualized return/vol,
number of trades, average/median trade (per holding-episode, same definition
used in the VEA Q3 decomposition), total return.

## Multiple-testing correction

Three pre-specified candidates were named at the start of this investigation
(SPY, IWM, XLF), even though two are stopped before any new test statistic is
computed. **The correction is pre-registered for the full family of three,
not reduced to one because two were stopped: α = 0.05 / 3 ≈ 0.0167.** This is
the honest, conservative choice — using a looser correction just because two
candidates dropped out would itself be a form of bar-lowering, which Section 13
explicitly prohibits.

## Success / failure criteria (XLF; decided now)

**REPLICATED:** bootstrap 90% CI excludes zero and is positive, permutation p
< 0.0167, Sharpe ≥ 0.3 (same economic floor used throughout this project's
prior tests), survives to 25bps conservative cost, and passes the same
concentration check as before (no single quarter >50% of total return, ≥1 year
represented).
**PARTIAL:** directionally positive and passes at least one of
{bootstrap excludes zero, permutation significant} but not all REPLICATED
conditions.
**INCONCLUSIVE:** fewer than 60 regime-observations.
**FAILED:** Sharpe negative or bootstrap CI excludes zero on the negative side,
or permutation shows no timing skill (p ≥ 0.0167) alongside a weak/negative
point estimate.

## Cost sensitivity (XLF)

0, 5, 10, 15, 25 bps, as specified.

## Temporal stability (XLF)

Reported by calendar year and quarter within the 2025–2026 window (same
convention as the VEA second-OOS report) — subperiods are whatever calendar
years/quarters exist in the data, not chosen after seeing performance.

## Placebo test (XLF)

Same circular-shift-of-regime-labels methodology used in every prior test in
this project (500 shifts).

## Cross-asset comparison

Reported descriptively only: SPY and IWM's *original* first-OOS findings
(unchanged, not recomputed) are placed alongside XLF's new result to note
whether a pattern is visible across "equity index / small-cap / financials" —
without combining them into a single pooled test, since they were never a
single pre-registered joint hypothesis and doing so now would not be
principled.

## Decision rule (restated, binding)

If XLF fails or is inconclusive too: per Section 15/19 of the originating
protocol, this does **not** trigger another regime/ETF search. The next
question becomes whether VEA represents a genuinely distinct, asset-specific
phenomenon rather than evidence of a broadly generalizable APEX edge — and
that determination is made in the final report, not deferred into another
ad hoc search.

---
*Committed prior to running `scripts/xlf_near_miss_replication.py`.*
