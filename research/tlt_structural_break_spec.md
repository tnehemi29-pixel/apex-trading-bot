# APEX Pre-Registration — TLT Structural Regime-Break Investigation

**Frozen before any TLT performance-by-era number was examined.** Committed
prior to running the main analysis; commit hash/timestamp is the verifiable
record. Data-availability checks (ticker fetchability) and regime-day *count*
checks (structural facts, not performance) were performed before this document
was written — no return or Sharpe figure was examined first; see "Pre-analysis
audit findings" below for exactly what was checked and why that doesn't
constitute peeking at results.

**Object of investigation:** diagnosis only. No regime threshold, feature,
signal, entry/exit rule, position sizing, or trading frequency is changed
anywhere in this experiment, regardless of outcome.

## Primary research question

Did the relationship between APEX's Bull/Low-Volatility signal and TLT returns
materially change around the 2022 rate-hiking regime? The answer is not assumed
in advance.

## Pre-analysis audit findings (data/implementation checks, not performance)

Performed and documented before writing this spec:

1. **Data integrity:** TLT data (2010–2026) is clean — zero validation
   warnings, zero duplicate timestamps, chronological, zero missing values.
2. **No TLT-specific code path exists.** `walk_forward_backtest`,
   `demean_positions_causal`, `net_strategy_returns`, and `threshold_regime`
   are the exact same, already-unit-tested (121 tests, including explicit
   no-lookahead tests) functions used for every other ticker in this project
   (VEA, XLF, SPY, IWM, etc.) — there is no asset-specific branch that could
   contain a TLT-only bug.
3. **Regime classification face-validity check:** in 2022 (the well-documented
   worst year in TLT's history, -29.4% price return, matching public record),
   the classifier labels 251 days as Bear/High-Vol (192) or Bull/High-Vol
   (59) and **zero** as Bull/Low-Vol or Bear/Low-Vol — i.e., the classifier
   correctly recognized 2022 as a high-volatility, non-Bull/Low-Vol year. This
   is a sensible, expected result, not a mislabeling bug.
4. **Consequence for periodization:** because there are zero Bull/Low-Vol
   regime-days for TLT in 2022 itself, the strategy's actual regime-day
   exposure in 2021–2024 clusters into two windows: 47 days in Jan–Sep 2021
   (pre-hike) and 65 days in Jun 2023 + Mar/May/Sep 2024 (post-hike
   stabilization) — a **day-count fact**, not a return or performance number,
   checked to inform sensible periodization (see below), not to select
   favorable dates.

This audit does not conclusively rule out a subtler implementation issue, but
finds no evidence of one, and the shared/tested code path significantly limits
where such a bug could hide. Full audit detail goes in the final report.

## Periods (frozen, justified independently of APEX performance)

Based on well-documented, independently-known U.S. monetary policy history
(Federal Reserve funds rate path), not on any performance figure:

- **Pre-hike / ZIRP-QE era:** 2013-01-01 to 2021-12-31 (federal funds rate at
  or near zero for nearly this entire span; overlaps the original discovery
  period).
- **Hiking / transition era:** 2022-01-01 to 2023-12-31 (federal funds rate
  raised from ~0.25% to ~5.5%, the fastest hiking cycle in decades — public
  record, independent of this project).
- **Post-hike / higher-for-longer era:** 2024-01-01 onward (rate held high,
  hiking cycle over per public record).

This matches the example periodization already suggested in the originating
request; it is used as-is rather than re-derived, and is not adjusted after
the fact.

## Market variables (frozen list)

**^TNX** (10-year Treasury yield), **^IRX** (13-week/3-month yield, used to
construct yield-curve slope as TNX − IRX), **^VIX**. All confirmed fetchable.
Equity-market regime context reuses SPY's already-computed regime
classification (no new equity data pull needed). Credit-spread data (e.g.
investment-grade/high-yield spreads) is not included — not reliably available
through the project's existing data provider — and this is stated as a
limitation, not silently worked around.

## Rate-environment classification (frozen thresholds, decided now)

Using trailing 60-trading-day change in ^TNX at each date: **Rising** if
change > +0.25 (25bps), **Falling** if change < −0.25, **Stable** otherwise.
These thresholds are fixed now and not adjusted after seeing which
classification produces which result.

## Structural-break methodology

**Primary method:** pre-registered era comparison (the three periods above) on
Bull/Low-Vol market-neutral regime returns — Sharpe, mean return, expectancy,
win rate, trade count per era, with a permutation test (era labels shuffled,
n=5000) on the pairwise mean-return differences.

**Robustness checks (secondary, not used to override the primary method):**
(a) rolling 252-trading-day Sharpe of the regime-return series, sampled
quarterly, to distinguish sudden vs. gradual deterioration; (b) rolling
correlation between the ensemble's raw `expected_return` signal and the
actual forward 5-day TLT return (matching the model's own horizon), computed
separately pre-2022 and 2023-onward, to test whether the *signal-outcome
relationship itself* changed, not just total P&L (per the originating
request's Section 8 distinction).

## Relationship analysis

Signal-outcome correlation (raw `expected_return` vs. realized forward
return) is the primary test of whether the underlying relationship changed,
as opposed to merely comparing period totals, which conflates position
sizing/regime-day-count effects with the signal's actual predictive content.

## Placebo / null calibration

The same pre/post Sharpe-difference methodology is applied at three
**arbitrary** alternative split points (2016, 2018, 2020 — chosen for having
no known major monetary-regime significance, not selected after seeing
results) to calibrate how large an era-to-era Sharpe gap occurs under
"normal" conditions, for comparison against the 2022 split's gap.

## Comparative assets (pre-registered, not a strategy search)

**IEF** (7–10yr Treasuries), **SHY** (1–3yr Treasuries), **AGG** (broad
aggregate bond market) — same regime backtest and era-split methodology
applied to each, purely to determine whether any deterioration is
TLT-specific or a broader fixed-income/duration phenomenon. A natural,
economically motivated hypothesis given this design (stated now, tested
honestly, not treated as guaranteed): if the effect is duration-driven,
degradation should scale with duration (TLT worst, IEF less, SHY least).
These three are not scanned for a "replacement" signal — per Section 13 of
the originating request, they are context only.

## Statistical methodology

Sharpe, mean/median return, max drawdown, profit factor, win rate, trade
count, average trade (per holding episode, consistent with prior reports),
volatility — per era, per asset. Permutation test (n=5000, era labels
shuffled) for era-to-era differences.

## Success / failure / classification criteria (decided now)

Per Section 17 of the originating request, the final classification will be
exactly one of: RANDOM/INCONCLUSIVE, IMPLEMENTATION FAILURE, REGIME-DEPENDENT,
STRUCTURAL BREAK, or UNEXPLAINED FAILURE. Decision rule: **IMPLEMENTATION
FAILURE** only if the audit (above, extended in the final report) finds a
concrete bug — not merely because a result looks unusual. **STRUCTURAL
BREAK** if the pre/post-2022 era comparison shows a statistically distinguishable
(permutation p<0.05) and economically large sign/magnitude change AND this
gap is clearly larger than the placebo-calibrated "normal" era-to-era
variation from the arbitrary split points. **REGIME-DEPENDENT** if performance
differs by rate environment (rising/falling/stable) in an interpretable way
without necessarily being a single sharp "break." **RANDOM/INCONCLUSIVE** if
the placebo calibration shows era-to-era gaps of similar or larger magnitude
occur at arbitrary, economically meaningless split points too. **UNEXPLAINED**
if none of the above can be established with reasonable confidence.

## Non-negotiable constraints (restated)

No parameter, threshold, or feature change follows from this investigation,
regardless of classification. If a structural break is found, the next step is
a *separate*, independently pre-registered experiment on regime-break
*detection* — never a same-session "fix."

---
*Committed prior to running `scripts/tlt_structural_break_analysis.py`.*
