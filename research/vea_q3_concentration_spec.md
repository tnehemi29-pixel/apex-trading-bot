# APEX Pre-Registered VEA Q3 Concentration Investigation

**Frozen before any 2025 Q3 decomposition, market-context data, or historical
analogue search was performed.** Committed prior to running the analysis; the
commit hash/timestamp is the verifiable record. Data-availability existence
checks (which tickers can be fetched at all) were performed before this file was
written — no return, correlation, or value from any of them was examined.

**Object of investigation, not modification:** the exact frozen VEA Bull/Low-Vol
strategy from `research/vea_second_oos_spec.md` (unchanged: state definitions,
regime thresholds, features, signal, sizing, costs, frequency). This experiment
produces knowledge about that fixed strategy — it does not change it, tune it, or
add features to it, regardless of outcome.

## Pre-registered questions

1. What market conditions were present during 2025 Q3 that may explain the
   unusually high (67.2%) contribution to second-OOS total return?
2. Was VEA's Q3 performance associated with unusually strong international
   equity returns generally, or something specific to VEA?
3. Was the strategy's Q3 performance primarily driven by: VEA's underlying
   return, the Bull regime, low volatility, momentum, currency effects, sector
   composition, a specific macro environment, or a small number of trades?
4. Does the same type of market environment (once characterized) appear
   elsewhere in the historical record?
5. Does the strategy perform similarly during other periods with comparable
   characteristics?

## Explanatory vs. predictive — stated up front

This experiment is **explanatory**: understanding what happened in Q3 2025 using
information that was, in principle, observable *during* that quarter (no
lookahead into how Q3 subsequently resolved). It is explicitly **not**
predictive, and nothing found here is converted into a new trading feature,
threshold, or rule. Any prospective use of a finding here requires its own
future, separately pre-registered, genuinely out-of-sample test — never a retrofit
onto data already examined.

## Decomposition methodology (frozen before running)

Using the exact position/return series already computed for the second OOS test
(same walk-forward backtest, same regime filter, same market-neutral demeaning —
no recomputation with different parameters):
- Per-day contribution within Q3 2025, ranked descending by absolute contribution.
- Cumulative contribution curve (fraction of Q3 total return explained by the
  top-N days).
- Top 1 / top 5 / top 10 days' contribution; top 10% of days' contribution.
- Number of position-change ("trade") events within Q3 vs. total Q3 regime-days.
- Regime decomposition for Q3: Bull/Low-Vol days vs. all other VEA regime-days in
  the same quarter, and each bucket's return contribution.

## Market-context variables (frozen list, decided now — not expanded after seeing correlations)

For Q3 2025 (and, where relevant, the surrounding weeks): **VEA, SPY, QQQ, IWM,
VXUS, EFA** (international/US benchmarks, all confirmed fetchable), **UUP** (USD
index proxy), **^VIX** (volatility), **^TNX** (10-year Treasury yield, rate-
environment proxy). No indicator is added to or dropped from this list after
looking at any result. If a variable turns out irrelevant, that is reported as a
negative finding, not silently omitted.

## Relative-performance methodology

VEA vs. VXUS/EFA over Q3 2025: absolute return, relative return, volatility,
drawdown, Sharpe. Purpose: determine whether Q3's contribution reflects VEA
specifically or broad participation in an international-equity move — reported
factually, not chosen to favor either conclusion.

## Historical analogue test — two-stage freeze (critical anti-p-hacking step)

This is run in two committed stages, exactly as requested:

- **Stage A (this document):** freezes *only the methodology* — which variables
  characterize an "environment" (the frozen list above), and the procedure: (i)
  characterize Q3 2025 numerically on those variables, (ii) freeze specific
  numeric similarity thresholds derived from that characterization in a **separate,
  second commit** (`research/vea_q3_similarity_criteria.md`) *before* touching
  historical data with those thresholds, (iii) only then search history for
  matching windows.
- **Stage B (separate follow-up commit, before the historical search runs):**
  the actual frozen numeric criteria (e.g. specific ranges for realized
  volatility, trailing momentum, VIX level) — written and committed *before*
  any historical window is evaluated against them. The criteria will not be
  adjusted after seeing which historical periods they select.

## Conditional performance methodology

For each historical period matching the Stage-B criteria: number of periods,
number of trades, average/median return, Sharpe, max drawdown, win rate, profit
factor, distribution of outcomes — compared against non-matching periods from the
same overall dataset. Question asked: "does this environment historically
correspond to stronger performance," not "can a favorable historical period be
found."

## Placebo / null check

Compare Q3's observed concentration (top-N-day contribution share) against: (a)
the concentration distribution from randomized/circularly-shifted periods of the
same length elsewhere in the VEA history, and (b) the concentration typically
observed in *other* quarters of the already-computed OOS-period return series.
One comparison alone is not treated as definitive.

## Survivorship / selection guard

This investigation stays scoped to VEA — the asset already selected by the prior,
separately pre-registered tests. No other ETF is scanned for "similar behavior"
as a way of manufacturing confirmation; that would be a different, undisclosed
multiple-comparisons problem layered on top of an already-completed test.

## Classification (decided now)

- **GENERALIZABLE ENVIRONMENT** — historical analogues (Stage B criteria)
  consistently show similarly strong APEX performance.
- **PLAUSIBLE BUT UNCONFIRMED** — Q3's environment appears unusual and a
  plausible explanatory story exists, but historical-analogue evidence is
  insufficient (too few matching periods, or mixed results) to confirm it.
- **PERIOD-SPECIFIC** — historical analogues do not show similar performance;
  Q3 looks idiosyncratic.
- **UNEXPLAINED** — no credible explanation can be established from the
  available data. This is an acceptable, honest outcome and will not be forced
  into one of the other three categories.

## Non-negotiable constraints (restated)

No change to the strategy, regime thresholds, features, signal, sizing, or costs
follows from this investigation, regardless of classification. No Q3-specific
rule is added. The PARTIAL REPLICATION verdict from
`research/vea_second_oos_report.md` stands unless and until a *new*,
independently pre-registered, genuinely out-of-sample test says otherwise.

---
*Committed prior to running `scripts/vea_q3_concentration_investigation.py`.*
