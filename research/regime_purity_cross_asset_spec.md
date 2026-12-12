# APEX Pre-Registration — Regime Purity Cross-Asset Replication (SPY, IWM)

**Frozen before any SPY or IWM quarter is examined.** Committed prior to running
the search script; commit hash/timestamp is the verifiable record.

**Object of investigation:** the explanatory variable "Bull/Low-Vol regime
purity" itself — not the APEX trading strategy. Nothing below changes any regime
definition, signal, entry/exit rule, position sizing, or feature of the existing,
frozen strategy, regardless of outcome.

## Research question

Does Bull/Low-Volatility regime purity (the fraction of a quarter's trading days
classified Bull/Low-Vol) generalize as an explanatory variable across SPY and
IWM, or was the pattern observed for VEA (`research/vea_q3_concentration_report.md`)
specific to that one instrument?

## Primary hypothesis

> Quarters with ≥90% Bull/Low-Volatility regime-day purity produce stronger
> same-quarter market-neutral regime returns than quarters below that threshold.

## Assets

**Primary test:** SPY, IWM. **Reference only, not re-run:** VEA — its original
result (`research/vea_q3_concentration_report.md`, `research/research_log.md`)
is quoted for comparison, never recomputed or altered. No ETF beyond SPY/IWM/VEA
is added to this experiment after seeing results — that would be exactly the
undisclosed-multiple-comparisons problem the survivorship guard exists to catch.

## Historical period

Full available regime-classified history for each ticker (walk-forward OOS
window, `min_train_periods=756`, same as every prior test in this project) —
from shortly after the classifier's own warm-up through the last **complete**
calendar quarter before today (2026 Q2; 2026 Q3 is in progress as of this
writing and is excluded, see below).

## Purity threshold

**≥90%**, unchanged from the VEA investigation. This threshold was derived
during that prior work and is not re-derived, re-optimized, or adjusted here
regardless of what SPY/IWM show.

## Exclusion rules / incomplete quarters

A calendar quarter is excluded from all analysis (both descriptive and
predictive) if it has **fewer than 55 recorded trading days** (a complete
quarter typically has 61–64) — this removes the current in-progress quarter and
any truncated quarter at the start of available history. Excluded quarters are
listed in the report, not silently dropped.

## Performance measurement (frozen; avoids the unstable ratio found in the VEA work)

For each included quarter: quarterly return (sum of daily market-neutral,
regime-demeaned returns on Bull/Low-Vol days within that quarter — identical
methodology to the VEA investigation: `demean_positions_causal` +
`net_strategy_returns` at 5bps cost), quarterly realized volatility (std of those
daily returns, annualized), maximum drawdown within the quarter, win/loss
indicator (return > 0), Bull/Low-Vol day count, total trading day count, and
purity (day count ÷ total days). **No ratio of the form "single-day or
single-trade contribution ÷ quarterly return" is used anywhere in this
experiment** — that statistic was found to be numerically unstable near
zero-total quarters in the VEA work and is retired, not reused.

## Primary comparison

High-purity (≥90%) vs. other (<90%) quarters, per asset: mean/median return,
mean/median difference, win rate, volatility, max drawdown, full return
distribution, 95% bootstrap CI on the mean difference (quarter-level resampling,
n=5000), and a permutation test on shuffled high-purity/other labels.

## Statistical test

Permutation test, **n = 10,000** (measurement floor p = 1/10,001 ≈ 0.0001),
two-sided, on the difference in group means. This same mechanism is also used to
satisfy the placebo-analysis requirement below (Section 12 of the originating
request) — explicitly noted as one test serving both purposes, not two separate
fabricated procedures.

## Multiple-testing correction

**Bonferroni across the 2 primary hypotheses (SPY, IWM): α = 0.05 / 2 = 0.025.**
VEA is not counted in this correction — it was already independently tested and
reported before this experiment existed. Both unadjusted and Bonferroni-adjusted
p-values are reported for each asset.

## Sample-size floor (decided now)

A per-asset result is classified **INCONCLUSIVE regardless of its p-value** if
fewer than **5 qualifying (≥90% purity) quarters** exist for that asset. Applying
this rule retroactively and for consistency: VEA's own n=3 would also fail this
bar — noted for interpretive consistency, not used to alter VEA's already-filed
conclusion (Section 15 below).

## Predictive vs. descriptive — the critical distinction (frozen design)

Two separate analyses, clearly labeled, because they answer different questions:

- **Descriptive** (same as the VEA investigation): a quarter's own purity vs.
  that same quarter's own realized return. This shows *association*, not
  *prediction* — you could only know a quarter's full-quarter purity after most
  of the quarter had already happened.
- **Predictive, leakage-free** (new in this experiment, addressing the gap in
  the VEA work): **prior-quarter purity → next-quarter return.** For quarter Q,
  use quarter (Q-1)'s purity (computed entirely from data available before Q
  began) to predict Q's realized return. Only this second version may ever be
  described as "predictive" or "actionable" — the descriptive version is never
  characterized that way in the final report, regardless of how strong the
  association looks.

## Time stability (periods predefined now, not chosen after seeing results)

Three predefined eras: **Early** (2010–2015), **Middle** (2016–2020), **Recent**
(2021–2026). Each asset's high-purity vs. other comparison is reported within
each era separately, to check whether any relationship is era-dependent rather
than a stable, generalizable property.

## Classification (decided now)

Per-asset: **SUPPORTED** if bootstrap CI on the mean difference excludes zero
AND is positive, permutation p < 0.025 (Bonferroni-corrected), and ≥5 qualifying
quarters exist. **NOT SUPPORTED** if the above fails with adequate sample size.
**INCONCLUSIVE** if <5 qualifying quarters.

Overall, across SPY + IWM (+ VEA as context): **REPLICATED** if both SPY and IWM
are SUPPORTED. **PARTIALLY REPLICATED** if exactly one is SUPPORTED (or
SUPPORTED-but-INCONCLUSIVE mix). **NOT REPLICATED** if neither is SUPPORTED and
both have adequate sample size. **INCONCLUSIVE** if either lacks the sample-size
floor and neither is SUPPORTED.

## Stop conditions (restated, binding)

If the relationship fails to replicate: the purity threshold is not lowered,
searched, or re-optimized; no additional regime is added; the failure is
recorded as-is. If it succeeds: it is not added to the trading strategy —
success here only justifies proposing a *new*, separately pre-registered,
genuinely prospective test of whether purity provides usable predictive
information, never an immediate feature addition.

## Current status, restated (not upgraded or downgraded by this experiment alone)

- VEA Bull/Low-Volatility strategy: **PARTIAL REPLICATION** (unchanged).
- VEA Q3 concentration explanation: **PLAUSIBLE BUT UNCONFIRMED** (unchanged).

Both remain as filed until a formally pre-registered test — not this exploratory
cross-asset check by itself — says otherwise.

---
*Committed prior to running `scripts/regime_purity_cross_asset_analysis.py`.*
