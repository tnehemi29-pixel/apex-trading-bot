# Regime Purity Cross-Asset Replication — SPY and IWM

**Date:** 2026-08-10
**Methodology frozen in:** `research/regime_purity_cross_asset_spec.md` (commit `6207695`, committed before any SPY/IWM number was examined)
**Script:** `scripts/regime_purity_cross_asset_analysis.py`

## Executive Summary

The VEA regime-purity finding (PLAUSIBLE BUT UNCONFIRMED at n=3) was tested for
generalization across SPY and IWM using a pre-registered, Bonferroni-corrected,
leakage-free design. **Both assets are severely data-starved on the exact ≥90%
purity criterion**: SPY has only 3 qualifying quarters in over 16 years of
history; IWM has only **1**. Both fall below the pre-registered 5-quarter
sample-size floor, so both are classified **INCONCLUSIVE by design**, regardless
of their point estimates. Beyond the sample-size problem, the observed
differences are not even directionally consistent across assets or between the
descriptive and predictive framings — arguing against, not for, a generalizable
effect.

**Overall cross-asset verdict: INCONCLUSIVE.**

## Research Question

Does Bull/Low-Volatility regime purity (≥90% of a quarter's trading days)
generalize as an explanatory variable across SPY and IWM, or was the pattern
observed for VEA specific to that instrument?

## Pre-Registered Hypothesis

> Quarters with ≥90% Bull/Low-Volatility regime-day purity produce stronger
> same-quarter market-neutral regime returns than quarters below that threshold.

## Data & Methodology

Identical construction to the VEA investigation throughout: walk-forward
backtest (same signal, same sizing, same 5bps cost), quarterly market-neutral
regime returns via `demean_positions_causal` + `net_strategy_returns`, quarters
with <55 trading days excluded, purity threshold fixed at 90% (not re-derived).
Two analyses per asset, kept strictly separate:
- **Descriptive:** same-quarter purity vs. same-quarter return (association only).
- **Predictive, leakage-free:** prior-quarter purity vs. this quarter's return
  (the only version that could, in principle, be used before the return
  occurred).

Bonferroni correction applied across the 2 primary hypotheses (SPY, IWM):
α = 0.025. Sample-size floor: fewer than 5 qualifying quarters → INCONCLUSIVE,
regardless of p-value.

## SPY Results

54 qualifying quarters total.

**Descriptive:** 3 high-purity quarters (mean +1.49%, 100% win rate) vs. 51
other quarters (mean +0.17%, 51% win rate). Observed difference +1.32pp,
bootstrap 95% CI [0.76%, 1.96%] (excludes zero), permutation p = 0.0659
(unadjusted), **0.1318 Bonferroni-adjusted** — does not clear α=0.025 even
before the sample-size rule is applied. **n=3 triggers INCONCLUSIVE**
regardless.

**Predictive:** 3 prior-high-purity quarters (mean **-0.90%**, 33% win rate) vs.
50 other quarters (mean +0.31%). Observed difference **-1.22pp** — the
*opposite sign* from the descriptive result. p=0.0884. **INCONCLUSIVE** (n=3).

**Time stability:** 0 high-purity quarters in the Early era (2010–2015); 2 in
Middle (2016–2020, mean +1.17%); 1 in Recent (2021–2026, mean +2.13%). Too
sparse in every era to assess stability meaningfully.

## IWM Results

54 qualifying quarters total.

**Descriptive:** only **1** high-purity quarter (return exactly 0.00%) vs. 53
other quarters (mean +0.61%). Observed difference -0.61pp, p=0.5365
(unadjusted), 1.0 adjusted. **INCONCLUSIVE** (n=1).

**Predictive:** 1 prior-high-purity quarter (return +1.03%) vs. 52 other
quarters (mean +0.60%). Observed difference +0.43pp — again the *opposite
sign* from IWM's own descriptive result. p=0.7943. **INCONCLUSIVE** (n=1).

**Time stability:** 1 high-purity quarter in Early, 0 in Middle, 0 in Recent —
a single historical instance, 16 years ago, and nothing since.

## VEA Reference (unchanged, not recomputed)

Quoted from `research/vea_q3_concentration_report.md` for comparison only:
3 qualifying quarters, mean +1.55% vs. non-matching +1.10%, permutation
p=0.621, classified PLAUSIBLE BUT UNCONFIRMED. Applying this experiment's
5-quarter sample-size floor retroactively, VEA's own n=3 would also be
INCONCLUSIVE under this stricter standard — noted for consistency across the
three assets; VEA's originally filed conclusion is not altered by this
observation.

## Statistical Results Summary

| Asset | Design | n qualifying | Observed diff | Bootstrap 95% CI | p (unadj.) | p (Bonferroni) | Verdict |
|---|---|--:|--:|---|--:|--:|---|
| SPY | Descriptive | 3 | +1.32% | [0.76%, 1.96%] | 0.0659 | 0.1318 | INCONCLUSIVE |
| SPY | Predictive | 3 | -1.22% | [-2.99%, 0.02%] | 0.0884 | — | INCONCLUSIVE |
| IWM | Descriptive | 1 | -0.61% | [-1.05%, -0.16%] | 0.5365 | 1.0000 | INCONCLUSIVE |
| IWM | Predictive | 1 | +0.43% | [-0.03%, 0.87%] | 0.7943 | — | INCONCLUSIVE |
| VEA (reference) | Descriptive | 3 | +0.46% | — | 0.6214 | — | (filed as PLAUSIBLE BUT UNCONFIRMED) |

## Multiple-Testing Correction

Bonferroni across 2 primary hypotheses, α=0.025. Even ignoring the sample-size
floor entirely, SPY's descriptive result (the single most promising-looking
number in this experiment) does not clear the corrected threshold
(p=0.1318 > 0.025). No result in this experiment would have been called
significant under the pre-registered correction even without the floor rule.

## Placebo Analysis

The permutation test (10,000 label-shuffles per comparison) serves as the
placebo check specified in the originating protocol: it directly asks whether
the observed high-purity/other split does better than randomly relabeling the
same quarters, which none of the four comparisons above answer affirmatively
at the pre-registered significance level.

## Time Stability

No asset had enough high-purity quarters in any single era to support a
stability claim — SPY had at most 2 in one era; IWM had at most 1 in any
era, and none at all in the two most recent eras. The scarcity itself is the
finding: this specific ≥90% purity condition is a rare event for both assets,
not a recurring, reliably-observable market state.

## Predictive vs. Descriptive Analysis

Both analyses were run and kept strictly separate, per the pre-registered
design. Neither reaches statistical or sample-size adequacy for either asset.
Notably, **where a descriptive association existed at all (SPY, weakly), the
leakage-free predictive version flipped sign** — a useful illustration of
exactly why the distinction matters: an apparent same-quarter association does
not imply that the same information, measured before the fact, would have been
useful. No claim of predictive value is or was ever supportable here.

## Limitations

- The core limitation is structural, not statistical: ≥90% quarterly regime
  purity is simply rare for SPY and IWM under the current, unmodified regime
  classifier — 3 and 1 instances respectively in 16+ years. No test design can
  manufacture statistical power the data doesn't contain.
- This experiment cannot distinguish "the effect is real but rare" from "the
  effect doesn't exist" — that is precisely what INCONCLUSIVE means, and no
  stronger claim is made.
- The purity threshold (90%) was fixed by design (frozen from the VEA work) and
  not explored at other levels — by the stop-condition rule, it is not searched
  or lowered in response to this result either.

## Final Verdict

**INCONCLUSIVE**, per the pre-registered classification rules (neither asset
meets the 5-qualifying-quarter floor; neither is SUPPORTED). Sign
inconsistency across assets and across the descriptive/predictive framings
provides additional, non-definitive evidence *against* a generalizable
relationship, on top of the sample-size problem. This experiment does not
provide grounds to extend the regime-purity explanation beyond VEA, and per the
stop-condition rules, the purity threshold is not adjusted, lowered, or
re-searched in response.

## Effect on Prior Verdicts

**Unchanged**, per pre-registration: VEA Bull/Low-Volatility strategy remains
**PARTIAL REPLICATION**; VEA Q3 concentration explanation remains **PLAUSIBLE
BUT UNCONFIRMED**. This experiment neither upgrades nor downgrades either — it
answers a different, cross-asset question and finds insufficient evidence to
answer it either way.
