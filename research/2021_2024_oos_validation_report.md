# APEX Multi-Fund Out-of-Sample Validation

**Date:** 2026-08-10
**Methodology frozen in:** `research/2021_2024_oos_validation_spec.md` (commit `a8274de`, committed before any 2021–2024 number was computed)
**Evaluation script:** `scripts/oos_2021_2024_evaluation.py`

## Executive Summary

Of 6 ticker/regime pairs that survived a 36-test Bonferroni-corrected sweep on the
2013–2024 window, only **1 — VEA in Bull/Low-Vol — replicates on the genuinely
untouched 2021–2024 period** under the pre-registered success criteria. The other 5
fail, for three different and informative reasons: two (SPY, IWM Bull/High-Vol) have
promising point estimates but statistically inconclusive confidence intervals; one
(XLF) missed the corrected significance threshold by a razor-thin margin; one (IWM
Bull/Low-Vol) showed concerning concentration in the out-of-sample window; and one
(TLT) **reversed outright** — a real, placebo-confirmed breakdown plausibly explained
by the 2022+ rate-hiking regime being structurally unlike the 2013–2020 data the
pattern was found in.

**Overall verdict: PARTIALLY SUPPORTED.**

## Original Hypothesis

> APEX's Bull / Low-Volatility (and, for two tickers, Bull / High-Volatility) regime
> signal produces positive risk-adjusted returns across multiple liquid ETFs after
> realistic costs and statistical correction.

## Pre-Registered Methodology

Full detail in `research/2021_2024_oos_validation_spec.md`. Summary: 6 fixed
ticker/regime pairs, frozen signal (momentum+mean-reversion ensemble, 5-day horizon,
20-day lookback), frozen sizing (10% vol target, 1.0x leverage cap), 5bps primary
transaction cost, block bootstrap (n=2000) + permutation test (n=5000) per period,
Bonferroni correction at α=0.05/6≈0.00833, and a pre-set economic-significance floor
(Sharpe ≥ 0.3) plus a concentration check (>1 year represented, no quarter >50% of
total return) — all decided before any 2021–2024 result was seen.

## Development Period Results (2013–2020)

| Ticker | Regime | n_obs | Sharpe |
|---|---|--:|--:|
| SPY | Bull / High Vol | 411 | 0.378 |
| IWM | Bull / High Vol | 396 | 0.508 |
| IWM | Bull / Low Vol | 879 | 1.986 |
| XLF | Bull / Low Vol | 933 | 2.943 |
| TLT | Bull / Low Vol | 795 | 1.563 |
| VEA | Bull / Low Vol | 941 | 1.703 |

Every pair looked strong in-development — expected, since this is the period the
pattern was originally discovered on.

## Untouched Out-of-Sample Results (2021–2024)

| Ticker | Regime | n_obs | Trades | Years | Sharpe | 90% CI | Perm. p | CAGR | Max DD | Verdict |
|---|---|--:|--:|--:|--:|---|--:|--:|--:|---|
| SPY | Bull/High Vol | 313 | 259 | 4 | 1.151 | [-0.36, 2.67] | 0.00020 | 5.01% | -4.93% | NOT SUPPORTED (CI crosses 0) |
| IWM | Bull/High Vol | 427 | 260 | 4 | 0.921 | [-0.33, 2.25] | 0.00020 | 4.70% | -6.60% | NOT SUPPORTED (CI crosses 0) |
| IWM | Bull/Low Vol | 122 | 82 | 3 | 0.765 | [-1.07, 2.93] | 0.23915 | 3.42% | -2.41% | NOT SUPPORTED (fails perm. test + concentrated) |
| XLF | Bull/Low Vol | 363 | 180 | 4 | 1.457 | [0.22, 2.98] | 0.00840 | 6.95% | -4.14% | NOT SUPPORTED (p=0.0084 vs 0.00833 bar) |
| TLT | Bull/Low Vol | 112 | 29 | 3 | **-1.569** | [-4.53, 1.06] | 0.11898 | -6.28% | -4.23% | NOT SUPPORTED (reversed) |
| **VEA** | **Bull/Low Vol** | **351** | **90** | **4** | **3.231** | **[2.05, 4.35]** | **0.00020** | **12.45%** | **-1.63%** | **SUPPORTED** |

## Statistical Tests & Multiple-Testing Correction

Bootstrap 90% CI (block=10 days, n=2000) and circular-shift permutation test
(n=5000, floor p≈0.0002) applied identically to every pair. Correction: Bonferroni
across the 6 pre-specified tests (α≈0.00833) — decided in the spec, unchanged after
seeing results. Note that XLF's p=0.00840 is a genuine near-miss under this threshold
— worth tracking in future work, not dismissed as clearly negative.

## Transaction-Cost Sensitivity (OOS period, Sharpe by cost level)

| Ticker/Regime | 0bps | 2bps (low) | 5bps (moderate) | 15bps (conservative) |
|---|--:|--:|--:|--:|
| SPY Bull/High Vol | 1.442 | 1.327 | 1.151 | 0.554 |
| IWM Bull/High Vol | 1.073 | 1.013 | 0.921 | 0.611 |
| IWM Bull/Low Vol | 1.059 | 0.943 | 0.765 | 0.136 |
| XLF Bull/Low Vol | 1.852 | 1.697 | 1.457 | 0.600 |
| TLT Bull/Low Vol | -1.470 | -1.510 | -1.569 | -1.764 |
| **VEA Bull/Low Vol** | 3.624 | 3.472 | 3.231 | **2.327** |

VEA is the only pair whose result is robust across the entire cost range, including
the conservative 15bps assumption. Every other pair's already-marginal case gets
materially weaker under conservative costs (e.g. IWM Bull/Low-Vol falls to a
near-zero 0.136 Sharpe).

## Regime & Concentration Robustness

- IWM Bull/Low-Vol: regime days dropped from 879 (dev) to 122 (OOS) — much rarer in
  this window, and a single quarter's return exceeded the *entire period's* total
  return (133.8% share), meaning other quarters were net negative. Not a stable
  pattern within the OOS window itself.
- All other tested pairs spanned ≥3 distinct calendar years with no single quarter
  dominating (VEA: max 25.7% of total from one quarter — the most evenly distributed
  of all six).

## Cross-Asset Analysis

The one survivor (VEA, international developed equities) does not establish that
this is a "broad market phenomenon." Two U.S. equity pairs (SPY, IWM Bull/High-Vol)
are directionally consistent but statistically inconclusive; U.S. financials (XLF)
missed by a hair; small-cap Bull/Low-Vol degraded; and long bonds (TLT) inverted.
**The effect is not broadly replicated across asset classes on this evidence — it is,
at most, present in some segments of U.S./international developed equities, and
explicitly does NOT extend to fixed income under the regime conditions tested.**

## Placebo Results

For each pair, the regime label series was circularly time-shifted (500 random
offsets, preserving its own persistence structure) and the identical
filter→demean→return pipeline rerun on each shifted "placebo regime":

| Ticker/Regime | Real Sharpe | Placebo mean (std) | Real beats placebo in |
|---|--:|---|--:|
| SPY Bull/High Vol | 1.151 | -0.175 (0.916) | 92.2% |
| IWM Bull/High Vol | 0.921 | -0.520 (0.902) | 93.8% |
| IWM Bull/Low Vol | 0.765 | -0.467 (0.723) | 95.2% |
| XLF Bull/Low Vol | 1.457 | -0.385 (0.673) | 99.4% |
| TLT Bull/Low Vol | -1.569 | 0.613 (0.873) | **0.8%** |
| VEA Bull/Low Vol | 3.231 | -0.408 (0.525) | **100.0%** |

The placebo test independently confirms both ends of the finding: VEA's result is
not something an arbitrary similarly-structured regime would produce (100th
percentile), and TLT's failure is not just "no effect" but an actual reversal —
random regime shifts outperformed the real one 99.2% of the time.

## Limitations

- Single time split (2013–2020 / 2021–2024); no rolling or multiple-split
  confirmation yet.
- Single parameterization throughout (lookback=20, horizon=5, target_vol=10%) —
  never tuned, but also never stress-tested against nearby parameter values.
  Volume III's "parameter stability" check (neighborhoods, not single points) is
  still open work.
- "SUPPORTED" here means VEA's result cleared this specific pre-registered statistical
  test at Bonferroni-corrected significance, not a claim that this holds in every
  market environment going forward — 2021-2024 is one specific out-of-sample window,
  not an infinite one.
- VEA's result, while statistically and economically strong, is a single instrument;
  it has not itself been cross-validated against a *second* untouched period.

## Final Verdict

**PARTIALLY SUPPORTED.** One pair (VEA / Bull-Low-Vol) clears every pre-registered
bar cleanly and should be considered a real, evidence-backed candidate — still
subject to the project's promotion pipeline (paper trading, not automatic
deployment). The other five pairs from the original 6-test sweep do not hold up:
two are inconclusive rather than disproven, one missed by a hair, and one (TLT)
represents a genuine, placebo-confirmed regime breakdown tied to a plausible
structural cause (the 2022+ rate environment). The original 36-test sweep's apparent
breadth ("7 of 9 tickers") does not survive proper out-of-sample scrutiny — this is
the expected, honest outcome of rigorous testing, not a failure of the process.
