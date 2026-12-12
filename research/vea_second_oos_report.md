# VEA Second Independent Out-of-Sample Validation

**Date:** 2026-08-10
**Methodology frozen in:** `research/vea_second_oos_spec.md` (commit `b3ba27d`, committed before any 2025–2026 number was computed)
**Evaluation script:** `scripts/vea_second_oos_evaluation.py`

## Executive Summary

VEA's Bull/Low-Vol edge, which cleanly survived the first out-of-sample test
(2021–2024), was re-tested against a second, completely independent, genuinely
untouched period (2025-01-01 to 2026-08-07 — 400 real trading days, the most
recent data available). The statistical evidence is, if anything, *stronger* this
time (narrower bootstrap CI, permutation p again at the measurement floor, beats
96.6% of placebo shifts). But a pre-registered concentration check — decided
before this result was seen — catches a real weakness: **67.2% of total return
came from a single quarter (2025 Q3)**, above the 50% threshold set in advance.

**Verdict: PARTIAL REPLICATION.** Not a clean pass, not a failure — a genuinely
positive but more fragile result than the headline statistics alone would suggest.

## Three-Period Evidence Chain

| Period | Window | n_obs | Sharpe | Bootstrap 90% CI | Permutation p | Verdict |
|---|---|--:|--:|---|--:|---|
| Discovery/Development | 2013–2020 | 941 | 1.703 | — (not bootstrap-tested at discovery) | — | (source of the hypothesis) |
| First OOS | 2021–2024 | 351 | 3.231 | [2.05, 4.35] | 0.00020 | SUPPORTED |
| **Second OOS** | **2025–2026** | **201** | **2.414** | **[1.05, 3.66]** | **0.00020** | **PARTIAL REPLICATION** |

All three periods show a strongly positive point estimate with no sign flip —
materially different from TLT's outright reversal in the first OOS test. The
question this test answers is not "is there *any* effect" (both OOS windows say
yes, decisively) but "is the effect stable and not an artifact of one lucky
episode" — and the second window's concentration flag says: not entirely.

## Second OOS Results (2025-01-01 to 2026-08-07), full detail

- n_obs = 201 regime-days, n_trades = 26, 2 calendar years represented
- Sharpe = 2.414, CAGR = 6.86%, annualized vol = 2.76%, max drawdown = -0.93%
- Profit factor = 2.157, win rate = 43.66%
- Bootstrap 90% CI (n=2000, block=10): **[1.050, 3.658]**, excludes zero
- Permutation test (n=5000, floor p=0.0002): **p = 0.00020**

### By year
| Year | Return | Regime-days |
|---|--:|--:|
| 2025 | +5.82% | 175 |
| 2026 (partial, through Aug) | -0.50% | 26 |

### By quarter
| Quarter | Return |
|---|--:|
| 2025 Q1 | 0.00% |
| 2025 Q2 | +1.05% |
| 2025 Q3 | **+3.58%** |
| 2025 Q4 | +1.20% |
| 2026 Q1 | -0.50% |

**Max single quarter's share of total return: 67.2%** — fails the pre-registered
<50% concentration bar. 2025 Q3 alone drove most of the period's profit; 2026
year-to-date is mildly negative.

## Transaction-Cost Robustness

| Cost level | Sharpe | Total return | CAGR |
|---|--:|--:|--:|
| 0 bps | 2.658 | 6.05% | 7.83% |
| 5 bps (primary) | 2.414 | 5.32% | 6.86% |
| 10 bps | 2.146 | 4.60% | 5.90% |
| 15 bps | 1.854 | 3.88% | 4.95% |
| 25 bps (conservative) | 1.206 | 2.44% | 3.07% |

Remains solidly positive even under the most conservative cost assumption — this
part of the result is robust. Compare to the first OOS test's 25bps Sharpe of
2.327: costs erode more of this shorter, lower-turnover sample's edge in relative
terms, but the sign never flips.

## Placebo Test

500 circular shifts of the regime label series (same methodology as the first
OOS test): real Sharpe (2.414) beats 96.6% of placebo-shifted "regimes" (mean
placebo Sharpe 0.484, std 0.926). Slightly less extreme than the first OOS test's
100th-percentile result, but still strongly inconsistent with the effect being an
artifact of the regime-filtering methodology itself.

## Benchmark Comparison (same window, not regime-filtered)

| | Total return | CAGR | Sharpe | Max DD | Vol |
|---|--:|--:|--:|--:|--:|
| VEA buy-and-hold | 57.46% | 33.21% | 1.693 | -13.45% | 17.89% |
| SPY buy-and-hold | 33.71% | 20.14% | 1.129 | -18.76% | 17.62% |

**Important distinction, stated explicitly:** the buy-and-hold figures above
reflect simply holding the asset — international developed equities had an
exceptionally strong run over this window. The strategy's own reported numbers
(Sharpe 2.41 etc.) are from the **market-neutral, regime-isolated** test, which
deliberately strips out that directional exposure to test pure timing skill in
isolation (same convention as every prior checkpoint in this project). These two
sets of numbers are not directly comparable and this report does not claim the
strategy "beat" buy-and-hold — that was never the question being tested, and no
formal alpha/factor-model claim is made here.

## Regime Scope

Only Bull/Low-Vol was evaluated, as pre-registered. No other regime for VEA was
examined to rescue or strengthen this result.

## Replication Verdict

**PARTIAL REPLICATION.**

Meets: statistical significance (bootstrap CI excludes zero, permutation
p=0.0002), economic significance (Sharpe 2.41 ≫ the 0.3 floor), and cost
robustness (positive even at 25bps).

Fails: temporal concentration (67.2% of return from one quarter, above the 50%
bar set in advance).

Per the pre-registered criteria, a single failed condition out of four caps this
at PARTIAL REPLICATION rather than STRONG — exactly the outcome the concentration
check was designed to catch, and exactly why it was decided before, not after,
seeing this result.

## What Changed Between the Two OOS Periods

- **Sample size:** 351 obs (4 years) vs. 201 obs (19 months, still ongoing) — the
  second window is inherently shorter and therefore noisier.
- **Turnover:** 90 trades (~26% of obs) vs. 26 trades (~13% of obs) — markedly
  lower turnover in the second period, suggesting longer sustained regime
  stretches rather than frequent signal flips.
- **Return distribution:** first OOS was not flagged for concentration (max
  quarter 25.7% of total); second OOS is concentrated (67.2%). Plausible
  explanation: a genuinely strong, identifiable macro episode (international
  equities' 2025 Q3 rally) coincided with the regime and the strategy's exposure
  to it — a specific, checkable hypothesis, not just "noise," but not yet
  confirmed as the actual cause.

## Limitations

- The second OOS period is short (19 months, and month-to-date at that) compared
  to the first (4 years) — inherent to being "the most recent available data,"
  not a choice that could have been made differently without waiting years.
  2026 is only 1 partial quarter into this test; the negative early-2026 return
  is not itself conclusive of anything.
- Combined three-period statistics (pooling discovery + both OOS windows) were
  not computed — pooling would mix data of very different vintages/regimes
  together and risks disguising the concentration issue just found rather than
  resolving it; more useful next would be a *third*, later confirmation once
  more months of genuinely new data exist, not a backward-looking pool.
- The concentration finding proposes a plausible macro explanation (2025 Q3
  international equity strength) but this has not been formally tested against
  the actual macro data — that would be a new, separate research question.

## Recommendation

Per the project's own methodology (Discover → Freeze → OOS Test → Replicate →
Document → *only then* consider modification): this is a genuine partial success,
not a green light for paper-trading deployment and not a reason to modify the
strategy. It earns a specific follow-up research question (below), not an
immediate promotion.
