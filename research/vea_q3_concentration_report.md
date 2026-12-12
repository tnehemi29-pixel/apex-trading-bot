# VEA Q3 2025 Concentration Investigation — Final Report

**Date:** 2026-08-10
**Methodology frozen in:** `research/vea_q3_concentration_spec.md` (commit `d81d4e4`) and `research/vea_q3_similarity_criteria.md` (commit `60c7a85`, committed after Stage A, before Stage C's historical search)
**Scripts:** `scripts/vea_q3_stage_a_analysis.py`, `scripts/vea_q3_stage_c_historical_analogues.py`

## Executive Summary

The second OOS test found that 67.2% of the 2025–2026 period's total return
came from a single quarter (2025 Q3). This investigation asked why, without
touching the underlying strategy. Answer, in short: **Q3 2025 was not a
VEA-specific anomaly** — every major benchmark examined (SPY, QQQ, IWM, VXUS)
outperformed VEA's own return that quarter, so this wasn't a special VEA event.
What *was* distinctive was that VEA spent 93.75% of the quarter's trading days
classified Bull/Low-Vol by the existing regime classifier — an unusually pure,
sustained instance of the targeted regime. But when that specific,
Stage-A-derived hypothesis was tested against history with a frozen criterion,
**only 3 quarters out of 50 (6%) ever met that purity bar**, one of the other
two was a loss, and the difference from ordinary quarters was not statistically
distinguishable from chance (permutation p=0.62).

**Classification: PLAUSIBLE BUT UNCONFIRMED.**

## Answers to the Five Pre-Registered Questions

**Q1 — What market conditions were present in Q3 2025?** A broad, calm, risk-on
quarter: SPY +7.75%, QQQ +9.59%, IWM +11.14%, VXUS +6.35%, VEA +5.31%, EFA
+4.20%. VIX fell to 16.12 (low/calm). ^TNX eased modestly (-2.59%). USD (UUP)
strengthened slightly (+2.49%).

**Q2 — Was VEA's performance associated with unusually strong international
equity returns?** Yes, directionally (a positive quarter for international
equities generally), but VEA did not stand out — VXUS actually outperformed
VEA (+6.35% vs +5.31%); EFA underperformed VEA (+4.20%). Mixed relative to
peers, not exceptional.

**Q3 — What primarily drove the strategy's Q3 performance?** Not VEA's raw
return specifically (see Q2), and not any single macro variable examined (VIX,
rates, USD were unremarkable relative to the quarter's own benchmarks) — the
one distinctive factor was **regime purity**: 60 of 64 trading days (93.75%)
classified Bull/Low-Vol, versus a more typical mix of regime-switching in other
quarters. At the trade level, 1 of 14 holding episodes accounted for 43.2% of
the quarter's total return — real concentration, but on top of an unusually
sustained regime, not despite one.

**Q4 — Does the same environment appear elsewhere historically?** Rarely: only
3 of 50 quarters (6%) in VEA's full available history meet the same ≥90%
purity bar (2014 Q2, 2017 Q1, and 2025 Q3 itself).

**Q5 — Does the strategy perform similarly in those other periods?** Mixed, and
not statistically distinguishable from ordinary quarters: 2014 Q2 was
moderately positive (+1.40%), 2017 Q1 was **negative** (-0.31%). Matching
quarters' mean return (1.55%) was not significantly different from non-matching
quarters' mean (1.10%; permutation p=0.62), and matching quarters had a *lower*
win rate (66.7% vs. 76.6%).

## Stage A: Decomposition Detail

- Q3 2025: 64 total trading days, 60 classified Bull/Low-Vol (93.75% purity).
- Market-neutral regime return for the quarter: +1.26% (this is the
  regime-isolated, demeaned figure used throughout this project's validation
  work — not VEA's raw return).
- Cumulative contribution by magnitude: top 1 day = 40.9%, top 3 days = 105.6%
  (exceeds 100% — some top-ranked days are negative, offsetting others), top 5
  = 101.5%, top 10 = 88.7% of the quarter's total.
- Largest single day: 2025-09-26 (+0.51%). Largest negative day among the top
  movers: 2025-08-22 (-0.23%).
- Trade level: 13 position-change events, 14 holding episodes. Median episode
  return: 0.00% (most episodes near-flat). Largest episode: +0.54% (43.2% of
  quarter total). No notably large losing episode.
- Within-Q3 regime breakdown: Bull/Low-Vol days contributed +1.26%; the 4
  non-Bull/Low-Vol days in the quarter (Bear/Low-Vol) contributed -0.79% —
  informational only, not part of the pre-registered hypothesis (VEA's strategy
  is not evaluated or promoted on non-Bull/Low-Vol days anywhere in this
  project).

**Known limitation in this stage:** the originally planned "top-1-day share of
quarterly total" statistic proved numerically unstable — it produces nonsensical
values (e.g. 4236.5%, -305.6%) whenever a quarter's total return is near zero,
since it's a ratio with a near-zero denominator. It is reported here as a
methodological finding, not used as a concentration measure in the final
analysis; the cumulative-contribution-by-magnitude and episode-level measures
above are the ones actually relied on.

## Stage B → C: Historical Analogue Test

**Frozen criterion** (from Stage A's actual finding, not chosen after seeing
results): a quarter "matches" if VEA spent ≥90% of its trading days classified
Bull/Low-Vol.

**Search universe:** all 50 quarters in VEA's available regime-classified
history (from shortly after 2010, once the regime classifier's own warm-up
period has passed, through 2026 Q1).

**Result:**

| | n | Mean return | Median | Std | Win rate |
|---|--:|--:|--:|--:|--:|
| Matching (≥90% purity) | 3 | +1.55% | +1.40% | 1.59% | 66.7% |
| Non-matching | 47 | +1.10% | +0.96% | 1.41% | 76.6% |

Matching quarters, individually: 2014 Q2 (+1.40%), 2017 Q1 (**-0.31%**), 2025 Q3
(+3.56%, the best of the three — and the case that motivated this whole
investigation).

Permutation test (5000 label-shuffles): observed mean difference +0.46pp,
**p = 0.621** — not distinguishable from chance.

## Section 12 — Survivorship / Selection Guard

This investigation stayed scoped to VEA throughout. No other ETF was scanned to
find one that "confirms" the regime-purity pattern; doing so would introduce
exactly the kind of undisclosed multiple-comparisons problem this protocol is
designed to prevent. The n=3 finding above is reported as-is, on VEA alone.

## Section 11 — Placebo / Null Context

Beyond the day-level instability noted in Stage A, the historical-analogue
permutation test (Stage C) itself functions as the null check requested here:
it directly asks whether the purity criterion separates "matching" from
"non-matching" quarters better than a random relabeling would, and the answer
is no (p=0.62).

## Classification

Per the pre-registered definitions:

- Not **GENERALIZABLE ENVIRONMENT** — 3 instances is nowhere near "consistently
  shows similar performance," and one of the three was a loss.
- Not **PERIOD-SPECIFIC** in the strict sense either — the other two analogues
  weren't clearly *worse* than typical quarters (2014 Q2 was solidly positive);
  there just isn't enough data to say the environment reliably predicts
  strength.
- Not **UNEXPLAINED** — there is a concrete, Stage-A-derived, plausible
  mechanism (sustained regime purity gives the signal more room to compound)
  that is not contradicted by the available evidence, just unconfirmed by it.

**→ PLAUSIBLE BUT UNCONFIRMED.** The explanation is a genuine, non-arbitrary
hypothesis grounded in what Stage A actually found — but the historical record
does not contain enough analogous instances (n=3) to confirm it holds
generally, and the one purely out-of-Q3-2025 comparison pair is a toss-up
(one win, one loss).

## No Strategy Changes

None were made. No regime threshold, feature, sizing parameter, or rule was
touched during this investigation. The "regime purity" finding is not
converted into a new trading signal, filter, or feature anywhere in this
project as a result of this report.

## Effect on the PARTIAL REPLICATION Verdict

**Unchanged.** This investigation neither strengthens nor weakens
`research/vea_second_oos_report.md`'s PARTIAL REPLICATION verdict — it explains
*why* the concentration exists (a rare, unusually pure regime instance, not
noise and not a VEA-specific anomaly) without providing enough evidence to
promote the underlying strategy or dismiss the concentration concern. The
verdict stands as PARTIAL REPLICATION.

## Next Research Question (proposed, not started)

Per the project's own branching logic for an inconclusive/unconfirmed outcome:
maintain the current verdict rather than force a stronger claim. If more history
accumulates (either more calendar time passing, or — as a *separately
pre-registered* future test, not a retrofit onto this one — checking whether
regime purity predicts strength for the *other* tickers already validated in
this project, e.g. SPY/IWM), the regime-purity hypothesis could eventually be
tested with a larger sample. Not started here, and any such test would need its
own frozen specification, exactly like this one.
