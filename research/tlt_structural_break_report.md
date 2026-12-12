# TLT Structural Regime-Break Investigation — Final Report

**Date:** 2026-08-10
**Methodology frozen in:** `research/tlt_structural_break_spec.md` (commit `920218f`)
**Scripts:** `scripts/tlt_structural_break_analysis.py` (+ one follow-up correction, see Implementation Audit)

## Executive Summary

The original explanation for TLT's first-OOS failure ("the 2022 rate-hiking
cycle broke the relationship") does **not** hold up under closer scrutiny. The
real picture is more nuanced: the strategy's edge on TLT **declined gradually
starting around 2019** — three years before the Fed began hiking — and
performance depends clearly on the *rate environment*, but not in the
direction the original hypothesis assumed (stable rates were the best
environment, falling rates the worst, not rising rates). A placebo calibration
using three economically arbitrary split points found comparably or *more*
statistically significant "breaks" at two of them, undermining the case that
2022 specifically was special. **Classification: REGIME-DEPENDENT**, not
STRUCTURAL BREAK.

## Original Finding (unchanged, quoted for reference)

`research/2021_2024_oos_validation_report.md`: TLT / Bull-Low-Vol, OOS Sharpe
-1.569, placebo-confirmed (real result beat only 0.8% of placebo shifts),
tentatively attributed to "the 2022+ rate-hiking regime being structurally
unlike the near-zero-rate 2013-2020 data the pattern was found in." This
report treats that attribution as a hypothesis to test, not a settled
conclusion — and finds it substantially incomplete.

## Pre-Registered Hypothesis

Did the relationship between APEX's Bull/Low-Vol signal and TLT returns
materially change around the 2022 rate-hiking regime?

## Implementation Audit

Performed before and during this investigation:

1. **Data integrity:** clean (no warnings, no duplicates, no gaps, chronological).
2. **No TLT-specific code path exists** — the exact same, already-unit-tested
   (121 tests) functions used for VEA, XLF, SPY, IWM were used here.
3. **Regime classifier face-validity:** 2022 (TLT's worst calendar year on
   record, -29.4%) is correctly classified as Bear/High-Vol or Bull/High-Vol
   for all 251 trading days — **zero** Bull/Low-Vol days. The classifier
   behaved sensibly, not erratically.
4. **A real bug was found and fixed during this investigation**, transparently
   reported rather than silently corrected: the first draft of the
   signal-outcome correlation analysis used an incorrectly-aligned forward-
   return calculation (`shift(-5).rolling(5).sum().shift(4)`, which actually
   computes a mostly backward/contemporaneous-looking window, not a genuine
   forward one). This produced a misleadingly strong pre-2022 correlation
   (-0.44) that did not survive correction. Fixed to the correct
   `asset_return.rolling(5).sum().shift(-5)` formulation and rerun (see
   Relationship Analysis below). This bug was confined to one exploratory
   sub-analysis in this investigation's own new script — it does not affect
   any previously reported result, since it was never part of the shared,
   tested backtest/validation pipeline.

**Conclusion of audit: no evidence of a pipeline bug causing the original TLT
failure.** The one bug found was in this investigation's own new diagnostic
code, caught and corrected within the same investigation.

## Structural-Break Analysis (Primary Method: Era Comparison)

| Era | n | Sharpe | Mean daily return | Win rate | Max DD |
|---|--:|--:|--:|--:|--:|
| Pre-hike (2013-2021) | 842 | **1.566** | +0.0275% | 56.3% | -6.37% |
| Hiking (2022-2023) | **6** | -8.37 (meaningless, n=6) | -0.131% | 33.3% | -0.51% |
| Post-hike (2024+) | 222 | **-2.182** | -0.0371% | 46.8% | -9.33% |

**Critical structural fact:** there are only **6** Bull/Low-Vol regime-days
for TLT in the entire 2022–2023 hiking window — the regime classifier
correctly recognized the crisis period as *not* Bull/Low-Vol, so the "hiking
era" bucket itself is nearly empty and uninformative on its own. The real
before/after comparison that matters is pre-hike vs. post-hike.

**Pre-hike vs. post-hike:** mean-return difference 0.0647%, permutation test
(n=5000) **p = 0.0018** — statistically significant on its own. But see the
placebo calibration below before treating this as evidence of a break
specifically tied to 2022.

## Rolling Analysis (252-day Sharpe, quarterly-sampled)

The trajectory is the most informative single piece of evidence in this
report:

| Period | Rolling Sharpe |
|---|--:|
| 2014–2018 | 1.3 – 2.7 (consistently strong) |
| 2019 (Q1→Q3) | 1.04 → 0.49 → 0.40 (**decline begins here**) |
| 2020 | 0.31 → -0.18 → -0.14 (**crosses negative**) |
| 2021 | -0.24 → -0.43 → -0.02 (stays weak/negative) |
| 2023–2024 | -0.09 → 0.10 → -0.02 → 0.30 → 0.28 (weak, hovering near zero) |
| 2025–2026 | 0.10 → -0.54 → -0.13 → -0.79 → -1.56 → -1.52 → -1.69 (**sharp recent deterioration**) |

**The decline is gradual, not a sharp 2022 break.** It visibly begins in 2019
— before COVID, before any Fed hiking signal — and the Sharpe had already
crossed into negative territory by late 2020, roughly 15 months before the
first actual rate hike (March 2022). The most severe deterioration is
recent (2025–2026), well after the hiking cycle nominally ended.

## Relationship Analysis (corrected)

Raw signal (regime-demeaned position) vs. true forward 5-day TLT return:

| Era | n | Correlation |
|---|--:|--:|
| Pre-2022 | 842 | -0.0345 |
| 2023-onward | 228 | +0.0051 |

Both correlations are weak and close to zero — **the raw signal-to-outcome
relationship was never strong even in the "golden era,"** and it did not
dramatically invert or collapse afterward (if anything, it moved slightly
toward zero from a small negative value). This suggests the strategy's Sharpe
was driven more by the compounding effect of many small, weakly-informative
signals over a large sample than by a single strong statistical relationship
— and that whatever changed between eras is not well captured by this simple
correlation measure. This is a genuine limitation of the relationship-analysis
approach, not a resolved answer.

## Rate Environment Analysis

Using the frozen 60-day trailing ^TNX change classification:

| Environment | n | Mean return | Sharpe |
|---|--:|--:|--:|
| Rising (>+25bps/60d) | 122 | +0.0090% | 0.511 |
| Falling (<-25bps/60d) | 243 | **-0.0213%** | **-1.195** |
| Stable | 705 | +0.0259% | **1.490** |

**This does not match the original hypothesis.** If rising rates specifically
broke the strategy, Rising should be the worst environment — instead it is
*Falling* rates that show the worst performance, and *Stable* rates (which
dominate the pre-hike "golden era" sample) show the best. This is a real,
usable, but non-obvious finding: the strategy's edge appears concentrated in
calm, range-bound rate environments, and degrades specifically when rates are
*falling* (which occurred both before some of the weakest quarters and,
notably, does not simplistically indict the hiking cycle at all).

## Placebo / Null Calibration

| Split point (arbitrary, non-2022) | Diff | Permutation p |
|---|--:|--:|
| 2016-01-01 | 0.0345% | 0.0676 (not significant) |
| 2018-01-01 | 0.0553% | **0.0010** (significant) |
| 2020-01-01 | 0.0456% | **0.0140** (significant) |
| **2022 (actual hiking boundary)** | **0.0647%** | **0.0018** |

**This is decisive against calling 2022 a special, isolable break point.** Two
of three economically meaningless arbitrary splits produce statistically
significant "before vs. after" gaps of comparable or even greater significance
than the real 2022 split. This is exactly consistent with the rolling-Sharpe
trajectory's story: TLT's Bull/Low-Vol edge has been on a broad, gradual
downward drift for years, such that almost any split late enough in the sample
will show a statistically "significant" decline — not because that specific
date matters, but because the whole back half of the sample is weaker than
the front half.

## Comparative Asset Analysis (IEF, SHY, AGG — duration-effect check)

| Ticker (duration) | Pre-hike Sharpe | Hiking (n) | Post-hike Sharpe |
|---|--:|--:|--:|
| TLT (20+yr, longest) | **+1.566** | 6 | **-2.182** |
| IEF (7-10yr) | -0.438 | 0 | -3.666 |
| SHY (1-3yr, shortest) | -3.396 | 0 | +1.365 |
| AGG (aggregate) | -1.422 | 0 | +2.151 |

**No clean duration-scaling pattern.** If this were a generic, duration-scaled
fixed-income phenomenon, degradation should scale smoothly with duration
(TLT worst, IEF less, SHY least). Instead: TLT is the *only* one of the four
that was strongly positive pre-hike and strongly negative post-hike — the
other three were already weak or negative *before* the hiking cycle even
began, and two of them (SHY, AGG) actually *improved* post-hike relative to
their own (poor) baseline. **TLT's pre-hike strength was itself somewhat
unusual among fixed-income instruments**, not a generic effect shared broadly
across bonds — arguing against a simple "duration/rate-sensitivity" story and
toward something more specific to TLT's own price dynamics (or simply small-
sample noise, given none of these comparisons have large observation counts).
All four instruments show essentially zero Bull/Low-Vol regime-days during
the 2022-2023 hiking window itself, consistent with TLT's own finding.

## Statistical Tests Summary

Era comparison: real gap p=0.0018 (significant on its own, but not clearly
distinguishable from placebo-calibrated "normal" variation — see above).
Signal-outcome correlation: weak in both eras, no dramatic change. Rate
environment: real, substantial differences (Sharpe 1.49 vs. -1.20), but in a
direction inconsistent with the original hiking-cycle hypothesis.

## Limitations

- The "Hiking (2022-2023)" era bucket has only 6 observations — essentially
  uninformative on its own; all inference rests on the pre- vs. post-hike
  comparison instead.
- The comparative-asset analysis (IEF/SHY/AGG) also has small samples in
  several buckets and should be read as suggestive, not conclusive.
- A genuine bug was found and fixed in this investigation's own new
  correlation analysis (see Implementation Audit) — while corrected, it's a
  reminder that even careful new analysis code can introduce errors, and the
  corrected result should be treated with appropriate humility.
- No credit-spread data was available through the project's existing data
  provider, so that market-context variable from the original request could
  not be examined.

## Final Classification

**REGIME-DEPENDENT.**

Not RANDOM/INCONCLUSIVE — the rate-environment finding (Stable vs. Falling)
is real and substantial, not noise.
Not IMPLEMENTATION FAILURE — the audit found no pipeline bug responsible for
the original result.
**Not STRUCTURAL BREAK** — the placebo calibration shows comparably
significant "breaks" at economically arbitrary points, and the rolling-Sharpe
trajectory shows gradual decline starting in 2019, three years before the
hiking cycle — inconsistent with a sharp, isolable break tied specifically to
2022.
Not UNEXPLAINED — a credible, evidence-supported story exists (rate-
environment dependence plus a longer-running gradual decline), even though it
revises rather than confirms the original hypothesis.

## Architectural Implications (research concepts only, not implemented)

Per the originating request, three architectural concepts are worth naming for
future consideration, none built or adopted here:

- **Static Strategy** (current APEX): always trades according to fixed rules
  regardless of how the underlying relationship may be evolving.
- **Relationship-Monitoring Strategy**: tracks rolling expectancy/Sharpe (as
  computed manually in this report) and flags deterioration without changing
  behavior automatically.
- **Kill-Switch Research Model**: would have disabled TLT trading once rolling
  Sharpe crossed a predefined negative threshold — which, per this report's
  own rolling analysis, would have triggered around late 2020, well before
  the original OOS test period even began.

The evidence in this report is suggestive that some form of relationship
monitoring could have caught TLT's gradual decline earlier than a fixed
in-sample/out-of-sample test cycle would — but implementing any such
mechanism is explicitly out of scope here and would require its own
separately pre-registered experiment, per the project's governance rules.

## Future Research Questions

1. Does the "Stable rates = best, Falling rates = worst" pattern found here
   for TLT hold for other rate-sensitive instruments (a new, separately
   pre-registered cross-asset question, distinct from the earlier
   regime-purity investigation)?
2. Would a relationship-monitoring mechanism (rolling Sharpe/expectancy
   tracking) have flagged TLT's decline earlier than the fixed OOS test
   cycle did, and by how much — a prospective backtest of monitoring itself,
   not a strategy change?
3. Is TLT's pre-hike outperformance relative to IEF/SHY/AGG (Section:
   Comparative Asset Analysis) itself worth investigating as a separate,
   real finding, independent of the post-hike decline?

No changes to the APEX strategy follow from this report. If any future
experiment based on these questions succeeds, per the project's governance
rules it still requires its own prospective paper-trading validation before
any promotion.
