# First OOS Near-Miss Reassessment — Final Report

**Date:** 2026-08-10
**Methodology frozen in:** `research/near_miss_reassessment_spec.md` (commit `bce9b3f`)
**Script:** `scripts/xlf_near_miss_replication.py` (SPY/IWM: no script run — stopped at pre-registration, see below)

## Executive Summary

Of the three original near-misses, **two (SPY, IWM Bull/High-Vol) could not be
honestly re-tested**: the only remaining candidate period (2025–2026) had
already been examined for these exact tickers in the regime-purity cross-asset
investigation, so a genuinely blind replication test isn't possible right now.
Per the pre-registered stop condition, both are classified INCONCLUSIVE due to
**data exhaustion, not weak evidence** — their original findings stand
unchanged. **XLF, which was never touched by that investigation, got a real
replication test on genuinely untouched 2025–2026 data: PARTIAL.** Real
statistical signal (permutation p at the measurement floor, bootstrap CI barely
excluding zero) that does not survive realistic transaction costs and shows the
same quarter-concentration issue found in VEA.

**Overall experiment classification: PARTIAL** (not "failed/inconclusive across
the board" — XLF shows genuine, if qualified, evidence).

## Original Findings (unchanged, quoted for reference)

| Candidate | Sharpe | Bootstrap 90% CI | Permutation p | Original status |
|---|--:|---|--:|---|
| SPY / Bull-High-Vol | 1.15 | [-0.36, 2.67] | 0.0002 | NOT SUPPORTED (CI crosses 0) |
| IWM / Bull-High-Vol | 0.92 | [-0.33, 2.25] | 0.0002 | NOT SUPPORTED (CI crosses 0) |
| XLF / Bull-Low-Vol | 1.46 | [0.22, 2.98] | 0.0084 | NOT SUPPORTED (missed 0.00833 bar by 0.00007) |

## Pre-Registered Methodology

Full detail in `research/near_miss_reassessment_spec.md`. Key points: the
data-availability check (below) was performed and documented *before* any new
statistic was computed; Bonferroni correction pre-registered for the full
3-candidate family (α=0.05/3≈0.0167) even though only one candidate ends up
being tested; frozen strategy specification identical to every prior
replication test in this project.

## Data-Availability Determination (performed before any new analysis)

`research/regime_purity_cross_asset_report.md` (commit `2103a25`) already
computed and reported SPY and IWM quarterly returns across their full
available history, including 2025–2026, for the regime-purity question. That
prior exposure — even for an unrelated analytical purpose — means a genuinely
blind Bull/High-Vol replication test cannot be constructed for these two
tickers right now. **Per the pre-registered stop condition, no new SPY or IWM
analysis was run.** XLF was never examined in that prior investigation, so its
2025–2026 window is genuinely untouched and the replication test proceeds.

## SPY Results

**STOPPED. INCONCLUSIVE due to data exhaustion**, not due to any new negative
evidence. Original first-OOS finding (bootstrap CI crosses zero) stands
unaltered.

## IWM Results

**STOPPED. INCONCLUSIVE due to data exhaustion**, same reasoning as SPY.
Original finding stands unaltered.

## XLF Results

197 regime-observations, 135 trades, 2 calendar years represented (2025–2026).

- Sharpe 1.6554, CAGR 6.99%, annualized vol 4.13%, max drawdown -2.47%
- Profit factor 1.373, win rate 56.33%
- Bootstrap 90% CI: **[0.0165, 3.2744]** — excludes zero, but the lower bound
  sits barely above it
- Permutation p = 0.00020 (n=5000, at the measurement floor) — well under the
  0.0167 corrected threshold
- Average trade (holding episode) return: +0.0393%; median +0.0020% (most
  episodes near-flat, consistent with a high-turnover, low-per-trade-edge
  pattern)
- Placebo: beats 94.8% of 483 valid placebo-shifted regimes

### By year
| Year | Return | Regime-days |
|---|--:|--:|
| 2025 | +4.33% | 133 |
| 2026 (partial) | +1.02% | 64 |

### By quarter
| Quarter | Return |
|---|--:|
| 2025 Q1 | 0.00% |
| 2025 Q2 | +0.69% |
| 2025 Q3 | **+3.51%** |
| 2025 Q4 | +0.13% |
| 2026 Q1 | +1.51% |
| 2026 Q2 | +0.41% |
| 2026 Q3 | -0.90% |

**Max single quarter's share of total return: 65.6%** — fails the
pre-registered <50% concentration bar, driven by the same 2025 Q3 period
flagged in the VEA investigation.

## Statistical Tests

Bootstrap (n=2000, block=10) and permutation (n=5000, floor p=0.0002), applied
identically to the VEA replication methodology. XLF's bootstrap lower bound
(0.0165) is much closer to zero than VEA's second-OOS lower bound (1.050) —
a materially weaker margin even though both technically "exclude zero."

## Multiple-Testing Correction

Bonferroni across the full pre-registered 3-candidate family: α = 0.05/3 ≈
0.0167. XLF's permutation p (0.0002) clears this easily. Reported for
completeness even though SPY/IWM were never tested against it in this
experiment (they were stopped before any statistic was computed).

## Cost Sensitivity

| Cost | Sharpe | Total return | CAGR |
|---|--:|--:|--:|
| 0 bps | 2.062 | 6.84% | 9.05% |
| 5 bps (primary) | 1.655 | 5.35% | 6.99% |
| 10 bps | 1.223 | 3.85% | 4.96% |
| 15 bps | 0.765 | 2.35% | 2.98% |
| 25 bps (conservative) | **-0.216** | **-0.64%** | **-0.89%** |

**This is the decisive weakness.** At the conservative cost assumption, XLF's
result inverts to a loss. With 135 trades over only 197 regime-days (68% of
days traded, vs. VEA's 13% turnover rate in its own replication test), XLF's
edge is far more cost-sensitive — a large fraction of the theoretical (0bps)
edge is turnover-cost drag even at moderate assumptions.

## Placebo Results

500 circular shifts of the regime label series (483 valid): real Sharpe (1.655)
beats 94.8% of placebo-shifted regimes — a real, if less extreme, signal than
VEA's second-OOS 96.6th percentile result.

## Temporal Stability

Both calendar years (2025, 2026 partial) are positive, so this is not a single
bad-year concentration issue — the concentration is at the *quarter* level
(2025 Q3 specifically), not the year level.

## Cross-Asset Comparison

XLF's best quarter (2025 Q3, +3.51%) coincides exactly with VEA's best quarter
in its own replication test (2025 Q3, +3.58% — see
`research/vea_second_oos_report.md`). This reinforces the Q3 concentration
investigation's finding (`research/vea_q3_concentration_report.md`) that 2025
Q3 was a broadly favorable, low-volatility, risk-on quarter across multiple
asset classes — not a VEA-specific or XLF-specific anomaly. SPY and IWM's
*original* first-OOS findings (2021–2024, not re-tested here) are not directly
comparable to XLF's 2025–2026 result since they come from different periods;
no pooled or combined statistic is computed across them, since doing so was
never a single pre-registered joint hypothesis.

## Limitations

- SPY and IWM could not be re-tested at all in this experiment — a genuine gap
  in the evidence, not a resolved question. Their original, unchanged findings
  remain the only evidence available for those two.
- XLF's PARTIAL result rests on a bootstrap CI whose lower bound is very close
  to zero (0.0165) — a small amount of additional adverse data could flip this
  conclusion in a future test.
- The recurring 2025 Q3 concentration across both VEA and XLF strengthens the
  "broadly favorable macro quarter" explanation from the earlier Q3
  investigation, but this was not a new, independently pre-registered test of
  that specific hypothesis — it's a descriptive cross-reference.

## Final Verdict

**XLF: PARTIAL.** Real statistical signal that does not survive realistic
transaction costs and is concentrated in a single quarter shared with VEA's
own concentration issue — not strong enough to justify anything beyond
continued research-stage interest.

**SPY, IWM: INCONCLUSIVE (data exhaustion)** — not evidence against the
original near-miss finding, just an honest acknowledgment that no valid new
test could be constructed this time.

**Overall experiment: PARTIAL**, not "failed/inconclusive across the board."
The Section 15/19 trigger ("if VEA=Partial, Regime Purity=Inconclusive, and
SPY/IWM/XLF=Failed or Inconclusive, conclude insufficient evidence for a
broadly generalizable edge") is **not met**, because XLF's result is PARTIAL,
not FAILED or INCONCLUSIVE. The honest summary of the evidence to date is
narrower than either extreme: a small number of specific, real, but
economically fragile and often quarter-concentrated signals (VEA, now also
XLF) exist somewhere in this signal family, alongside several candidates that
remain genuinely untested or unconfirmed (SPY, IWM here; the broader
regime-purity hypothesis in the prior experiment). This is not "a broadly
generalizable APEX edge," but it is also not "no edge anywhere."

## Recommended Next Research Question

Given the recurring 2025 Q3 concentration across two independent instruments
(VEA and XLF), the most evidence-grounded next question is no longer about
regime purity (reasonably exhausted per the prior experiment) but about
**whether 2025 Q3 itself was a genuinely unusual, identifiable macro episode
that happened to benefit this whole signal family broadly** — a question about
the market environment, not about tuning the strategy. Any such investigation
would need its own fresh pre-registration and, given how much of the available
historical data has now been examined across this research line, would likely
need to wait for further calendar time to pass before a genuinely independent
test period exists for VEA, XLF, SPY, or IWM again.
