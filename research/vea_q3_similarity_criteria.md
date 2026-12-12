# Stage B — Frozen Historical-Analogue Similarity Criteria

**Committed after Stage A's decomposition/market-context analysis, before any
historical window is evaluated against these criteria.** Per
`research/vea_q3_concentration_spec.md`'s two-stage freeze: this locks the
specific numeric thresholds now; they will not be adjusted after seeing which
historical periods they select or how those periods performed.

## What Stage A actually found (basis for these criteria)

- Q3 2025 was **not** a VEA-specific anomaly — SPY, QQQ, IWM, and VXUS all
  outperformed VEA's +5.31% raw return over the same quarter (SPY +7.75%, QQQ
  +9.59%, IWM +11.14%, VXUS +6.35%; only EFA at +4.20% lagged VEA). This was a
  broad, calm, risk-on quarter, not something isolated to this one ETF.
- VIX fell to 16.12 by quarter-end (a low/calm level); ^TNX eased modestly.
- What *was* distinctive: VEA spent **60 of 64 trading days (93.75%)** of Q3
  classified Bull/Low-Vol by the existing, unmodified `threshold_regime`
  classifier — an unusually pure, sustained instance of the regime, rather than
  the more typical mix of regime-switching within a quarter.
- The within-quarter day-level "top-1-day share of total" statistic proved
  numerically unstable (blows up when a quarter's total is near zero) and is
  **not** used as a similarity criterion for this reason — noted as a
  methodological limitation, not silently dropped.

## Frozen criterion

**Regime purity:** a historical calendar quarter is a match if VEA spent
**≥ 90% of its trading days classified Bull / Low Vol** by the existing,
unmodified regime classifier (no new indicator, no re-estimation — the same
`threshold_regime` function already used everywhere else in this project).

This single criterion is used because it is the one concrete, quantifiable
pattern Stage A actually surfaced as distinctive about Q3 2025 (as opposed to
the market-context levels, which argued against a VEA-specific or unusual macro
explanation). No second criterion (VIX level, momentum, currency) is added,
because Stage A did not find those to be unusual relative to Q3's peer
benchmarks — adding them now, after the fact, would be exactly the kind of
after-the-result criterion-shopping this protocol exists to prevent.

## Search universe

All calendar quarters for VEA from the start of available regime-classified
history (2010, once past the classifier's own warm-up) through 2026 Q1 —
**the full history, not just the two prior OOS windows** — since the question
is whether this environment appears "elsewhere in the historical record" per
the pre-registered Question 4, not only within already-tested periods. Q3 2025
itself is included in the reported distribution (it is the motivating case,
not held out), but is called out separately in the results.

## Conditional performance to report

For matching ("pure") vs. non-matching quarters: number of quarters, mean/
median market-neutral regime return per quarter, Sharpe of the pooled matching-
quarter return series vs. pooled non-matching series, win rate (quarters with
positive market-neutral return), and a permutation-style comparison (is the
matching-quarter mean meaningfully different from a random quarter's mean).

---
*Committed prior to running `scripts/vea_q3_stage_b_historical_analogues.py`.*
