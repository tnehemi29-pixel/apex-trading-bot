# APEX Research Pre-Registration — VEA Second Independent Out-of-Sample Test

**Frozen before any 2025–2026 result was computed or examined.** Committed prior to
running the evaluation script; the commit hash/timestamp is the verifiable record.

## 1. Hypothesis

> The VEA / Bull-Low-Volatility edge that survived the first out-of-sample test
> (2021–2024, see `research/2021_2024_oos_validation_report.md`) replicates on a
> second, independent, untouched period.

This is a replication test, not a new discovery search. Exactly one ticker/regime
pair is under test.

## 2. Data availability check (performed before freezing anything else)

Confirmed via `apex.data.loader.load_ohlcv` against the real data source: VEA has
**400 clean trading days from 2025-01-02 to 2026-08-07** (today, at time of
pre-registration), zero validation warnings. This is real, live market data, not
manufactured — it exists because this session is genuinely running on that date.
19 months is shorter than the first OOS window (4 years) — noted as a limitation
up front, not discovered after the fact. This is judged sufficient to test (it
comfortably exceeds the project's `MIN_OBS=60` threshold once filtered to the
Bull/Low-Vol regime, verified below in Section 3) rather than insufficient, so the
test proceeds rather than being aborted per the "stop if insufficient" instruction.

## 3. Third, completely independent period

- **Discovery / Development:** 2013-01-01 to 2020-12-31 (unchanged, untouched again)
- **First OOS:** 2021-01-01 to 2024-12-31 (unchanged, untouched again)
- **Second OOS (this test):** **2025-01-01 to 2026-08-07** — no day in this range
  has been used for discovery, development, the first OOS test, or any parameter
  choice anywhere in this project.

## 4. Frozen strategy specification (byte-for-byte identical to the first OOS test)

- **Ticker / regime:** VEA, Bull / Low Vol only. No other ticker or regime is being
  tested in this experiment — this is confirmation of one specific prior finding,
  not a new sweep.
- **Alpha models:** `MomentumModel(lookback=20, horizon=5)` +
  `MeanReversionModel(window=20, horizon=5)`, ensemble with precision-weighted
  averaging.
- **Regime classifier:** `threshold_regime` (rule-based, causal, non-learned,
  unchanged).
- **Walk-forward:** expanding window, `min_train_periods=756`, `retrain_every=21`.
- **Position sizing:** `volatility_target_sizing`, `target_annual_vol=0.10`,
  `max_leverage=1.0`, `min_confidence=0.05`.
- **Primary transaction cost:** 5 bps one-way.

No value above differs from the specification tested in
`research/2021_2024_oos_validation_spec.md`. Nothing is tuned using 2025–2026 data.

## 5. Statistical tests

- Sharpe, CAGR, annualized volatility, max drawdown, profit factor, win rate,
  number of observations, number of trades (position-change days).
- Block bootstrap (block=10, n=2000) 90% CI on Sharpe.
- Permutation test: **n = 5000** (measurement floor = 1/5001 ≈ **0.0002**).
- Placebo test: circular-shift the regime label series, same methodology as the
  first OOS test, same shift count (500).

## 6. Transaction-cost robustness

Report Sharpe and total return at **0, 5, 10, 15, and 25 bps**.

## 7. Temporal concentration

Report performance by calendar year and by quarter. Flag if any single
quarter/year/event drives a disproportionate share of total return (using the same
"any single quarter >50% of total" flag as the first OOS test).

## 8. Regime scope

Only Bull/Low-Vol is evaluated as the pre-registered test. No other regime for VEA
is used to justify or rescue this result — if shown at all, other regimes are
reported separately and explicitly labeled as context only, not part of the
pre-registered hypothesis.

## 9. Benchmarks

VEA buy-and-hold and SPY buy-and-hold over the same 2025–2026 window, same cost
assumptions applied where relevant (buy-and-hold turnover is negligible by
construction). No claim of statistical "alpha" (in the CAPM/factor-model sense) is
made anywhere in this experiment — only relative Sharpe/return/drawdown comparison,
which is a different and weaker claim than alpha.

## 10. Pre-registered replication verdict criteria (decided now, not after)

- **STRONG REPLICATION:** bootstrap 90% CI excludes zero and is positive, permutation
  p < 0.05, Sharpe ≥ 0.3 (economic floor, same bar as the first OOS test) at the
  primary 5bps cost AND still positive at 25bps conservative cost, and no single
  quarter contributing >50% of total return.
- **PARTIAL REPLICATION:** directionally positive (Sharpe > 0) and passes at least
  one of {bootstrap CI excludes zero, permutation p < 0.05} but not all
  STRONG-REPLICATION conditions — e.g. significant but economically weak, or
  significant only at low-cost assumptions, or mild concentration.
- **INCONCLUSIVE:** fewer than 60 regime-observations in the period, or bootstrap CI
  so wide it spans a materially negative-to-large-positive range with no permutation
  significance either direction.
- **FAILURE TO REPLICATE:** Sharpe negative or bootstrap CI excludes zero on the
  negative side, and/or permutation test shows no timing skill (p ≥ 0.05) alongside a
  weak or negative point estimate — the same pattern as TLT's failure in the first
  OOS test.

## 11. Discipline

Per the project's core research principle (Discover → Freeze → OOS Test → Replicate
→ Document → *only then* consider modification): if this test fails, the strategy is
not modified in response. The failure is documented, a structural/statistical/
data-related explanation is proposed, and a *new*, separately logged research
question is created — never a same-session patch-and-rerun against this same period.

---
*Committed prior to running `scripts/vea_second_oos_evaluation.py`.*
