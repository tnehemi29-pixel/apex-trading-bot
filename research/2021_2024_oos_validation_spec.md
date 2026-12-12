# APEX Research Pre-Registration — 2021–2024 Out-of-Sample Validation

**Frozen before any 2021–2024 result was computed or examined.** This file is committed
to git prior to running the evaluation script, so the commit timestamp/hash is a
verifiable record that nothing below was adjusted after seeing the outcome.

## 1. Hypothesis

> APEX's Bull / Low-Volatility (and, for two tickers, Bull / High-Volatility) regime
> signal produces positive risk-adjusted returns across multiple liquid ETFs after
> realistic costs and statistical correction.

Possible conclusions, decided only by what the numbers below actually show:
**SUPPORTED**, **PARTIALLY SUPPORTED**, **NOT SUPPORTED**, or **INCONCLUSIVE**.

The prior finding (see commit `08defc9`) was discovered using the full 2013–2024
walk-forward OOS window with no separate held-out slice. This is that missing
confirmation step.

## 2. Time split

- **Development / Discovery period:** 2013-01-01 to 2020-12-31 (where the original
  finding was made).
- **Untouched out-of-sample period:** 2021-01-01 to 2024-12-31. No return, Sharpe,
  p-value, or any other statistic from this period has been computed, viewed, or used
  to influence anything in this document.

## 3. Assets and regimes under test (pre-specified, fixed set of 6 — no others)

| # | Ticker | Regime |
|---|--------|--------|
| 1 | SPY | Bull / High Vol |
| 2 | IWM | Bull / High Vol |
| 3 | IWM | Bull / Low Vol |
| 4 | XLF | Bull / Low Vol |
| 5 | TLT | Bull / Low Vol |
| 6 | VEA | Bull / Low Vol |

These are exactly the 6 pairs that survived Bonferroni correction in the prior
36-test sweep. No ticker is added to this list because it happens to perform well in
2021–2024 — that would defeat the purpose of a held-out test.

## 4. Signal definition (frozen, unchanged from prior work)

- **Alpha models:** `MomentumModel(lookback=20, horizon=5)` +
  `MeanReversionModel(window=20, horizon=5)`, combined in an `EnsembleModel` with
  precision-weighted averaging (weights fit on training data only, frozen per refit
  cycle).
- **Regime classifier:** `threshold_regime` — rule-based, causal, non-learned: Bull/Bear
  from trailing 20-day return sign, Low/High Vol from realized 20-day vol vs. its own
  expanding median. No parameters here were tuned on any backtest result.
- **Walk-forward:** expanding window, `min_train_periods=756` (~3 years),
  `retrain_every=21` (~monthly).

## 5. "Entry" / "exit" rules

This is a continuously-rebalanced position-sizing strategy, not discrete round-trip
trades. Every trading day the target position is recomputed; a "trade" for reporting
purposes is any day the position changes. There are no separate stop-loss or
take-profit rules beyond what the daily re-sizing already implies.

## 6. Position sizing (frozen)

`volatility_target_sizing`: `position = sign(expected_return) × target_annual_vol /
forecast_vol`, clipped to `max_leverage`. Confidence is a minimum-bar gate
(`min_confidence=0.05`), not a magnitude multiplier.
- `target_annual_vol = 0.10`
- `max_leverage = 1.0`

(This is the original research parameterization, not the smaller live-trading size —
sizing is a scalar and doesn't change Sharpe, so using the research setting keeps this
comparable to the prior finding.)

## 7. Transaction-cost assumptions

Primary result reported at **5 bps** one-way (the standard used throughout this
project). Sensitivity analysis additionally run at:
- 0 bps (theoretical, cost-free)
- 2 bps (low)
- 5 bps (moderate — primary)
- 15 bps (conservative)

## 8. Statistical tests

- **Block bootstrap** (block size 20 days) for a 90% confidence interval on Sharpe,
  computed separately on the development slice and the untouched slice.
- **Permutation test**: circular-shift the position series against the fixed
  return series, **n = 5000 permutations** (floor p-value = 1/5001 ≈ 0.0002).
- Also reported: CAGR, annualized volatility, max drawdown, profit factor, win rate,
  number of observations (days in regime within the period), number of trades
  (position-change days), average daily return within the period.

## 9. Multiple-testing correction

**Bonferroni, for exactly 6 pre-specified tests: α = 0.05 / 6 ≈ 0.00833.**

This is decided now and will not change after results are seen. It is a materially
looser correction than the 36-test sweep that originally found these 6 pairs, because
this stage is *confirmatory* on a pre-specified hypothesis set, not exploratory —
standard statistical practice, not a way to make passing easier after the fact.

## 10. Success criteria (decided now, not after)

A ticker/regime pair is judged **SUPPORTED** only if, on the **untouched 2021–2024
period**, ALL of the following hold:
1. Bootstrap 90% CI on Sharpe excludes zero and is positive.
2. Permutation p-value < 0.00833 (the corrected threshold).
3. Net-of-cost (5 bps) Sharpe is economically meaningful, not just statistically
   nonzero — set at Sharpe ≥ 0.3 as a floor (a threshold picked now, before results,
   specifically to guard against a statistically-significant-but-trivial outcome).
4. Not driven by a single concentrated episode (checked qualitatively per pair: regime
   observed across more than one calendar year within 2021–2024, no single quarter
   contributing more than ~50% of total regime-period return).

**PARTIALLY SUPPORTED**: some but not all 6 pairs meet the bar above.
**NOT SUPPORTED**: none meet the bar.
**INCONCLUSIVE**: a pair has too few regime-days in 2021–2024 to test at all
(`< 60` observations) — reported as untestable, not counted as pass or fail.

## 11. Placebo test (planned, run after the primary result, same untouched period)

For each of the 6 tickers, circularly time-shift the *regime label series itself* by
many random offsets (preserving the regime's own persistence/duration structure while
breaking its true alignment with market history), rerun the identical
filter-then-bootstrap-then-permutation pipeline on each shifted "placebo regime," and
compare the real result's effect size against this placebo distribution. This tests
whether the analysis pipeline itself tends to manufacture apparent significance out of
an arbitrarily-defined but similarly-structured regime, independent of whether the
regime label is meaningful.

---
*Committed prior to running `research/oos_2021_2024_evaluation.py`. Do not edit this
file after results are known — if the methodology needs to change, that is itself a
new, separately logged research decision, not a silent edit here.*
