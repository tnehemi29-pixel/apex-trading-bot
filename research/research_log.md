# APEX Research Log

Append-only. Never edit or delete a prior entry — if a finding is later revised,
add a new entry that references the old one. This is the "institutional memory"
required by the project's own governance sections.

---

## 2026-08-10 — Milestone: Multi-fund Bull-regime edge, sweep vs. Bonferroni vs. genuine OOS

**Research question:** Does APEX's momentum/mean-reversion signal, found to have a
Bull-regime edge on SPY alone, replicate across other liquid ETFs — and does it
survive a genuinely untouched out-of-sample period?

**Initial finding (commit `08defc9`):** A 36-test sweep (9 tickers × 4 regimes,
500 permutations each) appeared to show a validated edge in 7 of 9 tickers.

**Methodological flaw discovered:** The permutation test's floor p-value at
n=500 (1/501≈0.002) could never survive a proper Bonferroni correction for 36
tests (0.05/36≈0.00139) — the "7 of 9" result was a statistical-power artifact,
not evidence.

**Correction applied:** Re-ran with 4999 permutations (floor 0.0002) on exactly the
originally-flagged pairs, evaluated against the corrected threshold. Result thinned
to 6 pairs: SPY & IWM (Bull/High Vol), IWM/XLF/TLT/VEA (Bull/Low Vol). GLD and XLE —
the least economically plausible hits — were correctly eliminated.

**New test (commit `a8274de` spec, this entry's evaluation):** Pre-registered a
frozen methodology (6 fixed pairs, 2013–2020 development / 2021–2024 untouched
split, 5000 permutations, Bonferroni α=0.00833, economic-significance floor,
concentration check, placebo test) *before* computing any 2021–2024 number. Full
report: `research/2021_2024_oos_validation_report.md`.

**Final result:** Only **VEA / Bull-Low-Vol** survives the untouched period
(OOS Sharpe 3.23, CI [2.05,4.35], p at measurement floor, robust across all cost
levels, 100th-percentile vs. placebo). SPY and IWM (Bull/High-Vol) are directionally
consistent but statistically inconclusive (bootstrap CI crosses zero). XLF missed by
p=0.0084 vs. a 0.00833 bar. IWM (Bull/Low-Vol) showed OOS concentration red flags.
**TLT reversed outright** (Sharpe -1.57, placebo-confirmed real reversal, beats only
0.8% of placebo shifts) — plausibly explained by the 2022+ rate-hiking regime being
structurally unlike the near-zero-rate 2013–2020 data the pattern was found in.

**Conclusion:** Hypothesis PARTIALLY SUPPORTED. The original 36-test sweep's
apparent breadth does not survive proper correction plus genuine out-of-sample
testing — one real, clean, economically meaningful signal (VEA) remains; the rest
were mostly noise, with one informative structural failure (TLT).

**Per project governance:** no strategy modification follows this failure record.
TLT's reversal and the near-misses (SPY, IWM Bull/High-Vol, XLF) are documented as
open research questions, not silently patched.

**Next research question:** (1) Does VEA's result survive a *second* independent
out-of-sample split (e.g. a rolling-origin test), or was 2021–2024 itself a lucky
window for international developed equities? (2) For TLT specifically: does
conditioning the regime definition on the actual rate environment (rather than
pure price-trend/vol) recover a real signal, or is the underlying pattern gone for
good in a non-ZIRP regime? (3) Parameter-neighborhood stability check on VEA's
result (Volume III) — has not yet been done.

---

## 2026-08-10 — VEA second independent OOS replication test

**Research question:** Does the VEA / Bull-Low-Vol edge (research question #1
above) survive a *second*, completely independent out-of-sample period, or was
the first OOS result itself period-specific?

**Pre-registration (commit `b3ba27d`):** Frozen spec
(`research/vea_second_oos_spec.md`) committed before computing any number from
the new period. Third, independent window identified: 2025-01-01 to 2026-08-07
(today) — 400 real trading days, verified never used in discovery, development,
or the first OOS test. Strategy specification byte-for-byte identical to the
first OOS test; nothing tuned on the new data. STRONG/PARTIAL/INCONCLUSIVE/FAILURE
criteria fixed in advance, including a pre-set concentration bar (no single
quarter >50% of total return).

**Result (`research/vea_second_oos_report.md`):** n_obs=201, Sharpe=2.414,
bootstrap 90% CI [1.050, 3.658] (excludes zero), permutation p=0.00020 (n=5000,
at the measurement floor), beats 96.6% of 500 placebo-shifted regimes, remains
positive even at a conservative 25bps cost (Sharpe 1.206). All of that reads as a
clean pass — **except** the pre-registered concentration check: 67.2% of total
return came from a single quarter (2025 Q3), above the 50% bar set before the
result was seen. 2026 year-to-date (partial, 26 regime-days) is mildly negative.
Turnover was also markedly lower than the first OOS test (26 trades over 201 obs
vs. 90 over 351).

**Verdict: PARTIAL REPLICATION** — not STRONG (concentration bar failed), not a
FAILURE (no sign flip, strong statistics otherwise, unlike TLT's reversal). The
three-period chain (development Sharpe 1.703 → first OOS 3.231 → second OOS
2.414) shows a consistently positive, non-reversing effect across three
non-overlapping windows — materially more evidence than existed before this test
— but the concentration flag means it is not yet the clean, stable result needed
to justify a paper-trading promotion decision.

**Per project governance:** no strategy modification follows this result. The
concentration finding proposes a plausible but unconfirmed explanation (the 2025
Q3 international-equity rally coinciding with the regime) — a new, separate
research question, not something patched into the existing spec.

**Next research question:** (1) Was 2025 Q3's contribution actually driven by a
specific identifiable macro event (would require examining what happened in
international equities that quarter) — confirming or ruling out the concentration
hypothesis. (2) A third confirmation once more 2026 data exists, given the current
test's second period is still only 19 months (partial) — genuinely new data, not
a backward-looking repeat. (3) The TLT structural-break and near-miss (SPY, IWM
Bull/High-Vol, XLF) questions from the prior entry remain open and untouched.

---

## 2026-08-10 — VEA Q3 2025 concentration investigation (explanatory, not predictive)

**Research question:** Why did 67.2% of the second OOS period's return come
from 2025 Q3 (research question #1 from the prior entry)? Explanatory only —
findings here are not converted into a trading feature without a new,
separately pre-registered, genuinely out-of-sample test.

**Pre-registration:** Two-stage freeze. Stage A methodology + market-context
variable list committed first (`research/vea_q3_concentration_spec.md`, commit
`d81d4e4`), before any Q3 decomposition or market data was examined. Stage B's
specific numeric similarity criterion committed separately
(`research/vea_q3_similarity_criteria.md`, commit `60c7a85`), after Stage A ran
but before any historical window was evaluated against it.

**Stage A findings (`scripts/vea_q3_stage_a_analysis.py`):** Q3 2025 was **not**
a VEA-specific anomaly — SPY (+7.75%), QQQ (+9.59%), IWM (+11.14%), and VXUS
(+6.35%) all outperformed VEA's own +5.31% that quarter; this was a broad, calm
(VIX fell to 16), risk-on quarter, not something isolated to this ETF. What
*was* distinctive: VEA spent 60 of 64 Q3 trading days (93.75%) classified
Bull/Low-Vol — an unusually pure, sustained regime instance versus typically
mixed quarters. Concentration was real but nuanced: top-3 days by magnitude sum
to >100% of the quarter total (some large days were negative, offsetting
others — not one clean windfall), and 1 of 14 trade-holding episodes explained
43.2% of the total. A planned concentration statistic (top-1-day share of
quarterly total) proved numerically unstable near zero-total quarters and was
retired in favor of the episode-level measure — reported as a limitation.

**Stage C findings (`scripts/vea_q3_stage_c_historical_analogues.py`):** Only 3
of 50 quarters (6%) in VEA's full available history meet the frozen ≥90%
purity criterion — 2014 Q2 (+1.40%), 2017 Q1 (**-0.31%, a loss**), and 2025 Q3
(+3.56%, the motivating case and the best of the three). Matching-quarter mean
(1.55%) vs. non-matching mean (1.10%) — permutation test p=0.621, not
distinguishable from chance. Matching quarters even had a *lower* win rate
(66.7%) than non-matching (76.6%).

**Classification: PLAUSIBLE BUT UNCONFIRMED** (full report:
`research/vea_q3_concentration_report.md`) — a concrete, Stage-A-derived
mechanism exists (sustained regime purity → more room for the signal to
compound) and is not contradicted by the evidence, but there are only 3
historical instances ever, one of which lost money. Not enough to confirm a
generalizable pattern; not enough to rule one out either.

**Effect on prior verdict:** none. `research/vea_second_oos_report.md`'s
PARTIAL REPLICATION verdict is unchanged — this investigation explains the
concentration without resolving whether it should be trusted going forward.

**Per project governance:** no strategy modification, no new feature, no
regime-threshold change followed from this investigation, regardless of the
PLAUSIBLE-BUT-UNCONFIRMED outcome. The survivorship/selection guard was
respected throughout — no other ETF was scanned to manufacture a confirming
analogue; the n=3 result is reported on VEA alone, as found.

**Next research question:** (1) The regime-purity hypothesis remains
untestable with adequate power on VEA alone (n=3) — would need either more
calendar time to pass, or a *separately pre-registered* test of the same
purity criterion across the other already-validated tickers (SPY, IWM) in this
project, never a retrofit onto this investigation. (2) TLT's structural break
and the SPY/IWM/XLF near-misses from two entries prior remain open and
untouched.

---

## 2026-08-10 — Regime purity cross-asset replication test (SPY, IWM): INCONCLUSIVE

**Why created:** the VEA regime-purity finding (previous entry, PLAUSIBLE BUT
UNCONFIRMED at n=3) raised an obvious follow-up: is this specific to VEA, or
does it generalize? This experiment tests that directly, and separately adds a
leakage-free predictive design that the original VEA work never had.

**Pre-registered** (`research/regime_purity_cross_asset_spec.md`, commit
`6207695`, before any SPY/IWM number was examined): 90% purity threshold fixed
(not re-derived), Bonferroni correction for 2 primary hypotheses (α=0.025), a
5-qualifying-quarter sample-size floor forcing INCONCLUSIVE below it regardless
of p-value, three predefined time-stability eras, and — critically — a strict
separation between a purely *descriptive* analysis (same-quarter purity vs.
same-quarter return) and a *predictive, leakage-free* one (prior-quarter purity
→ next quarter's return), since the original VEA investigation only ever tested
the descriptive (non-actionable) version.

**Result** (`research/regime_purity_cross_asset_report.md`): both assets are
severely data-starved on the exact ≥90% criterion — SPY has 3 qualifying
quarters in 16+ years, IWM has **1**. Both fall below the pre-registered floor
and are automatically INCONCLUSIVE regardless of point estimates, even though
SPY's descriptive numbers looked tempting in isolation (100% win rate across
its 3 quarters, +1.32pp mean difference, though still short of the
Bonferroni-corrected bar at p=0.132). Beyond the sample-size problem: signs
were **not consistent** across assets or between descriptive/predictive framings
(SPY's descriptive difference was positive, its own predictive difference was
negative; IWM's showed the same kind of sign flip) — evidence against, not
merely insufficient evidence for, a generalizable relationship.

**Conclusion: INCONCLUSIVE**, cross-asset. The regime-purity explanation does
not extend beyond VEA on the evidence available. Per the pre-registered stop
conditions, the 90% threshold was not lowered, searched, or adjusted in
response.

**Effect on prior verdicts:** none. VEA Bull/Low-Volatility strategy remains
PARTIAL REPLICATION; VEA Q3 concentration explanation remains PLAUSIBLE BUT
UNCONFIRMED. Neither VEA conclusion was recomputed or altered — only quoted
for reference.

**Per project governance:** no strategy modification, no threshold change, no
new feature followed from this result.

**Next research question:** the regime-purity thread is now reasonably
exhausted across all three tested assets without a confirmable generalizable
signal — further pursuit would need either (a) a fundamentally different,
independently pre-registered purity/persistence measure (not just re-testing
90% at a different level, which the stop condition explicitly forbids doing
reactively), or (b) simply waiting for more calendar time across all three
assets. The TLT structural-break and SPY/IWM/XLF near-miss questions from
earlier entries remain the more promising open threads.

---

## 2026-08-10 — First OOS near-miss reassessment: SPY/IWM stopped, XLF PARTIAL

**Why created:** three candidates from the first OOS test
(`research/2021_2024_oos_validation_report.md`) narrowly missed their
significance bar — SPY and IWM (Bull/High-Vol, bootstrap CI crossed zero) and
XLF (Bull/Low-Vol, missed by p=0.00007). This experiment asked whether any
contain enough evidence to justify a new hypothesis, without touching the
strategy.

**Pre-registered** (`research/near_miss_reassessment_spec.md`, commit
`bce9b3f`): before computing anything, checked data availability honestly.
Found that SPY and IWM's 2025–2026 quarterly returns were already computed and
reported in the regime-purity cross-asset investigation (previous entry) —
real prior exposure, even though for an unrelated question. **Per the
pre-registered instruction to stop rather than reuse already-seen data, no new
SPY or IWM analysis was run.** Both classified INCONCLUSIVE due to **data
exhaustion**, explicitly distinguished from their original "weak evidence"
finding, which stands unaltered. XLF was never touched by that prior
investigation, so its 2025–2026 window was genuinely untouched — a real
replication test proceeded for XLF only, with the multiple-testing correction
still pre-registered for the full 3-candidate family (α=0.05/3≈0.0167) despite
only one candidate being tested.

**XLF result** (`research/near_miss_reassessment_report.md`,
`scripts/xlf_near_miss_replication.py`): Sharpe 1.655, bootstrap 90% CI
[0.0165, 3.274] (excludes zero, but barely), permutation p=0.0002 (floor, well
under the corrected bar), beats 94.8% of placebo shifts — genuinely stronger
statistical evidence than the original near-miss. But: at a conservative 25bps
cost, Sharpe inverts to **-0.216** (135 trades over 197 days — much higher
turnover than VEA's replication, so costs bite far harder), and 65.6% of total
return came from a single quarter — **2025 Q3, the same quarter that drove
VEA's own concentration issue.** Verdict: **PARTIAL** — real signal, not
economically robust, not clean.

**Conclusion:** overall experiment classification is **PARTIAL**, not
"failed/inconclusive across the board" — the Section 15/19 stop-searching
trigger is not met, since XLF's result is PARTIAL, not FAILED or
INCONCLUSIVE. The honest summary of the evidence to date: a small number of
specific, real, but economically fragile and often quarter-concentrated
signals (VEA, now also XLF) exist somewhere in this signal family, alongside
genuinely untested candidates (SPY, IWM) — narrower than either "a broadly
generalizable APEX edge" or "no edge anywhere."

**Notable cross-reference:** XLF's best quarter (2025 Q3, +3.51%) matches
VEA's best quarter in its own replication test (2025 Q3, +3.58%) almost
exactly — independent confirmation that 2025 Q3 was a broadly favorable
episode across multiple instruments, reinforcing (not newly testing) the
earlier Q3 concentration investigation's finding.

**Per project governance:** no strategy modification, threshold change, or new
feature followed from this experiment, for either the stopped candidates or
XLF's PARTIAL result.

**Next research question:** whether 2025 Q3 was itself a genuinely unusual,
identifiable macro episode that broadly benefited this signal family (a
question about the market environment, now supported by two independent
instruments showing the same concentration quarter) — would need its own fresh
pre-registration, and likely needs more calendar time to pass before a
genuinely untouched test period exists again for any of VEA, XLF, SPY, or IWM.
The TLT structural-break question remains open and untouched.

---

## 2026-08-10 — TLT structural break investigation: not a 2022 break, REGIME-DEPENDENT

**What was originally observed:** TLT / Bull-Low-Vol failed the first OOS test
(Sharpe -1.57, placebo-confirmed real), tentatively attributed to "the 2022+
rate-hiking regime" in that report — flagged there as a hypothesis, not a
confirmed cause.

**What was tested** (`research/tlt_structural_break_spec.md`, commit
`920218f`): implementation audit first (data clean; no TLT-specific code path;
regime classifier correctly shows zero Bull/Low-Vol days for TLT in 2022
itself — a structural fact checked before writing the spec, which reshaped the
periodization since the "hiking era" bucket is nearly empty by construction).
Then: pre-registered era comparison (2013-2021 / 2022-2023 / 2024+, justified
by independently-known Fed policy history), rolling 252-day Sharpe, a
corrected signal-outcome correlation analysis, rate-environment conditional
performance (frozen 60-day TNX-change thresholds), placebo calibration at
three economically arbitrary split points, and a duration-effect comparison
across IEF/SHY/AGG.

**What the evidence showed** (`research/tlt_structural_break_report.md`):
- Pre-hike Sharpe 1.57 (n=842) vs. post-hike Sharpe -2.18 (n=222); the
  "hiking" bucket itself has only 6 observations and is uninformative alone.
- **The rolling-Sharpe trajectory shows gradual decline starting in 2019** —
  three years before the Fed began hiking — crossing negative by late 2020,
  with the sharpest deterioration actually in 2025-2026, well after the
  hiking cycle nominally ended. Not a sharp 2022 break.
- **Placebo calibration is decisive against the "2022 break" story**: 2 of 3
  arbitrary, economically meaningless split points (2018, 2020) produced
  statistically significant "before vs. after" gaps (p=0.001, p=0.014) of
  comparable or greater significance than the real 2022 split (p=0.0018) —
  consistent with a broad multi-year decline, not an isolable break at one
  meaningful date.
- **Rate-environment dependence is real but counter to the original
  hypothesis**: Stable rates were the *best* environment (Sharpe 1.49),
  Falling rates the *worst* (Sharpe -1.20), Rising rates only moderate
  (Sharpe 0.51) — the opposite of "rising rates broke it."
- **Duration-effect check across IEF/SHY/AGG did not support a generic
  fixed-income phenomenon**: TLT was the only one of the four strongly
  positive pre-hike and strongly negative post-hike; the other three were
  already weak/negative before 2022.
- **A real bug was found and fixed** in this investigation's own new
  signal-outcome correlation code (an incorrectly-aligned forward-return
  calculation), transparently corrected within the same investigation — did
  not affect any previously reported result, since it was never part of the
  shared, tested pipeline.

**Conclusion: REGIME-DEPENDENT**, not STRUCTURAL BREAK, not
IMPLEMENTATION FAILURE, not RANDOM/INCONCLUSIVE, not UNEXPLAINED. The
original "2022 rate-hiking cycle" explanation is substantially revised: the
real story is a gradual multi-year decline (starting 2019) combined with
genuine but counter-to-hypothesis rate-environment dependence.

**What remains unknown:** why the decline specifically began around 2019;
whether the Stable-good/Falling-bad pattern generalizes to other rate-
sensitive instruments; whether a relationship-monitoring mechanism would have
flagged this earlier than the fixed OOS test cycle did.

**Per project governance:** no strategy modification, threshold change, or
regime redefinition followed from this investigation. Three architectural
concepts (Static / Relationship-Monitoring / Kill-Switch) were named as
research directions only, per the originating request — none implemented.

**Next research question:** (1) prospective backtest of a relationship-
monitoring mechanism itself (would it have caught the 2019-2020 decline
earlier than the fixed test cycle?) — a new, separately pre-registered
experiment about monitoring, never combined with a strategy change. (2)
Whether the rate-environment pattern generalizes across instruments. (3) TLT's
unusual pre-hike outperformance relative to IEF/SHY/AGG, independent of the
later decline, as its own question.

---

## 2026-08-19 — INCIDENT: unexplained XLF position loss, Alpaca paper account

**Not a research finding — a data-integrity incident affecting the APEX-V1
prospective track record.** Recorded here per the same "never silently
absorb an anomaly" discipline as every other entry in this log.

**What happened:** The 2026-08-19 daily run recorded account equity of
$55,236.09, down from $100,755.49 as of the prior recorded snapshot
(2026-08-18T15:55:21Z) — a ~45% single-day drop. That day's actual
benchmark returns for every ticker in the universe were small (-1.8% to
+0.5%; see `reports/prospective/2026-08-19.md`), and the two orders APEX
itself submitted that day (XLF BUY 429, IWM SELL 50) do not account for
anywhere near this magnitude of change.

**Root cause, as far as it can be established from read-only APIs:**
Tallying every XLF order APEX ever submitted (BUY 781 / 6 / 15, SELL 11,
BUY 43, SELL 44, BUY 429 — 2026-08-11 through 2026-08-19) implies a
position of 1,219 shares. The live Alpaca paper account reported 429
shares. Pulling the complete Alpaca account-activity log for XLF back to
account inception (2026-08-03, `GET /v2/account/activities?symbol=XLF`)
shows every one of those fills and nothing else — no sell, no corporate
action, no journal entry accounting for the missing ~790 shares. The
current 429-share position's cost basis (`avg_entry_price=$57.93`) exactly
matches only the 2026-08-19 buy, with zero blending from any earlier lot,
confirming the pre-existing position was already gone before that day's
job ran, not reduced by it.

**Ruled out:** manual intervention by the user in the Alpaca dashboard
(explicitly confirmed not to have happened). Not a bug in
`prospective_daily_job.py` or the ledger/equity-curve code — every APEX-
submitted order is fully accounted for in both our own ledger and Alpaca's
own fill history; the discrepancy is entirely in shares that left the
account through no order APEX (or the user) placed. Not a display/parsing
bug on our side: `check_alpaca_connection.py`, the trading client's
`get_open_position`, and the account-activities REST endpoint all
independently agree on the current (wrong-looking) state.

**Conclusion: UNEXPLAINED**, most likely a fault in Alpaca's paper-trading
environment itself (paper accounts are simulated and not held to the same
integrity guarantees as live brokerage accounts). Outside what can be
diagnosed or fixed from this codebase — recommended the user contact
Alpaca support with this account's activity log as evidence.

**Consequence for the V1 track record:** the 2026-08-19 equity-curve entry
and the resulting XLF/IWM position state are real observations of what the
paper account reported, and per the ledger's immutable/append-only
discipline are NOT edited or deleted retroactively. But they should NOT be
treated as evidence of trading performance in any future evaluation
(milestone checks, Sharpe/drawdown calculations) — the ~45% drop reflects
an account-level data anomaly, not a strategy outcome. Any future
milestone/evaluation report touching this date range should cite this
entry and treat 2026-08-19 as contaminated, not as a real drawdown day.

**Also affected:** this anomalous state was synced to the external Base44
dashboard via the automatic daily sync before the anomaly was discovered
(2026-08-19 run), since the sync pipeline has no plausibility check on
day-over-day equity swings. That dashboard now shows a ~45% one-day
drawdown that did not reflect real trading performance. Not yet corrected
pending a decision on how to annotate/handle it.

**Open questions, not yet resolved:** (1) whether Alpaca support can
explain or reverse this; (2) whether a sanity-check safeguard (flagging
implausible day-over-day equity swings before publishing/syncing) should be
added to the daily job going forward — proposed but not implemented,
pending the user's decision since it changes the job's alerting behavior.

**Update, 2026-08-21 — self-resolved.** No job ran on 2026-08-20 (no
scheduled-task or manual trigger that day). On 2026-08-21, a fresh
read-only check (`scripts/check_alpaca_connection.py`) shows the XLF
position at exactly **1,219 shares** — precisely the figure implied by
summing every order fill from 2026-08-11 through 2026-08-19, the number
that was "missing" during the incident — and account equity back to a
plausible $100,249.73, consistent with the pre-incident trajectory. The
position was never actually lost; it disappeared from Alpaca's paper
account state for some period between 2026-08-19 and 2026-08-21 and then
reappeared with no order, fill, or activity-log entry marking either the
disappearance or the return. This confirms the working theory: a transient
display/state glitch specific to Alpaca's paper-trading environment, not a
real trading loss, not caused by APEX, and not caused by the user.
**The safeguard added as a result of this incident (`apex.execution.
anomaly_check`) stays in place regardless** — it would have (and did)
correctly flag the glitch's appearance, and remains useful for catching
any future anomaly regardless of eventual cause. The 2026-08-19
equity-curve entry is still excluded from performance evaluation per the
original entry above; this update explains why the anomaly occurred
without changing that conclusion.

---

## 2026-09-14 — Project kickoff: APEX-INTRADAY-V1 continuous engine, Phase 1 delivered

**Not a research finding — a new project starting.** Recorded here per the
same institutional-memory discipline as every other entry: the full
architecture and binding constraints are frozen in
`research/intraday_v1_spec.md` before implementation, mirroring how
`research/prospective_v1_spec.md` froze APEX-V1 before its first
prospective day.

**Scope:** upgrade APEX from once-per-day to a continuously running,
event-driven paper-trading engine (**APEX-INTRADAY-V1**) that monitors the
existing 8-instrument universe throughout regular market hours, built in
10 phases per the frozen spec, implemented one phase at a time with the
full test suite re-run after each. APEX-V1 (the existing once-daily
strategy) is not modified by this project and continues running
unaffected — the new engine is entirely additive, under `apex/intraday/`.

**Binding research question** (not assumed true in either direction): does
continuous intraday monitoring and selective entry/exit improve
risk-adjusted paper-trading performance versus the existing once-daily
system, after realistic costs? Answered only from prospective evidence
once all 10 phases are operational (Phase 10) — never from partial-phase
results, and never by treating higher trade frequency as inherently
better ("NO TRADE" remains a valid, expected outcome of every cycle).

**Phase 1 delivered this commit** — event-driven scheduler only, no data
ingestion, signals, or trading yet: `apex/intraday/market_calendar.py`
(NYSE session classification via `pandas_market_calendars`, correctly
handling holidays and early closes — the codebase had no market-hours
awareness before this), `events.py` (the full event taxonomy the spec
defines, though only `MARKET_OPEN`/`MARKET_CLOSE`/`TIME_BASED_EVALUATION`
are constructed yet), `config.py` (evaluation-frequency and session
config; default cadence set conservatively to 15 minutes given
`YFinanceProvider`'s documented research-grade, delayed intraday data
quality — to be reassessed once Phase 2 exists), and `scheduler.py`
(`IntradayScheduler` — a pure, clock-injectable `tick()` step function plus
a deliberately trivial polling `run_forever()`, not a tight CPU loop).
219/219 tests pass (201 pre-existing + 18 new); no existing APEX-V1
behavior was touched.

---

## 2026-09-14 — APEX-INTRADAY-V1 Phase 2 delivered: intraday market-data engine

**Not a research finding — infrastructure delivery.** Phase 2 per
`research/intraday_v1_spec.md`: reliable, validated, timestamped intraday
data ingestion for both underlying ETF/fund data and options-chain data.
No feature computation, regime detection, signal generation, entry/exit
logic, or trading of any kind — Phase 2 ends at "validated intraday data
available," per its own frozen scope.

Delivered: `apex/intraday/bar.py` and `options.py` (data models, with
`market_timestamp`/`received_timestamp` kept permanently separate so
latency is measurable and look-ahead is structurally harder to introduce);
`apex/intraday/providers/` (`MarketDataProvider`/`OptionsDataProvider`
ABCs plus the only implementations, `YFinanceMarketDataProvider` and
`YFinanceOptionsProvider`); `apex/intraday/validation.py` (fails closed on
structural/impossible values, mirroring `apex.execution.
portfolio_export_validation`'s existing discipline as an independent
implementation); `apex/intraday/freshness.py`, `cache.py`, `store.py`
(CSV-backed, deduplicated, matching the existing ledger convention),
`latency.py`; and `apex/intraday/engine.py`'s `MarketDataEngine` —
non-blocking `poll()` (bounded exponential backoff on provider failure,
never hammering a down provider), `recover()` (restart backfill from the
last stored timestamp, never silently starting from "now"), and
`subscribe()` (the incremental feature-update hook future phases attach
to).

**Known, stated limitation, not a bug to fix later so much as an honest
boundary:** yfinance's options-chain data does not include delta/gamma/
theta/vega — Yahoo does not publish Greeks through this API. Every
`OptionQuote` from `YFinanceOptionsProvider` has those four fields as
`None`, and nothing in this codebase computes them independently (e.g. via
Black-Scholes) as a substitute — doing so would be inventing a value the
data source doesn't provide, which the originating request's Phase 2
section 5 explicitly prohibits. A future options-data provider with real
Greeks can populate those fields; this one cannot and does not pretend to.
Likewise, yfinance provides no live bid/ask for underlyings through this
API — `Quote.bid`/`ask` are always `None` from `YFinanceMarketDataProvider`,
with `last` derived from the most recent 1-minute bar's close instead.

274/274 tests pass (219 pre-existing + 55 new, covering every named test
scenario from the originating request's Phase 2 section 17: normal bar
arrival, duplicate bars, missing bars, out-of-order bars, stale data,
provider timeout, provider reconnect, restart recovery, timezone
conversion, and options-chain validation; market open/close/holiday were
already covered by Phase 1's calendar and scheduler tests). No existing
APEX-V1 or Phase 1 behavior was touched.

---

## 2026-09-14 — APEX-INTRADAY-V1 Phase 3 delivered: signal state & opportunity engine

**Not a research finding — infrastructure delivery.** Phase 3 per
`research/intraday_v1_spec.md`: signal state tracking, idempotency,
debouncing, position and opportunity-lifecycle state machines, and
persistence/recovery. **No new predictive feature, entry rule, or exit
rule was added** — every eligibility decision reuses APEX-V1's own
existing gate verbatim (`apex.intraday.strategy_gate`, calling the same
regime-gate-plus-sizing computation `apex.execution.signal_to_order` uses,
at the same production values `scripts/prospective_daily_job.py`
configures: `QUALIFYING_REGIMES = {"Bull / Low Vol"}` and
`SIZING_FN = partial(volatility_target_sizing, target_annual_vol=0.05,
max_leverage=0.5, min_confidence=0.05)`). Those two values are copied by
hand rather than imported, since Phase 3 must not modify or depend on the
frozen daily-job script — a known, stated limitation if V1's production
config is ever deliberately changed.

**Bug caught and fixed during testing, worth recording:** the signal
fingerprint (used for idempotency/duplicate detection, spec section 8)
originally included `position_state` as a component, following the spec's
own "possible components" list literally. Testing "the same market update
processed twice, right after it already caused an ENTRY_CANDIDATE
transition" exposed that this made the fingerprint of the resent,
otherwise-identical observation come out *different* from the first time —
because position_state is itself an output of processing that observation,
not an independent input. Fixed by excluding position_state from the
fingerprint; this is exactly the case section 7 requires catching ("if an
entry has already been processed, do not create another identical entry
merely because the scanner runs again"), and it would have silently failed
without the specific test that named that scenario.

Delivered: `apex/intraday/signal_events.py` (a separate event taxonomy
from Phase 1/2's market-data events — SIGNAL_INITIALIZED through
RISK_BLOCKED, plus LOOKAHEAD_VIOLATION and STATE_MISMATCH), `position_
state_machine.py` (explicit, enforced PositionState transition graph),
`strategy_gate.py` (described above), `signal_state.py`
(SignalStateEngine — the core: classification, idempotency, debouncing,
look-ahead rejection, stale-data flagging, entry/exit via the existing
gate only), `opportunity.py` (OpportunityCandidate lifecycle, ranking by
signal*confidence only — not a new ML model, TTL expiration, signal-to-
trade traceability), `options_state.py` (per-contract state separate from
the underlying, re-evaluation flagging on underlying signal change), and
`signal_store.py` (CSV persistence for all five entities section 21
names, restart recovery, state reconciliation). Reused Phase 2's
`append_dedup` helper (made public via a pure rename, no behavior change).

335/335 tests pass (274 pre-existing + 61 new). No existing APEX-V1,
Phase 1, or Phase 2 behavior was touched — confirmed by diff review before
committing (only `apex/intraday/store.py`'s rename and new Phase 3 files
were changed).

**No trading strategy was modified in Phase 3.**

---

## 2026-09-14 — APEX-INTRADAY-V1 Phase 4 delivered: continuous paper entry engine

**Not a research finding — infrastructure delivery.** Phase 4 per
`research/intraday_v1_spec.md`: the first phase authorized to create a
paper position. Turns a Phase 3 `ENTRY_CANDIDATE` into a simulated fill
(or a recorded rejection) inside a brand-new, fully separate simulated
paper portfolio. **No new predictive model, entry rule, exit rule, or
sizing formula was added.**

**Important scoping note, stated plainly:** the originating request's
framing ("the existing Risk Engine and Portfolio Engine retain veto
authority") assumes formal components that do not exist in this codebase.
APEX-V1's daily job has no separate Risk Engine or Portfolio Engine module
-- only the regime gate and sizing function `apex.intraday.strategy_gate`
already reused in Phase 3. Phase 4 does not invent a multi-factor Risk
Engine (drawdown, portfolio volatility, correlated exposure, sector/
asset-class concentration) to fill that gap; it implements hard,
configurable, infrastructure-only safety caps instead (max open positions,
max dollars/pct-of-equity per position, max % of average volume, an
absolute minimum-volume liquidity floor), clearly labeled as such.

Delivered: `apex/intraday/order.py` (OrderStatus state machine, PaperOrder/
Fill with quantity-weighted-average price tracking), `execution_model.py`
(simulate_fill -- entirely local, never touches the real Alpaca paper
broker; AGGRESSOR/cross-the-spread is the frozen default; the 5bps fee
rate is `scripts/prospective_daily_job.py`'s own COST_BPS reused
verbatim), `capital.py` (PaperPortfolioLedger -- a fully separate
simulated ledger with atomic capital reservation), `entry_engine.py`
(the 15-step entry pipeline: freshness, signal re-check against the
*current* SignalState, duplicate guards, position check, sizing via
APEX_V1_SIZING_FN, hard safety caps, liquidity checks including
options-specific open-interest/DTE/spread/contract-stability, capital
reservation, simulated execution, full audit record), and `entry_store.py`
(CSV persistence for PaperOrders/PaperFills/ExecutionEvents/
CapitalReservations/the intraday engine's own separate TradeLedger).

**Three bugs caught and fixed during testing, worth recording:**
(1) sizing computed equity by marking only the candidate's own ticker,
silently zeroing out any other open position's value for a multi-position
portfolio -- fixed by sizing off cash alone, a conservative simplification
rather than a subtly wrong number; (2) the liquidity check compared order
quantity against the same volume-based cap sizing had already applied,
making it almost always vacuously true -- added an independent absolute
minimum-volume floor; (3) `simulate_fill` had no concept of an options
contract multiplier, which would have understated options fees/slippage by
100x -- added an explicit `contract_multiplier` parameter.

Also required two small, additive, backward-compatible extensions to
already-delivered Phase 3 modules: `SignalState` gained
`previous_forecast_vol`/`current_forecast_vol` (Phase 3 never persisted
it, but Phase 4's signal re-check needs it to re-derive eligibility --
a gap only surfaced once Phase 4 tried to use it), and `RejectionReason`/
`OpportunityCandidate` gained a few new members/fields (all defaulted or
additive; only two direct test-side `SignalState(...)` constructions
needed updating, and all pre-existing Phase 3 tests still pass unchanged).

392/392 tests pass (335 pre-existing + 57 new). No existing APEX-V1,
Phase 1, Phase 2, or Phase 3 *behavior* was touched (confirmed by diff
review before committing) -- only additive extensions to Phase 3's own
data models, and new Phase 4 files.

**No trading strategy was modified in Phase 4.**

---

## 2026-09-14 — APEX-INTRADAY-V1 Phase 5 delivered: continuous paper exit engine

**Not a research finding — infrastructure delivery.** Phase 5 per
`research/intraday_v1_spec.md`: validates and executes the
`EXIT_CANDIDATE` position_state Phase 3's `SignalStateEngine.process()`
already produces. **Phase 5 does not re-derive whether a position should
exit** -- Phase 3 already re-checks the regime-gate-plus-sizing
eligibility every cycle and flags an open position the moment eligibility
is lost. `ExitEngine` handles everything after that.

**`ExitReason` vocabulary, scoped honestly the same way Phase 3/4 scoped
their own taxonomies:** `SIGNAL_REVERSAL`, `REGIME_CHANGE`, and
`ELIGIBILITY_LOST` are the only reasons ever actually constructed (reusing
fields Phase 3 already computed, not a new classification).
`STOP_CONDITION`/`PROFIT_TARGET`/`TIME_EXIT` exist in the taxonomy (the
spec requires the vocabulary) but are never constructed anywhere -- APEX-V1
has no such validated rule, and inventing one would violate this phase's
explicit research firewall. `DTE_EXIT`/`LIQUIDITY_EXIT` are real,
mirroring the exact same infrastructure safety floors Phase 4 already
enforces on entry, applied symmetrically on exit. The "emergency/risk"
priority tier reuses `apex.execution.anomaly_check.DAILY_PNL_PCT_THRESHOLD`
verbatim, generalized to one position's unrealized P&L -- strictly
diagnostic, never forcing an exit alone, matching that function's own
"flagged, not blocked" philosophy.

**A real gap in Phase 4 fixed via an additive extension, not a change to
any entry decision:** `PaperPortfolioLedger.positions` was only
`{ticker: quantity}` -- no entry price/signal/timestamp/cost-basis was
retained anywhere queryable, which Phase 5 needs for realized P&L, holding
period, and signal-at-entry-vs-exit. Added
`apex.intraday.position_registry.PositionRegistry`, populated by
`EntryEngine` via a new optional `position_registry` collaborator
(mirroring how `opportunity_engine` was already optional in Phase 4) --
bookkeeping of what was already decided, not a change to what gets
decided.

Also added: `QuantityReservation` on `PaperPortfolioLedger` (the exit-side
atomicity guarantee for section 23's concurrent-exit race, symmetric to
entry's cash reservation); `PositionState.PARTIALLY_CLOSED` (reusing the
coarse position-state model from Phase 3/4 -- the spec's finer-grained
`EXIT_VALIDATING`/`EXIT_APPROVED`/`EXIT_SUBMITTED`/`EXIT_PENDING` states
map onto the already-reused `apex.intraday.order.OrderStatus` progression,
not new PositionState members, exactly mirroring Phase 4's own entry-side
design). Section 32's "entry/exit conflict" is structurally prevented (a
ticker's position_state is a single value, never simultaneously
ENTRY_CANDIDATE and EXIT_CANDIDATE) rather than separately handled --
no conflict-resolution logic was invented.

**One latent correctness issue caught while writing this phase, not yet
present in shipped behavior:** the natural pattern (apply a confirmed
fill's requested quantity to the ledger/registry) is numerically identical
to using the fill's *actual* quantity today, since neither Phase 4's nor
Phase 5's execution model can currently produce a genuine partial fill --
but would silently diverge once one could. Fixed in `exit_engine.py`
(uses `fill.quantity` throughout); Phase 4's `entry_engine.py` was left
as-is since fixing it would mean editing already-validated entry logic,
which this phase is instructed not to do. Flagged for whichever future
phase implements genuine partial-fill simulation to address in both
places at once.

436/436 tests pass (392 pre-existing + 44 new: 10 position-registry, 6
new capital/quantity-reservation, 24 exit-engine, 4 exit-store). No
existing APEX-V1, Phase 1, Phase 2, Phase 3, or Phase 4 *behavior* was
touched (confirmed by diff review before committing) -- only additive
extensions to already-delivered intraday modules, and new Phase 5 files.

No research-firewall violation was recorded to
`research/future_hypotheses.md` this phase -- infrastructure was built,
not run against real prospective data, so no "exiting earlier would have
helped" type observation arose.

**No trading strategy was modified in Phase 5.**

---

## 2026-09-14 — APEX-INTRADAY-V1 Phase 6 delivered: portfolio risk engine & continuous orchestration

**Not a research finding — infrastructure delivery.** Phase 6 per
`research/intraday_v1_spec.md`: a formal portfolio state, a dedicated
configuration-driven risk engine, deterministic multi-candidate capital
allocation, reconciliation, a real halt/circuit-breaker, and
`PortfolioEngine`, coordinating Phases 1-5 into one event-driven cycle
(`process_cycle()`). **No trading strategy was modified.**

Baseline audit before any change (as instructed): 436/436 tests passing
at commit `331d32e`. No type-checker, linter, or build system is
configured anywhere in this repository — confirmed, not assumed, and
reported honestly in the final validation gate rather than fabricated as
passing (this is a plain-script research codebase, not a packaged
service; adding that tooling was not itself requested and is a separate
decision from building a portfolio risk engine).

`RiskLimits`/`RiskEngine` bound HOW MUCH of an already-eligible trade the
portfolio holds, never WHETHER `apex.intraday.strategy_gate` considers it
eligible — portfolio risk parameters stay structurally separate from
strategy parameters, the same discipline every `*Config` class in this
package already follows. `CapitalAllocator` ranks via Phase 3's existing
`rank_candidates` (not a new predictive model) and processes candidates
against a provisional projected-portfolio view so competing signals
resolve deterministically — the real, atomic capital reservation still
happens inside `EntryEngine.evaluate()`, which remains authoritative.

**Two real bugs found and fixed, both documented in the spec doc's full
bug-report format (root cause, fix, tests, effect on prior results —
neither affects any prior phase's results, both were latent and
unobservable until Phase 6 tried to run entries and exits together in one
continuous loop):**

1. Phase 4's `EntryEngine` never wired a successful entry's position_state
   back into `SignalStateEngine` — unlike `ExitEngine`, which Phase 5
   built correctly. A filled position stayed stuck at `ENTRY_CANDIDATE`
   forever, so Phase 3 never recognized it as open and never re-evaluated
   it for exit. Fixed by adding the same `signal_state_engine`
   collaborator pattern `ExitEngine` already used.
2. `PortfolioState.realized_pnl` summed only currently-open positions'
   own `.realized_pnl` field — but `PositionRegistry.close()` removes a
   position once fully closed, so a profitable day of round-trip trades
   read back as exactly $0.00 realized P&L. Fixed with a running
   cumulative total incremented by each exit fill's realized amount the
   moment it happens, independent of the position record's own lifetime.

Also required a safe, additive refactor of `EntryEngine`'s sizing logic
(extracted into a shared `_size_candidate()` method used by both
`evaluate()` and a new `estimate_notional()`) so the allocator's
pre-execution ranking estimate can never drift out of sync with what
`evaluate()` actually computes — one sizing implementation, not two.
Also added an opt-in `portfolio_equity` override to `EntryEngine.evaluate()`
(defaults to `None`, preserving exact prior behavior for every existing
caller) so `PortfolioEngine` can size off a correctly mark-to-market'd
multi-position equity figure instead of cash alone.

519/519 tests pass (436 pre-existing + 83 new). No existing APEX-V1 or
Phase 1-5 *behavior* was touched — confirmed by diff review before
committing (only additive extensions to `capital.py`, `entry_engine.py`,
`position_registry.py`, plus new Phase 6 files).

**No trading strategy was modified in Phase 6.**

## 2026-09-18 — APEX-INTRADAY-V1 Phase 7 delivered: performance attribution & research evaluation

Built `apex/performance/`: a measurement-only layer over the persisted
intraday paper records (portfolio snapshots, per-position snapshots, trade
ledger, closed trades). It produces MetricResult-based analytics with
explicit methodology and INSUFFICIENT_DATA statuses, a canonical
market-timezone daily equity series, deterministic drawdown episodes,
benchmark-relative statistics (no alpha claim), attribution by 14
dimensions (strategy, asset, asset class, regime, direction, signal /
confidence / forecast-vol buckets only where edges are configured, holding
period, research-period label, version, exit reason, regime x asset,
regime x strategy), a reconciling P&L waterfall, cost attribution and
gross-vs-net, deterministic bootstrap intervals, trade distribution,
concentration, stability windows, a performance event log, a 15-section
research report, a daily-report section, dashboard data and a bounded-retry
Base44 payload/sync. Research-period labels (DISCOVERY / TRAINING /
VALIDATION / OUT_OF_SAMPLE / PROSPECTIVE_PAPER) come only from explicit
configuration and are never blended; observed paper performance is kept
apart from historical backtest and out-of-sample results.

**Bugs found by the reconciliation audit and fixed at their source (Phase 4-6
code):** (A) entry fees never entered realized P&L, so
`equity - initial` exceeded `realized + unrealized` by the entry fees
(464.75 vs 477.25 in the reproducing experiment); (B) a short entry's cash
flow added fees instead of subtracting them. Regression tests:
`tests/test_intraday_accounting_reconciliation.py`. **Effect on prior
results: none** — APEX-V1 and every research result use different code
paths, and the simulated intraday engine has never run prospectively (no
intraday P&L was ever reported).

**Latent issue noted but deliberately not changed:**
`apex.research.metrics.sharpe_ratio` returns an absurdly large value
(6.9e16) for near-constant returns because float-noise standard deviation
is not exactly 0. Only degenerate constant-return series are affected; the
performance layer guards against it. The validated research module was left
untouched.

**Decision for the user (unchanged from Phase 6):** the new Base44 sync posts
only to a dedicated `BASE44_PERFORMANCE_WEBHOOK_URL` and never to V1's real-
account endpoint, so the simulated portfolio cannot be conflated with V1's
real paper account on one dashboard. The receiving Base44 endpoint does not
exist yet and the sync is not wired into any job.

Schema additions (all additive; `append_dedup` now also survives adding
columns to an existing CSV): TradeLedger / ClosedTrades option and direction
fields, portfolio-state `market_timestamp`, a new position-snapshot table,
`DailySnapshot.performance`. Full details, limitations and validation in
`research/intraday_v1_spec.md` (Phase 7 section).

**No trading strategy, model parameter, threshold, cost assumption,
benchmark choice or OOS boundary was modified.**

## 2026-09-18 — APEX-INTRADAY-V1 Phase 8 delivered: continuous research, experiment registry & controlled model evolution

Built `apex/research_lab/`: a governed research pipeline that can detect drift, queue research, run preregistered
experiments (dataset registry, leakage checks that fail closed, walk-forward with an untouched-OOS lock, bootstrap /
permutation / placebo / cost / concentration tests, preregistered multiple-testing correction), produce structured reports,
run candidates in shadow mode, and pass them through an explicit promotion gate to a hash-chained, immutable active-model
manifest with rollback. The rule it enforces: only a FROZEN_ACTIVE version may affect paper trading, and a version becomes
FROZEN_ACTIVE only through a named-human approval. Nothing adapts the strategy automatically. Existing research history
(multiple-testing, OOS, VEA/XLF/TLT/regime-purity/cost/placebo/concentration work) is referenced by new experiments, never rewritten; the
same Bonferroni method and the same bootstrap/permutation code are reused.

APEX-V1 (frozen) is registered as the first FROZEN_ACTIVE baseline by an explicit `bootstrap_baseline` call; that call has NOT been
made in this repository -- no research root directory exists yet.

Bugs found and fixed in this phase's own code: PSI false alarms on small windows; APEX-V1 was not rollback-able (baseline
artifact unverifiable); malformed checkpoint raised KeyError; a comment I added swallowed two keys of the Phase 7 payload (caught in diff
review). No defect in committed Phase 1-7 logic was found. Remaining limitations and validation: see `research/intraday_v1_spec.md`
(Phase 8 section) and `research/model_governance_spec.md`.

**No strategy, model, threshold, cost assumption, universe or risk limit was modified.**

## 2026-09-18 — APEX-INTRADAY-V1 Phase 9 delivered: system integration, governance hardening & operational readiness

Built `apex/ops/`, the layer that turns the Phase 1-8 components into one operable, restart-safe, auditable paper system. APEX-V1 is now
explicitly registered as the FROZEN_ACTIVE baseline (`register-baseline`) and the paper engine refuses to run without a verified active manifest;
there is no "latest model" fallback. Paper sessions persist a lifecycle, a write-ahead journal and content-hashed snapshots, and recover by
validate -> reconcile -> resume with deterministic ids so a crash at any durable boundary converges to exactly the uninterrupted result
(fault-injected at seven points, and over an 8-day run with a crash every day). Research runs in its own restart-safe worker with checkpoint
recovery; nothing in research can reach the paper engine, and a model becomes active only through a named-human approval recorded in a hash-linked
audit trail (documented as audit, not authentication). Base44 reporting is split into four non-mixable categories and can never block local
operation. Operator docs: `research/apex_operations.md`.

Bugs found and fixed: **a committed Phase 3-6 defect** -- after a full exit a ticker's signal state stayed `CLOSED` forever, so every ticker could
complete only one round trip per engine lifetime; fixed by re-arming `CLOSED -> FLAT` after exits (behavior-affecting, flagged in the spec for
review). Also uuid4 ids (non-idempotent replay), and several defects in this phase's own code (see the spec's Phase 9 section).

**No trading strategy, model, threshold, cost assumption, universe, regime definition or risk limit was modified.**

## 2026-09-19 — APEX-INTRADAY-V1 Phase 10 delivered: continuous paper operation, full-system validation & release readiness

Built the missing loop and proved the platform works as one system. `apex-paper run` validates twelve startup checks, recovers or starts a session, runs a validated market feed
through the frozen V1 rule (signals produced from the ACTIVE artifact) and the paper engine, and performs a full daily close (exits, final mark, reconciliation of orders / fills /
positions / reservations / cash / equity, performance, attribution, report, evidence package, Base44 sync) -- and a session that does not reconcile is left HALTED, never CLOSED. A
deterministic synthetic market (labeled SIMULATED, never fitted) drives 30+ session soaks with regime changes, entries, exits, risk blocks, cost drag, provider outages, mid-session
process deaths, research triggers and shadow observations; crash injection at twelve points recovers to the exact uninterrupted result; V1 -> V2 -> rollback keeps every trade's
originating version; research / shadow / drift / reporting are shown not to change ACTIVE_PAPER byte for byte. A release candidate is a hashed, immutable manifest gated on every
critical check -- a green test suite alone is not enough.

The multi-asset run exposed real defects in committed code, all fixed and regression-tested: buys reserved no slippage / fees (negative cash), "daily" loss was cumulative, options were
marked at the ETF price, recovery re-ran the last cycle, a torn JSONL tail corrupted the next append, audit appends were O(n), and a sink error leaked an endpoint into the sync queue.
Details in `research/intraday_v1_spec.md` (Phase 10 section). OPTIONS_RESEARCH is UNAVAILABLE (no historical option chains exist); it fails with an explicit code instead of running the
ETF pipeline.

**No strategy, model, threshold, cost assumption, universe, regime definition or portfolio limit was tuned.**

## 2026-09-19 — APEX-INTRADAY-V1 Phase 11 built: prospective paper deployment & evidence collection machinery

Added everything needed to collect PROSPECTIVE_PAPER evidence honestly: a recorded, hash-verified deployment home; a 12-item preflight; frozen APEX-V1 baseline registration with approval
metadata; session provenance (release, commit, manifest, configuration); a prospective guard that refuses a simulated or replayed feed, a past or future date, a moved commit, an open critical
incident or broken continuity; hashed read-only evidence packages in `evidence/YYYY/MM/...`; prospective trade, performance, SPY-benchmark, data-quality and reliability ledgers; a hash-chained
incident log with nine operational alert kinds; explicit halt behavior; correction records; multi-day continuity validation; a research boundary (OOS lock, static audit, formal sample lock at five
sessions); drift monitoring against a frozen reference that can only queue research; milestone, weekly and monthly reports; and soak monitoring.

The multi-day soak exposed two defects in this phase's own code (per-session validation compared against a later session's snapshot and crashed on an empty store), both fixed and covered by tests.
Rehearsing one session on the real bars of the last completed trading day exposed a defect in committed Phase 10 code: the validated feed rejected every poll of a provider that answers a lookback window
(all older bars looked OUT_OF_ORDER), which would have starved most live cycles of data. Fixed, regression-tested (the tests fail on the old code), and the release candidate rebuilt on the fixed commit.
The date of this entry is a Saturday: no real prospective session has run. The machinery was validated on the labeled synthetic market; that is validation of the collection system, not evidence
about the strategy. See the Phase 11 section of `research/intraday_v1_spec.md`.

**No strategy, model, threshold, cost assumption, universe, regime definition or portfolio limit was tuned.**

Update 2026-09-24: the first real session started on `apex-rc-5` and every bar was rejected as TIME_INTEGRITY (delivery stamped after the scheduled cycle instant) -- the replay rehearsal had masked it by
stamping receipts at the cycle instant. Fixed with an explicit receive tolerance and regression tests; the session was stopped with no decisions made, its home archived, and the deployment redone on a new release.
