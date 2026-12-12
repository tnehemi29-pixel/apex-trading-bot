# APEX Version History

Append-only. Never overwrite a prior version's entry.

## APEX-V1

- **Date:** 2026-08-10
- **Change:** Initial frozen prospective version. Momentum + mean-reversion
  ensemble, Bull/Low-Vol regime gate (uniform across the universe, not
  per-ticker optimized), volatility-targeted sizing (5% target, 0.5x
  leverage), 5bps cost, 8-ticker universe (VEA, XLF, SPY, IWM, TLT, IEF, SHY,
  AGG), daily cadence.
- **Reason:** Transition from retrospective research (multiple pre-registered
  historical validation experiments, see `research/research_log.md`) to
  genuinely prospective paper trading, per the request that initiated this
  phase.
- **Evidence supporting this version at freeze time:** VEA and XLF —
  PARTIAL REPLICATION (real signal, real weaknesses: cost sensitivity,
  quarter concentration). SPY and IWM — untested in the most recent
  reassessment (data exhaustion, not failure). TLT — REGIME-DEPENDENT (not
  structural break; real but non-obvious rate-environment sensitivity).
  IEF/SHY/AGG — no prior dedicated validation, included as new prospective
  evidence. Regime purity as a cross-asset explanatory variable —
  INCONCLUSIVE, not incorporated into the signal.
- **Validation status:** Not validated as a unified 8-ticker portfolio
  strategy — each instrument's individual regime/signal relationship carries
  its own, different level of prior evidence (see above). V1 exists
  specifically to gather uniform, unbiased prospective evidence across the
  whole universe under one frozen rule.
- **Spec:** `research/prospective_v1_spec.md`
- **Anchor commit:** `c75d151bc048367656c0fa64ac0587d695bd5cc4` (parent;
  this version's own first commit follows immediately after).
