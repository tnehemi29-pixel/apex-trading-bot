"""Reuses APEX-V1's own existing gating and sizing logic to determine
whether a signal observation would produce a nonzero target position under
the already-validated strategy (Phase 3, spec section 4: "Do not add new
entry logic in Phase 3").

`evaluate_strategy_eligibility` calls the exact same functions
(`apex.regime.labeling`-derived regime string, `apex.portfolio.sizing.
volatility_target_sizing`) with the exact same parameters
`scripts/prospective_daily_job.py` uses in production
(`QUALIFYING_REGIMES = {"Bull / Low Vol"}`,
`SIZING_FN = partial(volatility_target_sizing, target_annual_vol=0.05,
max_leverage=0.5, min_confidence=0.05)`) -- this is not a new rule, it is
the same rule, reproduced at the exact same parameter values.

**Known, deliberate limitation:** those two constants are copied here
verbatim rather than imported from scripts/prospective_daily_job.py,
because that file is APEX-V1's frozen daily job and Phase 3 must not
modify it or add a dependency that could be mistaken for one (per
research/prospective_v1_spec.md's "no retroactive modification" and this
phase's own "do not modify the underlying validated strategy"). If V1's
production configuration is ever deliberately changed (which would itself
require a new pre-registered strategy version, per that same spec), this
module's copies must be updated to match by hand -- they are not
automatically kept in sync. Flagged in research/intraday_v1_spec.md.
"""

from __future__ import annotations

from functools import partial
from typing import Callable

import pandas as pd

from apex.portfolio.sizing import SizingContext, volatility_target_sizing

APEX_V1_QUALIFYING_REGIMES = {"Bull / Low Vol"}
APEX_V1_SIZING_FN: Callable[[SizingContext], float] = partial(
    volatility_target_sizing, target_annual_vol=0.05, max_leverage=0.5, min_confidence=0.05,
)


def evaluate_strategy_eligibility(
    regime: str | None,
    expected_return: float,
    confidence: float,
    forecast_vol: float,
    qualifying_regimes: set[str] = APEX_V1_QUALIFYING_REGIMES,
    sizing_fn: Callable[[SizingContext], float] = APEX_V1_SIZING_FN,
) -> bool:
    """True iff the existing, already-validated strategy would compute a
    nonzero target position for this observation -- i.e. the same
    condition `apex.execution.signal_to_order.run_signal_to_order` uses to
    decide `target_position_frac != 0`, reproduced here rather than
    imported because that function also performs the actual account/order
    lookup and submission, which Phase 3 must not trigger.
    """
    if regime not in qualifying_regimes:
        return False
    if pd.isna(expected_return) or pd.isna(confidence) or pd.isna(forecast_vol):
        return False
    ctx = SizingContext(expected_return=expected_return, confidence=confidence, forecast_vol=forecast_vol)
    target_frac = sizing_fn(ctx)
    if pd.isna(target_frac):
        return False
    return bool(target_frac)
