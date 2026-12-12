"""Phase 18 -- the shadow ADAPTIVE portfolio: ACTIVE vs CANDIDATE compared on identical timestamps, costs and
market data, never mixed into the active engine's own accounting (sections 28-33).

Reuses Phase 8's own accounting untouched: `apex.research_lab.shadow.ShadowPortfolio.step` (the exact turnover-cost
formula) for BOTH sides, `apex.research_lab.shadow.ShadowRecord`/`ShadowStore` for BOTH sides' storage, and
`apex.research_lab.shadow.shadow_performance` VERBATIM to compute metrics for either side -- there is no second
metrics implementation. The CANDIDATE side is driven through the real, state-gated `ShadowRunner.record_bar`
(unmodified: it still refuses to run unless the candidate's model_version is in `ModelState.SHADOW`, exactly the
same governance gate every other shadow model passes through). The ACTIVE side is not a `ShadowRunner` at all --
there is no "shadow state" for the already-`FROZEN_ACTIVE` strategy to satisfy -- it is a bare `ShadowPortfolio`
replaying the strategy's OWN REALIZED target positions (what it actually did) through the identical accounting
formula, so the two equity curves are computed the same way even though only one side is hypothetical.

`step_pair` steps both portfolios for one (asset, bar) with the SAME close price and the SAME cost_bps, and refuses
to run if the caller supplies different cost assumptions for the two sides -- "identical costs" is checked, not
assumed. `AdaptiveScorecard` presents both sides' metrics SIDE BY SIDE and computes no single blended number: which
metric matters most (return, drawdown, or something else) is a question for the humans in the approval chain, not
a choice this module makes for them.
"""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from apex.research_lab.common import to_plain
from apex.research_lab.shadow import ShadowPortfolio, ShadowRecord, ShadowRunner, ShadowStore, shadow_performance


class ShadowAdaptiveError(ValueError):
    pass


class ActiveShadowMirror:
    """Replays the ACTIVE strategy's OWN realized target positions through Phase 8's unmodified `ShadowPortfolio`
    accounting, stored in the SAME `ShadowStore` as the candidate -- so `shadow_performance` (untouched) computes
    both sides' metrics the exact same way. This mirrors what already happened; it makes no decision of its own:
    `active_target_position` must be the REAL position the active strategy actually took this bar."""

    def __init__(self, active_model_version: str, store: ShadowStore) -> None:
        self.model_version = active_model_version
        self.store = store
        self.portfolio = ShadowPortfolio(active_model_version)

    def step(self, asset: str, timestamp: str, close: float, active_target_position: float, cost_bps: float, regime: str | None = None) -> dict:
        ledger = self.portfolio.step(asset, close, active_target_position, cost_bps)
        rec = ShadowRecord(timestamp=timestamp, asset=asset, shadow_model_version=self.model_version, active_model_version=None, active_signal=None,
                           shadow_signal=active_target_position, active_prediction=None, shadow_prediction=None, regime=regime,
                           hypothetical_trade={"action": "MIRROR_OF_REALIZED_TRADE", "from_position": ledger["prev_position"], "to_position": active_target_position,
                                               "hypothetical": False, "orders_placed": None})
        self.store.append(rec, ledger)
        return ledger


def step_pair(active_mirror: ActiveShadowMirror, candidate_runner: ShadowRunner, asset: str, close: pd.Series, cost_bps: float, active_target_position: float,
             features: pd.DataFrame, regime: str | None = None, active_signal: float | None = None, active_prediction: float | None = None) -> dict:
    """Steps BOTH sides for one bar with the identical close series and cost_bps. Refuses to run if the candidate's
    own arm specifies a different cost assumption -- the two sides must share costs, not merely appear to."""
    if candidate_runner.arm.cost_bps != cost_bps:
        raise ShadowAdaptiveError(f"active cost_bps={cost_bps} does not match candidate arm cost_bps={candidate_runner.arm.cost_bps}; both sides must share costs")
    ts = pd.Timestamp(close.index[-1]).isoformat()
    active_ledger = active_mirror.step(asset, ts, float(close.iloc[-1]), active_target_position, cost_bps, regime)
    candidate_record = candidate_runner.record_bar(asset, features, close, regime, active_signal, active_prediction)
    return {"active": active_ledger, "candidate": to_plain(candidate_record)}


@dataclass(frozen=True)
class AdaptiveScorecard:
    """Two dicts, side by side. Never a difference, a ratio, or any other single blended figure -- deciding which
    metric matters is left to the humans in the approval chain, not computed here."""
    active: dict
    candidate: dict

    def as_dict(self) -> dict:
        return {"active": self.active, "candidate": self.candidate}


def build_scorecard(store: ShadowStore, active_model_version: str, candidate_model_version: str) -> AdaptiveScorecard:
    """Both sides' metrics computed by the SAME function (`apex.research_lab.shadow.shadow_performance`, untouched)."""
    return AdaptiveScorecard(shadow_performance(store, active_model_version), shadow_performance(store, candidate_model_version))
