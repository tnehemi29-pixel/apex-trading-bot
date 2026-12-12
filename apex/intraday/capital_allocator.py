"""Phase 6: deterministic capital allocation across simultaneous
candidates (spec sections 7-8).

Ranks candidates using `apex.intraday.opportunity.rank_candidates` --
Phase 3's existing, non-learned `abs(signal) * confidence` score -- not a
new predictive ranking model (spec section 8 explicitly prohibits one).
Processes the ranked list in order, running each through
`apex.intraday.risk_engine.RiskEngine.evaluate_entry()` against a
PROJECTED portfolio view that accounts for every candidate already
approved earlier in the same batch -- this is what makes "two
simultaneous signals competing for the same capital" resolve
deterministically (whichever ranks higher gets first claim) instead of
both naively seeing the same starting cash.

This is a provisional, in-memory projection only -- it never calls
`apex.intraday.capital.PaperPortfolioLedger.reserve()` itself. The real
capital reservation still happens inside `apex.intraday.entry_engine.
EntryEngine.evaluate()` when the caller (apex.intraday.portfolio_engine)
actually submits each approved candidate; that real, atomic reservation
is authoritative and re-checks everything independently (e.g. if a price
moved between allocation-time projection and actual execution) -- this
allocator's job is only to decide ranking and provisional approval before
that point.
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass, field
from typing import Callable

from apex.intraday.opportunity import OpportunityCandidate, default_rank_score, rank_candidates
from apex.intraday.portfolio_state import PortfolioState
from apex.intraday.position_risk import LiquidityStatus, PositionRisk, PositionRiskStatus
from apex.intraday.risk_engine import ReasonCode, RiskEngine
from apex.intraday.signal_state import SignalState


@dataclass(frozen=True)
class AllocationRequest:
    candidate: OpportunityCandidate
    signal_state: SignalState
    asset_class: str
    direction: str
    requested_notional: float
    data_age_seconds: float | None = None
    bar_valid: bool = True
    quote_spread_fraction: float | None = None
    option_open_interest: float | None = None


@dataclass(frozen=True)
class AllocationDecision:
    candidate_id: str
    ticker: str
    approved: bool
    requested_value: float
    approved_value: float
    rejected_value: float
    reason_codes: list[ReasonCode] = field(default_factory=list)
    projected_cash: float = 0.0
    projected_exposure: float = 0.0


def _provisional_position(req: AllocationRequest) -> PositionRisk:
    """A placeholder PositionRisk representing "this candidate was already
    approved earlier in this batch" -- exists only so later candidates'
    position-count/options-count checks see it, never persisted or
    returned to any caller outside this module.
    """
    return PositionRisk(
        symbol=req.candidate.ticker, asset_class=req.asset_class, quantity=0.0, entry_price=0.0, current_price=0.0,
        market_value=req.requested_notional, cost_basis=req.requested_notional, unrealized_pnl=0.0,
        unrealized_pnl_pct=None, realized_pnl=0.0, portfolio_weight=None, direction=req.direction, days_held=0.0,
        liquidity_status=LiquidityStatus.UNKNOWN, risk_status=PositionRiskStatus.UNKNOWN,
    )


class CapitalAllocator:
    def __init__(self, risk_engine: RiskEngine) -> None:
        self.risk_engine = risk_engine

    def allocate(
        self,
        requests: list[AllocationRequest],
        portfolio_state: PortfolioState,
        open_positions: list[PositionRisk],
        score_fn: Callable[[OpportunityCandidate], float] = default_rank_score,
    ) -> list[AllocationDecision]:
        if not requests:
            return []

        by_id = {r.candidate.candidate_id: r for r in requests}
        ranked = rank_candidates([r.candidate for r in requests], score_fn=score_fn)

        decisions: list[AllocationDecision] = []
        projected_cash = portfolio_state.available_cash
        projected_exposure = portfolio_state.gross_exposure
        working_positions = list(open_positions)

        for candidate in ranked:
            req = by_id[candidate.candidate_id]
            working_state = dataclasses.replace(
                portfolio_state, available_cash=projected_cash, gross_exposure=projected_exposure,
            )
            risk_decision = self.risk_engine.evaluate_entry(
                req.candidate.ticker, req.asset_class, req.direction, req.requested_notional,
                working_state, working_positions, req.data_age_seconds, req.bar_valid,
                req.quote_spread_fraction, req.option_open_interest,
            )

            if risk_decision.approved:
                approved_value = req.requested_notional
                projected_cash -= approved_value
                projected_exposure += approved_value
                working_positions = [*working_positions, _provisional_position(req)]
            else:
                approved_value = 0.0

            decisions.append(AllocationDecision(
                candidate_id=req.candidate.candidate_id, ticker=req.candidate.ticker, approved=risk_decision.approved,
                requested_value=req.requested_notional, approved_value=approved_value,
                rejected_value=req.requested_notional - approved_value, reason_codes=risk_decision.reason_codes,
                projected_cash=projected_cash, projected_exposure=projected_exposure,
            ))

        return decisions
