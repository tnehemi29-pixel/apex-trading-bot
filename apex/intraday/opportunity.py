"""Multi-asset opportunity ranking and candidate lifecycle (Phase 3, spec
sections 12-15, 18). Ranks and tracks candidates using only already-
existing model outputs (signal, confidence) -- this module does not fit or
compute a new predictive score (spec section 13: "do not create a new
machine-learning ranking model").
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Callable

import pandas as pd

from apex.intraday.position_state_machine import PositionState
from apex.intraday.signal_state import SignalState


class OpportunityStatus(str, Enum):
    DETECTED = "DETECTED"
    VALIDATING = "VALIDATING"
    APPROVED = "APPROVED"
    REJECTED = "REJECTED"
    EXPIRED = "EXPIRED"
    EXECUTED = "EXECUTED"
    CLOSED = "CLOSED"


_TERMINAL_STATUSES = {OpportunityStatus.REJECTED, OpportunityStatus.EXPIRED, OpportunityStatus.CLOSED}

# REJECTED/EXPIRED are reachable from any non-terminal, still-active stage
# (a candidate can be rejected the moment it's detected, not only after an
# explicit validation step) -- not a strictly linear DETECTED->...->CLOSED
# sequence.
_VALID_STATUS_TRANSITIONS: dict[OpportunityStatus, set[OpportunityStatus]] = {
    OpportunityStatus.DETECTED: {OpportunityStatus.VALIDATING, OpportunityStatus.REJECTED, OpportunityStatus.EXPIRED},
    OpportunityStatus.VALIDATING: {OpportunityStatus.APPROVED, OpportunityStatus.REJECTED, OpportunityStatus.EXPIRED},
    OpportunityStatus.APPROVED: {OpportunityStatus.EXECUTED, OpportunityStatus.REJECTED, OpportunityStatus.EXPIRED},
    OpportunityStatus.EXECUTED: {OpportunityStatus.CLOSED},
    OpportunityStatus.REJECTED: set(),
    OpportunityStatus.EXPIRED: set(),
    OpportunityStatus.CLOSED: set(),
}


class RejectionReason(str, Enum):
    WEAK_SIGNAL = "WEAK_SIGNAL"
    LOW_CONFIDENCE = "LOW_CONFIDENCE"
    RISK_LIMIT = "RISK_LIMIT"
    DUPLICATE = "DUPLICATE"
    INSUFFICIENT_LIQUIDITY = "INSUFFICIENT_LIQUIDITY"
    STALE_DATA = "STALE_DATA"
    PORTFOLIO_LIMIT = "PORTFOLIO_LIMIT"
    NO_CHANGE = "NO_CHANGE"
    OTHER = "OTHER"
    # Added for Phase 4 (apex.intraday.entry_engine) -- section 23's
    # no-trade-record reason list needs these in addition to the above.
    INSUFFICIENT_CAPITAL = "INSUFFICIENT_CAPITAL"
    SIGNAL_REVERSAL = "SIGNAL_REVERSAL"
    MARKET_CLOSED = "MARKET_CLOSED"


class InvalidOpportunityTransitionError(ValueError):
    pass


@dataclass
class OpportunityCandidate:
    candidate_id: str
    ticker: str
    created_at: pd.Timestamp
    signal: float
    confidence: float
    regime: str | None
    expected_return: float | None
    risk: float | None
    current_position: PositionState
    portfolio_weight: float | None
    liquidity_state: str | None
    status: OpportunityStatus
    fingerprint: str
    expires_at: pd.Timestamp | None = None
    rejection_reason: RejectionReason | None = None
    # Added for Phase 4 (apex.intraday.entry_engine): "ETF" (default) or
    # "OPTION". option_symbol pins a specific contract for contract-
    # stability enforcement (spec section 21) -- entry_engine refuses to
    # silently substitute a different contract for the one a candidate
    # referenced.
    asset_class: str = "ETF"
    option_symbol: str | None = None


def transition_opportunity(candidate: OpportunityCandidate, new_status: OpportunityStatus) -> None:
    if new_status == candidate.status:
        return
    allowed = _VALID_STATUS_TRANSITIONS.get(candidate.status, set())
    if new_status not in allowed:
        raise InvalidOpportunityTransitionError(
            f"{candidate.status.value} -> {new_status.value} is not a valid opportunity-lifecycle transition"
        )
    candidate.status = new_status


def default_rank_score(candidate: OpportunityCandidate) -> float:
    """A transparent, non-learned combination of two already-existing
    model outputs (signal magnitude * confidence) -- not a new predictive
    model. Additional dimensions the spec mentions (risk-adjusted return,
    liquidity, portfolio impact) participate once Phase 8's risk/portfolio
    engine actually produces them; until then they don't fake a value.
    """
    return abs(candidate.signal) * candidate.confidence


def rank_candidates(
    candidates: list[OpportunityCandidate], score_fn: Callable[[OpportunityCandidate], float] = default_rank_score,
) -> list[OpportunityCandidate]:
    return sorted(candidates, key=lambda c: (-score_fn(c), c.ticker))


@dataclass(frozen=True)
class SignalTrace:
    """Spec section 18: everything needed to reconstruct "what did APEX
    know when it made this decision" for one eventual paper trade.
    """
    signal_id: str
    signal_timestamp: pd.Timestamp
    model_version: str
    strategy_version: str
    regime: str | None
    signal_value: float
    confidence: float
    position_state: PositionState
    risk_state: str | None
    candidate_id: str | None
    trade_id: str | None = None


def build_trace(
    state: SignalState, candidate: OpportunityCandidate | None = None,
    risk_state: str | None = None, trade_id: str | None = None,
) -> SignalTrace:
    return SignalTrace(
        signal_id=state.fingerprint,
        signal_timestamp=state.evaluation_timestamp,
        model_version=state.model_version,
        strategy_version=state.strategy_version,
        regime=state.current_regime,
        signal_value=state.current_signal,
        confidence=state.current_confidence,
        position_state=state.position_state,
        risk_state=risk_state,
        candidate_id=candidate.candidate_id if candidate else None,
        trade_id=trade_id,
    )


@dataclass(frozen=True)
class OpportunityConfig:
    # Infrastructure default (spec section 15/29) -- not validated against
    # historical performance; independent research required before this
    # value is trusted to be the "right" TTL rather than merely a safe one.
    ttl_seconds: int = 900  # 15 minutes


class OpportunityEngine:
    """Tracks OpportunityCandidate lifecycle across the universe. Does not
    decide eligibility itself -- apex.intraday.strategy_gate /
    apex.intraday.signal_state.SignalStateEngine already made that call
    before a candidate reaches here. This class ranks, expires, and records
    rejection reasons for candidates that already exist.
    """

    def __init__(self, config: OpportunityConfig | None = None) -> None:
        self.config = config or OpportunityConfig()
        self._candidates: dict[str, OpportunityCandidate] = {}
        self._next_id = 0

    def _new_candidate_id(self, ticker: str, timestamp: pd.Timestamp) -> str:
        self._next_id += 1
        return f"APEX-CANDIDATE-{timestamp.strftime('%Y%m%d%H%M%S')}-{ticker}-{self._next_id}"

    def detect(self, state: SignalState) -> OpportunityCandidate:
        candidate_id = self._new_candidate_id(state.ticker, state.evaluation_timestamp)
        candidate = OpportunityCandidate(
            candidate_id=candidate_id,
            ticker=state.ticker,
            created_at=state.evaluation_timestamp,
            signal=state.current_signal,
            confidence=state.current_confidence,
            regime=state.current_regime,
            expected_return=state.current_signal,
            risk=None,
            current_position=state.position_state,
            portfolio_weight=None,
            liquidity_state=None,
            status=OpportunityStatus.DETECTED,
            fingerprint=state.fingerprint,
            expires_at=state.evaluation_timestamp + pd.Timedelta(seconds=self.config.ttl_seconds),
        )
        self._candidates[candidate_id] = candidate
        return candidate

    def reject(self, candidate: OpportunityCandidate, reason: RejectionReason) -> None:
        transition_opportunity(candidate, OpportunityStatus.REJECTED)
        candidate.rejection_reason = reason

    def approve(self, candidate: OpportunityCandidate) -> None:
        if candidate.status == OpportunityStatus.DETECTED:
            transition_opportunity(candidate, OpportunityStatus.VALIDATING)
        transition_opportunity(candidate, OpportunityStatus.APPROVED)

    def execute(self, candidate: OpportunityCandidate) -> None:
        transition_opportunity(candidate, OpportunityStatus.EXECUTED)

    def close(self, candidate: OpportunityCandidate) -> None:
        transition_opportunity(candidate, OpportunityStatus.CLOSED)

    def sweep_expired(self, now: pd.Timestamp) -> list[OpportunityCandidate]:
        """Spec section 15: expires any non-terminal candidate whose TTL
        has passed. Must be called periodically by the caller -- there is
        no internal clock/background thread here, matching this
        codebase's existing pattern of externally-driven, injectable
        timekeeping (apex.intraday.scheduler.IntradayScheduler.tick()).
        """
        expired = []
        for candidate in self._candidates.values():
            if candidate.status in _TERMINAL_STATUSES:
                continue
            if candidate.expires_at is not None and now >= candidate.expires_at:
                transition_opportunity(candidate, OpportunityStatus.EXPIRED)
                expired.append(candidate)
        return expired

    def rank_active(self, score_fn: Callable[[OpportunityCandidate], float] = default_rank_score) -> list[OpportunityCandidate]:
        active = [c for c in self._candidates.values() if c.status not in _TERMINAL_STATUSES]
        return rank_candidates(active, score_fn=score_fn)

    def get(self, candidate_id: str) -> OpportunityCandidate | None:
        return self._candidates.get(candidate_id)
