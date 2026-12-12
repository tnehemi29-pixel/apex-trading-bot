"""Signal state tracking (Phase 3, spec sections 1-2, 7-11, 19, 24-25).

`SignalStateEngine.process()` is the single entry point: given one new
`SignalObservation`, it classifies the change, enforces idempotency via a
deterministic fingerprint, applies debouncing, checks entry/exit
eligibility through `apex.intraday.strategy_gate` (APEX-V1's own existing
rule, not a new one), advances `apex.intraday.position_state_machine`, and
returns the updated state plus whatever events actually occurred. It does
not fetch data, compute a signal, size a position, or trade -- an upstream
caller (not yet built; Phase 3 is state management only) supplies each
`SignalObservation` from wherever the actual signal is computed.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from enum import Enum

import pandas as pd

from apex.intraday.position_state_machine import PositionState, is_open_position, transition
from apex.intraday.signal_events import SignalEvent, SignalEventType, generate_event_id
from apex.intraday.strategy_gate import evaluate_strategy_eligibility


class SignalKind(str, Enum):
    """Spec section 20: daily and intraday signals are tracked separately
    and never overwrite one another -- a SignalStateEngine instance tracks
    one kind; comparing "daily vs. intraday vs. combined" means running two
    instances side by side (or querying both from apex.intraday.
    signal_store), not merging them into one state.
    """
    DAILY_SIGNAL = "DAILY_SIGNAL"
    INTRADAY_SIGNAL = "INTRADAY_SIGNAL"


@dataclass(frozen=True)
class SignalObservation:
    """One new signal reading for one ticker. `signal` is the model's
    expected-return output (same scale as
    apex.execution.signal_to_order.ExecutionDecision.expected_return);
    `forecast_vol` is required because apex.intraday.strategy_gate needs it
    to reproduce APEX-V1's own sizing decision.
    """
    ticker: str
    market_timestamp: pd.Timestamp
    evaluation_timestamp: pd.Timestamp
    signal: float
    confidence: float
    forecast_vol: float
    regime: str | None
    model_version: str
    strategy_version: str
    signal_kind: SignalKind = SignalKind.INTRADAY_SIGNAL
    received_timestamp: pd.Timestamp | None = None  # Phase 10: when APEX received the underlying data (market <= received <= evaluation)


@dataclass(frozen=True)
class EntryContext:
    """Checks Phase 3 does not itself implement, injected by the caller:
    portfolio-level exposure limits (Phase 8's risk/portfolio engine),
    liquidity (Phase 2's quote data, not yet wired through by any phase),
    and duplicate-candidate detection at the opportunity level (apex.
    intraday.opportunity). Defaults are permissive so signal-state logic
    can be tested and exercised on its own; a real caller in a later phase
    supplies the real verdicts.
    """
    portfolio_allows_entry: bool = True
    liquidity_ok: bool = True
    is_duplicate: bool = False


@dataclass
class SignalState:
    ticker: str
    evaluation_timestamp: pd.Timestamp
    data_timestamp: pd.Timestamp
    previous_signal: float | None
    current_signal: float
    signal_change: float | None
    previous_confidence: float | None
    current_confidence: float
    confidence_change: float | None
    previous_forecast_vol: float | None
    current_forecast_vol: float
    previous_regime: str | None
    current_regime: str | None
    regime_changed: bool
    position_state: PositionState
    last_action: str | None
    last_action_timestamp: pd.Timestamp | None
    signal_version: int
    signal_kind: SignalKind
    model_version: str
    strategy_version: str
    fingerprint: str


class EvaluationStatus(str, Enum):
    """Spec section 25 -- the per-cycle internal status meant to feed a
    future dashboard (Phase 9 builds the dashboard itself; Phase 3 only
    produces this value).
    """
    HEALTHY = "HEALTHY"
    NO_SIGNAL = "NO_SIGNAL"
    CANDIDATE_FOUND = "CANDIDATE_FOUND"
    POSITION_MONITORED = "POSITION_MONITORED"
    EXIT_CANDIDATE = "EXIT_CANDIDATE"
    RISK_BLOCKED = "RISK_BLOCKED"
    DATA_PROBLEM = "DATA_PROBLEM"
    SYSTEM_ERROR = "SYSTEM_ERROR"


@dataclass
class SignalEvaluationResult:
    state: SignalState | None
    events: list[SignalEvent]
    status: EvaluationStatus
    duplicate: bool = False


@dataclass(frozen=True)
class SignalStateConfig:
    """Infrastructure/operational parameters (spec section 29): these
    control WHEN a state change or candidate is recognized/emitted, never
    WHETHER the underlying strategy considers a position justified (that is
    exclusively apex.intraday.strategy_gate, using APEX-V1's frozen values
    unconditionally, ignoring everything in this class). These defaults are
    deliberately conservative, un-tuned placeholders -- explicitly NOT
    validated against historical performance, and must be independently
    researched before being relied upon for anything beyond keeping
    infrastructure noise down.
    """
    signal_unchanged_threshold: float = 0.05
    confidence_change_threshold: float = 0.05
    debounce_confirmations: int = 2
    fingerprint_bucket_seconds: int = 60
    # Data underlying a signal older than this (evaluation_timestamp minus
    # market_timestamp) is treated as stale for entry/exit purposes, mirroring
    # Phase 2 section 6's "do not generate new trade signals from stale
    # data" at the signal-state layer.
    max_data_age_seconds: int = 900

    # Optional research-only hysteresis (section 10) -- OFF by default and
    # not consulted anywhere in SignalStateEngine.process(); APEX-V1's
    # frozen strategy has no separate entry/exit threshold concept, so
    # activating this in the production path would itself be an
    # unvalidated strategy change. See evaluate_with_hysteresis() below.
    hysteresis_enabled: bool = False
    hysteresis_entry_threshold: float = 0.0
    hysteresis_exit_threshold: float = 0.0


def classify_signal_change(previous_signal: float | None, current_signal: float, threshold: float) -> SignalEventType:
    if previous_signal is None:
        return SignalEventType.SIGNAL_INITIALIZED
    change = current_signal - previous_signal
    if abs(change) < threshold:
        return SignalEventType.SIGNAL_UNCHANGED
    sign_flip = (previous_signal > 0 > current_signal) or (previous_signal < 0 < current_signal)
    if sign_flip:
        return SignalEventType.SIGNAL_REVERSED
    if abs(current_signal) > abs(previous_signal):
        return SignalEventType.SIGNAL_STRENGTHENED
    return SignalEventType.SIGNAL_WEAKENED


def classify_confidence_change(previous_confidence: float | None, current_confidence: float, threshold: float) -> SignalEventType | None:
    if previous_confidence is None:
        return None
    change = current_confidence - previous_confidence
    if change > threshold:
        return SignalEventType.CONFIDENCE_INCREASED
    if change < -threshold:
        return SignalEventType.CONFIDENCE_DECREASED
    return None


def evaluate_with_hysteresis(raw_signal: float, was_active: bool, entry_threshold: float, exit_threshold: float) -> bool:
    """Optional, research-only hysteresis primitive (spec section 10):
    once active, requires the signal to fall below `exit_threshold` (not
    merely below `entry_threshold`) to deactivate, damping oscillation
    around a single boundary. Not wired into SignalStateEngine or
    apex.intraday.strategy_gate -- a standalone utility for research
    configurations only, per the spec's explicit instruction not to
    activate this in the production paper strategy without validation.
    """
    if was_active:
        return raw_signal >= exit_threshold
    return raw_signal >= entry_threshold


def _bucket_timestamp(ts: pd.Timestamp, bucket_seconds: int) -> int:
    epoch_seconds = ts.value // 1_000_000_000
    return (epoch_seconds // bucket_seconds) * bucket_seconds


def compute_signal_fingerprint(obs: SignalObservation, bucket_seconds: int) -> str:
    """Deterministic fingerprint (spec section 8) used to recognize
    duplicate processing of what is, for practical purposes, the same
    market observation -- never uses future information (only fields
    already on `obs`, all of which are known at `obs.evaluation_timestamp`).

    Deliberately does NOT include position_state, even though the spec
    lists it as a possible component: position_state is an OUTPUT of
    processing this very observation (e.g. FLAT -> ENTRY_CANDIDATE), so
    including it would make the fingerprint of a resent, otherwise-
    identical observation come out different from the first time it was
    processed -- the exact case section 7 requires catching ("if an entry
    has already been processed, do not create another identical entry
    merely because the scanner runs again").
    """
    bucket = _bucket_timestamp(obs.evaluation_timestamp, bucket_seconds)
    raw = "|".join([
        obs.ticker, str(bucket), f"{obs.signal:.6f}", str(obs.regime), obs.model_version, obs.strategy_version,
    ])
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]


class SignalStateEngine:
    def __init__(self, config: SignalStateConfig | None = None) -> None:
        self.config = config or SignalStateConfig()
        self._states: dict[str, SignalState] = {}
        self._consecutive_qualifying: dict[str, int] = {}

    def current_state(self, ticker: str) -> SignalState | None:
        return self._states.get(ticker)

    def load_state(self, state: SignalState) -> None:
        """Seeds the in-memory cache directly -- used by restart recovery
        (spec section 23) to restore state from a persisted snapshot
        instead of every ticker starting from None/FLAT after a restart.
        """
        self._states[state.ticker] = state

    def process(self, obs: SignalObservation, entry_context: EntryContext = EntryContext()) -> SignalEvaluationResult:
        prior = self._states.get(obs.ticker)
        position_state = prior.position_state if prior is not None else PositionState.FLAT

        if obs.market_timestamp > obs.evaluation_timestamp:
            event = SignalEvent(
                SignalEventType.LOOKAHEAD_VIOLATION, obs.ticker, obs.market_timestamp, obs.evaluation_timestamp,
                generate_event_id("LOOKAHEAD", obs.ticker, obs.evaluation_timestamp),
                {"reason": "market_timestamp is after evaluation_timestamp"},
            )
            # Fails closed: state is not touched, the observation is
            # rejected outright, not silently clamped or continued with.
            return SignalEvaluationResult(prior, [event], EvaluationStatus.SYSTEM_ERROR)

        fingerprint = compute_signal_fingerprint(obs, self.config.fingerprint_bucket_seconds)
        if prior is not None and prior.fingerprint == fingerprint:
            status = EvaluationStatus.NO_SIGNAL if position_state == PositionState.FLAT else EvaluationStatus.POSITION_MONITORED
            return SignalEvaluationResult(prior, [], status, duplicate=True)

        events: list[SignalEvent] = []

        def _event(event_type: SignalEventType, **data) -> SignalEvent:
            e = SignalEvent(
                event_type, obs.ticker, obs.market_timestamp, obs.evaluation_timestamp,
                generate_event_id(event_type.value, obs.ticker, obs.evaluation_timestamp), data,
            )
            events.append(e)
            return e

        if prior is None:
            change_type = SignalEventType.SIGNAL_INITIALIZED
            signal_change = None
            confidence_change = None
            regime_changed = False
        else:
            signal_change = obs.signal - prior.current_signal
            confidence_change = obs.confidence - prior.current_confidence
            regime_changed = obs.regime != prior.current_regime
            change_type = classify_signal_change(prior.current_signal, obs.signal, self.config.signal_unchanged_threshold)
        _event(change_type)

        if regime_changed:
            _event(SignalEventType.REGIME_CHANGED, previous_regime=prior.current_regime, current_regime=obs.regime)

        if prior is not None:
            conf_event_type = classify_confidence_change(prior.current_confidence, obs.confidence, self.config.confidence_change_threshold)
            if conf_event_type is not None:
                _event(conf_event_type)

        # Data freshness (mirrors Phase 2 section 6's "do not generate new
        # trade signals from stale data" at this layer): stale data can
        # never produce an entry/exit candidate, regardless of what the
        # strategy gate would otherwise say.
        data_age_seconds = (obs.evaluation_timestamp - obs.market_timestamp).total_seconds()
        is_stale = data_age_seconds > self.config.max_data_age_seconds
        if is_stale:
            _event(SignalEventType.DATA_STALE, age_seconds=data_age_seconds)

        # Debounce (section 9): infrastructure-level filtering only -- see
        # SignalStateConfig's docstring and spec section 29. Requires
        # `debounce_confirmations` consecutive qualifying observations
        # before promoting FLAT -> ENTRY_CANDIDATE, so noise flickering
        # above/below the (already-validated) strategy threshold doesn't
        # spawn a candidate on every flicker.
        eligible_now = (not is_stale) and evaluate_strategy_eligibility(obs.regime, obs.signal, obs.confidence, obs.forecast_vol)
        streak = self._consecutive_qualifying.get(obs.ticker, 0)
        streak = streak + 1 if eligible_now else 0
        self._consecutive_qualifying[obs.ticker] = streak
        debounced_eligible = eligible_now and streak >= self.config.debounce_confirmations

        new_position_state = position_state
        if position_state == PositionState.FLAT:
            if not debounced_eligible:
                _event(SignalEventType.NO_ACTION)
            elif not entry_context.portfolio_allows_entry:
                _event(SignalEventType.RISK_BLOCKED)
            elif entry_context.is_duplicate or not entry_context.liquidity_ok:
                _event(SignalEventType.NO_ACTION, blocked_by="duplicate" if entry_context.is_duplicate else "liquidity")
            else:
                new_position_state = transition(position_state, PositionState.ENTRY_CANDIDATE)
                _event(SignalEventType.ENTRY_CANDIDATE)
        elif is_open_position(position_state):
            # The only validated exit trigger APEX-V1 actually has: the
            # same eligibility computation that gates entries no longer
            # holds (V1 has no separate stop/target/holding-period rule --
            # see apex.intraday.strategy_gate's docstring). Section 11: a
            # regime change alone does not automatically mean exit; it is
            # this same eligibility recheck, not the regime-changed flag by
            # itself, that decides.
            if not eligible_now:
                new_position_state = transition(position_state, PositionState.EXIT_CANDIDATE)
                reason = "SIGNAL_REVERSAL" if change_type == SignalEventType.SIGNAL_REVERSED else "REGIME_CHANGE"
                _event(SignalEventType.EXIT_CANDIDATE, reason=reason)
            else:
                _event(SignalEventType.NO_ACTION)
        else:
            # ENTRY_CANDIDATE / PENDING_PAPER_ENTRY / EXIT_CANDIDATE /
            # PENDING_PAPER_EXIT / CLOSED / ERROR: Phase 3 does not itself
            # advance these further (paper execution is Phase 6); it only
            # continues to report signal state while they're in flight.
            _event(SignalEventType.NO_ACTION)

        new_state = SignalState(
            ticker=obs.ticker,
            evaluation_timestamp=obs.evaluation_timestamp,
            data_timestamp=obs.market_timestamp,
            previous_signal=prior.current_signal if prior else None,
            current_signal=obs.signal,
            signal_change=signal_change,
            previous_confidence=prior.current_confidence if prior else None,
            current_confidence=obs.confidence,
            confidence_change=confidence_change,
            previous_forecast_vol=prior.current_forecast_vol if prior else None,
            current_forecast_vol=obs.forecast_vol,
            previous_regime=prior.current_regime if prior else None,
            current_regime=obs.regime,
            regime_changed=regime_changed,
            position_state=new_position_state,
            last_action=events[-1].event_type.value,
            last_action_timestamp=obs.evaluation_timestamp,
            signal_version=(prior.signal_version + 1) if prior else 1,
            signal_kind=obs.signal_kind,
            model_version=obs.model_version,
            strategy_version=obs.strategy_version,
            fingerprint=fingerprint,
        )
        self._states[obs.ticker] = new_state

        status = derive_evaluation_status({e.event_type for e in events}, new_position_state)
        return SignalEvaluationResult(new_state, events, status)

    def reconcile(self, persisted_states: dict[str, SignalState]) -> list[str]:
        """Spec section 24: compares the in-memory cache against a
        persisted view (e.g. reloaded from apex.intraday.signal_store) and
        returns the tickers whose fingerprint disagrees. Callers should
        treat any returned ticker as STATE_MISMATCH and hold off on new
        entries for it until resolved -- this method only detects the
        mismatch; deciding which copy is authoritative requires the
        portfolio/paper-account state Phase 3 does not own (Phase 6/8).
        """
        mismatched = []
        for ticker, cached in self._states.items():
            persisted = persisted_states.get(ticker)
            if persisted is None or persisted.fingerprint != cached.fingerprint:
                mismatched.append(ticker)
        return mismatched


def derive_evaluation_status(event_types: set[SignalEventType], position_state: PositionState) -> EvaluationStatus:
    if SignalEventType.LOOKAHEAD_VIOLATION in event_types or SignalEventType.STATE_MISMATCH in event_types:
        return EvaluationStatus.SYSTEM_ERROR
    if SignalEventType.DATA_STALE in event_types or SignalEventType.MODEL_UNAVAILABLE in event_types:
        return EvaluationStatus.DATA_PROBLEM
    if SignalEventType.RISK_BLOCKED in event_types:
        return EvaluationStatus.RISK_BLOCKED
    if SignalEventType.EXIT_CANDIDATE in event_types:
        return EvaluationStatus.EXIT_CANDIDATE
    if SignalEventType.ENTRY_CANDIDATE in event_types:
        return EvaluationStatus.CANDIDATE_FOUND
    if is_open_position(position_state):
        return EvaluationStatus.POSITION_MONITORED
    if position_state == PositionState.FLAT:
        return EvaluationStatus.NO_SIGNAL
    return EvaluationStatus.HEALTHY
