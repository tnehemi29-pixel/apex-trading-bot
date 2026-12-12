"""Phase 5: continuous paper exit engine (see research/intraday_v1_spec.md).

Validates and executes the EXIT_CANDIDATE position_state Phase 3's
SignalStateEngine.process() already produces -- this engine does not
re-derive "should this position exit" from scratch. Phase 3's process()
already re-checks apex.intraday.strategy_gate.evaluate_strategy_eligibility
against the current signal and transitions an open position
(LONG/SHORT/OPTIONS_POSITION/PARTIALLY_CLOSED, all "open" per
apex.intraday.position_state_machine.is_open_position) to EXIT_CANDIDATE
the moment eligibility is lost -- no debounce, unlike entries (an
intentional Phase-3 asymmetry: exit fast on ineligibility, require
confirmation before entering). ExitEngine's job is everything after that:
freshness/duplicate/data/position-integrity validation, options-specific
checks, simulated execution via the exact same apex.intraday.
execution_model Phase 4 uses, capital/quantity release, realized-P&L
bookkeeping, and position-state advancement back through
apex.intraday.signal_state.SignalStateEngine.load_state() (the same method
Phase 3 built for restart recovery, reused here for its documented
purpose: seeding the tracked state directly).

No new exit rule is introduced. APEX-V1's frozen strategy has exactly one
validated exit trigger (eligibility loss); see apex.intraday.
exit_events.ExitReason's docstring for exactly which reasons this module
can and cannot construct.

A ticker's position_state is a single value at a time (never
simultaneously ENTRY_CANDIDATE and EXIT_CANDIDATE) -- Phase 3's state
model structurally prevents spec section 32's "entry/exit conflict"
scenario by construction; no additional conflict-resolution logic is added
here.
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass, field
from typing import Any

import pandas as pd

from apex.intraday.ids import new_id

from apex.execution.anomaly_check import DAILY_PNL_PCT_THRESHOLD
from apex.intraday.bar import Bar, Quote
from apex.intraday.capital import PaperPortfolioLedger
from apex.intraday.execution_model import ExecutionConfig, simulate_fill
from apex.intraday.exit_events import ExitEvent, ExitEventType, ExitReason
from apex.intraday.options import OptionQuote
from apex.intraday.order import Fill, OrderStatus, PaperOrder, is_terminal_order_status, transition_order
from apex.intraday.position_registry import PositionRecord, PositionRegistry
from apex.intraday.position_state_machine import PositionState, transition
from apex.intraday.signal_events import generate_event_id
from apex.intraday.signal_state import SignalState, SignalStateEngine
from apex.intraday.strategy_gate import evaluate_strategy_eligibility


@dataclass(frozen=True)
class ExitConfig:
    """Infrastructure/operational parameters -- same research-boundary
    discipline as apex.intraday.signal_state.SignalStateConfig and
    apex.intraday.entry_engine.EntryConfig: these bound HOW a
    already-decided exit is validated/executed, never WHETHER one is
    warranted (that decision belongs entirely to Phase 3's
    evaluate_strategy_eligibility re-check).
    """
    validity_window_seconds: int = 300
    stale_data_max_age_seconds: int = 900
    # Mirrors apex.intraday.entry_engine.EntryConfig's identical entry-side
    # floors, applied symmetrically on the way out.
    option_min_dte_days: float = 1.0
    option_min_open_interest: int = 10
    max_spread_fraction: float | None = 0.02
    # Reused verbatim from apex.execution.anomaly_check -- not a new
    # number. Diagnostic only (see ExitEngine._check_position_anomaly).
    portfolio_anomaly_threshold: float = DAILY_PNL_PCT_THRESHOLD
    execution: ExecutionConfig = field(default_factory=ExecutionConfig)


@dataclass(frozen=True)
class ExitAuditRecord:
    """Spec sections 17, 19, 20, 22 -- mirrors
    apex.intraday.entry_engine.EntryAuditRecord's traceability discipline
    for the exit side, extended with realized-P&L and excursion figures.
    """
    position_id: str
    candidate_id: str  # the EXIT's own trigger fingerprint (SignalState.fingerprint), not the entry's
    entry_candidate_id: str  # links back to apex.intraday.entry_engine's EntryAuditRecord.candidate_id
    ticker: str
    asset_class: str
    strategy_version: str
    model_version: str
    timestamp: pd.Timestamp
    market_timestamp: pd.Timestamp
    evaluation_timestamp: pd.Timestamp
    entry_signal: float
    exit_signal: float
    entry_regime: str | None
    exit_regime: str | None
    entry_price: float
    exit_price: float
    quantity_exited: float
    remaining_quantity: float
    spread: float | None
    slippage: float | None
    fees: float | None
    realized_pnl: float
    gross_pnl: float
    return_pct: float | None
    holding_period_seconds: float
    peak_unrealized_pnl: float
    max_favorable_excursion: float
    max_adverse_excursion: float
    exit_reason: str
    execution_model: str
    # Added for Phase 7 (apex.performance): option state at exit, taken
    # from the option quote actually used -- None when not an option or
    # the quote doesn't supply the field (yfinance never supplies Greeks).
    direction: str | None = None
    contract_multiplier: float = 1.0
    dte_at_exit: float | None = None
    iv_at_exit: float | None = None
    delta_at_exit: float | None = None


@dataclass
class ExitEvaluationResult:
    decision: str  # HOLD | EXIT_CANDIDATE | EXIT_EXECUTED | EXIT_PARTIAL | EXIT_REJECTED | EXIT_CANCELLED | EXIT_EXPIRED | EXIT_ERROR | EXIT_DATA_BLOCKED | POSITION_MISMATCH
    events: list[ExitEvent]
    order: PaperOrder | None = None
    audit: ExitAuditRecord | None = None
    reason: ExitReason | None = None


class ExitEngine:
    def __init__(
        self, ledger: PaperPortfolioLedger, position_registry: PositionRegistry,
        config: ExitConfig | None = None, signal_state_engine: SignalStateEngine | None = None,
    ) -> None:
        self.ledger = ledger
        self.position_registry = position_registry
        self.config = config or ExitConfig()
        self.signal_state_engine = signal_state_engine
        self._processed_exit_fingerprints: set[str] = set()
        self._pending_exit_order_by_ticker: dict[str, PaperOrder] = {}
        self._order_counter = 0

    def _new_order_id(self, ticker: str, now: pd.Timestamp) -> str:
        self._order_counter += 1
        return f"APEX-EXIT-{now.strftime('%Y%m%d%H%M%S')}-{ticker}-{self._order_counter}"

    def recover_order(self, order: PaperOrder) -> None:
        """Restart recovery (spec section 27), mirroring
        apex.intraday.entry_engine.EntryEngine.recover_order.
        """
        self._processed_exit_fingerprints.add(order.candidate_id)
        if not is_terminal_order_status(order.status):
            self._pending_exit_order_by_ticker[order.ticker] = order

    def evaluate(
        self,
        ticker: str,
        current_signal_state: SignalState,
        now: pd.Timestamp,
        bar: Bar | None = None,
        quote: Quote | None = None,
        option_quote: OptionQuote | None = None,
        market_open: bool = True,
    ) -> ExitEvaluationResult:
        events: list[ExitEvent] = []

        def _emit(event_type: ExitEventType, reason: str, position_id: str = "", **data: Any) -> None:
            events.append(ExitEvent(
                event_type, ticker, position_id, now, generate_event_id(event_type.value, ticker, now),
                current_signal_state.strategy_version, current_signal_state.model_version, reason, data,
            ))

        # Priority 2: position integrity.
        position = self.position_registry.get(ticker)
        ledger_qty = self.ledger.position_qty(ticker)
        if position is None or ledger_qty == 0:
            return ExitEvaluationResult("HOLD", events)  # nothing open -- no event noise for a no-op (section 18)

        if abs(abs(position.quantity) - abs(ledger_qty)) > 1e-6:
            _emit(ExitEventType.EXIT_REJECTED, ExitReason.POSITION_MISMATCH.value, position.position_id,
                  registry_qty=position.quantity, ledger_qty=ledger_qty)
            return ExitEvaluationResult("POSITION_MISMATCH", events, reason=ExitReason.POSITION_MISMATCH)

        if not market_open:
            return ExitEvaluationResult("HOLD", events)

        if current_signal_state.position_state != PositionState.EXIT_CANDIDATE:
            # Still open and still justified per Phase 3's own re-check --
            # keep excursion tracking current every cycle (needed for
            # section 19's analytics even on a HOLD cycle) without
            # emitting a full event for an unchanged HOLD (section 18).
            if bar is not None:
                self.position_registry.update_unrealized(ticker, bar.close)
            return ExitEvaluationResult("HOLD", events)

        # Priority 1: data integrity.
        if bar is None or (now - bar.market_timestamp).total_seconds() > self.config.stale_data_max_age_seconds:
            _emit(ExitEventType.EXIT_EVALUATED, ExitReason.DATA_BLOCKED.value, position.position_id)
            return ExitEvaluationResult("EXIT_DATA_BLOCKED", events, reason=ExitReason.DATA_BLOCKED)

        unrealized = self.position_registry.update_unrealized(ticker, bar.close)

        # Priority 3: emergency/risk condition -- diagnostic only (see
        # class/module docstring); never forces or blocks an exit alone.
        anomaly = self._check_position_anomaly(position, unrealized)
        _emit(ExitEventType.EXIT_EVALUATED, "ROUTINE_REASSESSMENT", position.position_id,
              anomaly=anomaly, unrealized_pnl=unrealized)

        # Duplicate-exit guard (section 10) -- reuses Phase 3's own
        # idempotency fingerprint rather than inventing a new ID.
        if current_signal_state.fingerprint in self._processed_exit_fingerprints:
            return ExitEvaluationResult("HOLD", events)
        existing_pending = self._pending_exit_order_by_ticker.get(ticker)
        if existing_pending is not None and not is_terminal_order_status(existing_pending.status):
            _emit(ExitEventType.EXIT_REJECTED, "DUPLICATE", position.position_id)
            return ExitEvaluationResult("EXIT_REJECTED", events, reason=ExitReason.OTHER)

        # Priority 4/5: re-verify the strategy exit condition at THIS exact
        # moment (section 6 -- never trust the earlier snapshot) and label
        # why (section 7), reusing fields Phase 3 already computed.
        eligible_now = evaluate_strategy_eligibility(
            current_signal_state.current_regime, current_signal_state.current_signal,
            current_signal_state.current_confidence, current_signal_state.current_forecast_vol,
        )
        if eligible_now:
            # Section 11: strategy state returned to a valid HOLD before
            # execution -- cancel, do not execute a stale candidate.
            reverted = (
                PositionState.OPTIONS_POSITION if position.asset_class == "OPTION"
                else (PositionState.LONG if position.direction == "long" else PositionState.SHORT)
            )
            _emit(ExitEventType.EXIT_CANCELLED, "SIGNAL_RESTORED", position.position_id)
            self._processed_exit_fingerprints.add(current_signal_state.fingerprint)
            self._set_position_state(current_signal_state, reverted)
            return ExitEvaluationResult("EXIT_CANCELLED", events)

        exit_reason = self._classify_exit_reason(current_signal_state)

        # Priority 6: options-specific exit condition -- can independently
        # justify/relabel the exit, mirroring the same infra safety floors
        # apex.intraday.entry_engine enforces on the way in.
        if position.asset_class == "OPTION":
            options_reason = self._check_options_exit(position, option_quote, now)
            if options_reason == ExitReason.DATA_BLOCKED:
                _emit(ExitEventType.EXIT_EVALUATED, options_reason.value, position.position_id)
                return ExitEvaluationResult("EXIT_DATA_BLOCKED", events, reason=options_reason)
            if options_reason is not None:
                exit_reason = options_reason

        _emit(ExitEventType.EXIT_CANDIDATE, exit_reason.value, position.position_id)

        # Exit-candidate validation (section 8): freshness/expiry of the
        # candidate itself, distinct from the market-data freshness
        # already checked above.
        candidate_age = (now - current_signal_state.evaluation_timestamp).total_seconds()
        if candidate_age > self.config.validity_window_seconds:
            _emit(ExitEventType.EXIT_EXPIRED, exit_reason.value, position.position_id)
            self._processed_exit_fingerprints.add(current_signal_state.fingerprint)
            return ExitEvaluationResult("EXIT_EXPIRED", events, reason=exit_reason)

        quantity_to_exit = abs(position.quantity)
        reservation = self.ledger.reserve_quantity(ticker, quantity_to_exit, now)
        if reservation is None:
            _emit(ExitEventType.EXIT_REJECTED, "INSUFFICIENT_QUANTITY", position.position_id)
            self._processed_exit_fingerprints.add(current_signal_state.fingerprint)
            return ExitEvaluationResult("EXIT_REJECTED", events, reason=ExitReason.OTHER)

        self._processed_exit_fingerprints.add(current_signal_state.fingerprint)
        direction = "sell" if position.direction == "long" else "buy"  # closing side is opposite the position's own direction
        order = PaperOrder(
            order_id=self._new_order_id(ticker, now), candidate_id=current_signal_state.fingerprint,
            ticker=ticker, asset_class=position.asset_class, strategy_id=current_signal_state.strategy_version,
            direction=direction, quantity=quantity_to_exit, submitted_timestamp=now,
            expected_price=bar.close, reservation_id=reservation.reservation_id,
        )
        transition_order(order, OrderStatus.VALIDATING)
        transition_order(order, OrderStatus.APPROVED)
        _emit(ExitEventType.EXIT_APPROVED, exit_reason.value, position.position_id, order_id=order.order_id)
        self._pending_exit_order_by_ticker[ticker] = order
        current_signal_state = self._set_position_state(current_signal_state, PositionState.PENDING_PAPER_EXIT)

        transition_order(order, OrderStatus.SUBMITTED)
        _emit(ExitEventType.EXIT_SUBMITTED, exit_reason.value, position.position_id, order_id=order.order_id)
        transition_order(order, OrderStatus.PENDING_FILL)
        _emit(ExitEventType.EXIT_PENDING, exit_reason.value, position.position_id, order_id=order.order_id)

        try:
            bid, ask, last = self._extract_quote_prices(quote, option_quote, bar)
            simulated = simulate_fill(direction, quantity_to_exit, now, bid, ask, last, self.config.execution, position.contract_multiplier)
        except Exception as exc:
            transition_order(order, OrderStatus.ERROR)
            self.ledger.release_quantity(reservation.reservation_id)
            _emit(ExitEventType.EXIT_ERROR, exit_reason.value, position.position_id, error=str(exc))
            return ExitEvaluationResult("EXIT_ERROR", events, order=order, reason=exit_reason)

        # Note: apex.intraday.execution_model.simulate_fill always fills
        # the entire requested quantity today -- no partial-fill
        # simulation mode exists yet (the same limitation Phase 4's
        # execution model has). Still, everything below applies
        # `fill.quantity` (what was ACTUALLY filled), never
        # `quantity_to_exit` (what was requested), so this is already
        # correct if/when a future execution model introduces genuine
        # partial fills -- the two happen to be numerically identical
        # today, but should not be conflated in the code that will still
        # be running once they diverge.
        fill = Fill(fill_id=new_id("fill"), order_id=order.order_id, quantity=quantity_to_exit,
                    price=simulated.execution_price, timestamp=now)
        order.apply_fill(fill)
        order.estimated_slippage = simulated.slippage
        order.fees = simulated.fees
        filled_quantity = fill.quantity

        # Selling to close a long is a cash inflow net of fees; buying to
        # cover a short is a cash outflow inclusive of fees.
        gross_proceeds = filled_quantity * position.contract_multiplier * simulated.execution_price
        proceeds = (gross_proceeds - simulated.fees) if direction == "sell" else -(gross_proceeds + simulated.fees)
        finalized = self.ledger.finalize_exit(reservation.reservation_id, ticker, filled_quantity, proceeds)
        if not finalized:
            # Section 25/28: do not mark the position closed; keep state
            # accurate and let the next cycle re-evaluate.
            transition_order(order, OrderStatus.ERROR)
            _emit(ExitEventType.EXIT_ERROR, exit_reason.value, position.position_id, error="portfolio state update failed")
            return ExitEvaluationResult("EXIT_ERROR", events, order=order, reason=exit_reason)

        realized = self.position_registry.apply_partial_exit(ticker, filled_quantity, simulated.execution_price, simulated.fees)
        remaining = self.position_registry.get(ticker).quantity
        holding_period_seconds = (now - position.entry_timestamp).total_seconds()
        return_pct = (realized / abs(position.cost_basis)) if position.cost_basis else None

        if remaining <= 1e-9:
            transition_order(order, OrderStatus.FILLED)
            _emit(ExitEventType.EXIT_FILLED, exit_reason.value, position.position_id, order_id=order.order_id)
            self.position_registry.close(ticker)
            current_signal_state = self._set_position_state(current_signal_state, PositionState.CLOSED)
            decision = "EXIT_EXECUTED"
        else:
            transition_order(order, OrderStatus.PARTIALLY_FILLED)
            _emit(ExitEventType.EXIT_PARTIAL, exit_reason.value, position.position_id, order_id=order.order_id, remaining=remaining)
            current_signal_state = self._set_position_state(current_signal_state, PositionState.PARTIALLY_CLOSED)
            decision = "EXIT_PARTIAL"

        audit = ExitAuditRecord(
            position_id=position.position_id, candidate_id=current_signal_state.fingerprint,
            entry_candidate_id=position.entry_candidate_id, ticker=ticker,
            asset_class=position.asset_class, strategy_version=current_signal_state.strategy_version,
            model_version=current_signal_state.model_version, timestamp=now, market_timestamp=bar.market_timestamp,
            evaluation_timestamp=current_signal_state.evaluation_timestamp, entry_signal=position.entry_signal,
            exit_signal=current_signal_state.current_signal, entry_regime=position.entry_regime,
            exit_regime=current_signal_state.current_regime, entry_price=position.entry_price,
            exit_price=simulated.execution_price, quantity_exited=filled_quantity, remaining_quantity=remaining,
            spread=simulated.spread, slippage=simulated.slippage, fees=simulated.fees, realized_pnl=realized,
            gross_pnl=(1 if position.direction == "long" else -1) * (simulated.execution_price - position.entry_price) * filled_quantity * position.contract_multiplier, return_pct=return_pct, holding_period_seconds=holding_period_seconds,
            peak_unrealized_pnl=position.peak_unrealized_pnl, max_favorable_excursion=position.max_favorable_excursion,
            max_adverse_excursion=position.max_adverse_excursion, exit_reason=exit_reason.value,
            execution_model=self.config.execution.assumption.value,
            direction=position.direction, contract_multiplier=position.contract_multiplier,
            dte_at_exit=((option_quote.expiration - now).total_seconds() / 86400.0) if option_quote is not None else None,
            iv_at_exit=option_quote.implied_volatility if option_quote is not None else None,
            delta_at_exit=option_quote.delta if option_quote is not None else None,
        )
        return ExitEvaluationResult(decision, events, order=order, audit=audit, reason=exit_reason)

    def _classify_exit_reason(self, state: SignalState) -> ExitReason:
        """Reuses fields Phase 3's SignalStateEngine.process() already
        computed (signal_change/regime_changed) rather than re-deriving a
        classification from scratch (spec section 7).
        """
        if state.previous_signal is not None:
            prev_sign = 1 if state.previous_signal >= 0 else -1
            curr_sign = 1 if state.current_signal >= 0 else -1
            if prev_sign != curr_sign:
                return ExitReason.SIGNAL_REVERSAL
        if state.regime_changed:
            return ExitReason.REGIME_CHANGE
        return ExitReason.ELIGIBILITY_LOST

    def _check_position_anomaly(self, position: PositionRecord, unrealized: float | None) -> str | None:
        """Diagnostic-only, reusing apex.execution.anomaly_check's exact
        threshold and reasoning, generalized from the whole account to one
        position -- never blocks or forces an exit by itself (same
        "flagged, not blocked" philosophy as the original).
        """
        if unrealized is None or not position.cost_basis:
            return None
        pct = unrealized / abs(position.cost_basis)
        if abs(pct) < self.config.portfolio_anomaly_threshold:
            return None
        return (
            f"ANOMALY: unrealized P&L is {pct:.1%} of cost basis, exceeding the "
            f"{self.config.portfolio_anomaly_threshold:.0%} plausibility threshold reused from "
            f"apex.execution.anomaly_check.DAILY_PNL_PCT_THRESHOLD -- flagged, not blocked; verify data "
            f"integrity before trusting this position's marks."
        )

    def _check_options_exit(self, position: PositionRecord, option_quote: OptionQuote | None, now: pd.Timestamp) -> ExitReason | None:
        if option_quote is None or option_quote.option_symbol != position.option_symbol:
            # Section 14: an obsolete/unavailable contract snapshot -- do
            # not fabricate an exit price, enter controlled reconciliation
            # (surfaced to the caller as EXIT_DATA_BLOCKED).
            return ExitReason.DATA_BLOCKED
        dte_days = (option_quote.expiration - now).total_seconds() / 86400
        if dte_days <= self.config.option_min_dte_days:
            return ExitReason.DTE_EXIT
        if option_quote.open_interest is not None and option_quote.open_interest < self.config.option_min_open_interest:
            return ExitReason.LIQUIDITY_EXIT
        if option_quote.bid is not None and option_quote.ask is not None and option_quote.bid > 0:
            spread_frac = (option_quote.ask - option_quote.bid) / option_quote.bid
            if self.config.max_spread_fraction is not None and spread_frac > self.config.max_spread_fraction:
                return ExitReason.LIQUIDITY_EXIT
        return None

    def _set_position_state(self, state: SignalState, new_position_state: PositionState) -> SignalState:
        """Validates and applies a position-state transition, returning
        the updated SignalState so callers can thread the evolving state
        through a sequence of transitions within one evaluate() call
        (state itself is never mutated in place -- dataclasses.replace
        always returns a new object, so a caller that kept using the
        original `state` after this call would still see the OLD
        position_state and could mis-validate the next transition).
        """
        transition(state.position_state, new_position_state)  # raises if invalid -- never silently coerced
        updated = dataclasses.replace(state, position_state=new_position_state)
        if self.signal_state_engine is not None:
            self.signal_state_engine.load_state(updated)
        return updated

    def _extract_quote_prices(
        self, quote: Quote | None, option_quote: OptionQuote | None, bar: Bar,
    ) -> tuple[float | None, float | None, float | None]:
        if option_quote is not None:
            return option_quote.bid, option_quote.ask, option_quote.last
        if quote is not None:
            return quote.bid, quote.ask, quote.last
        return None, None, bar.close
