"""Phase 4: continuous paper entry engine (see research/intraday_v1_spec.md).

Turns a Phase 3 ENTRY_CANDIDATE (`apex.intraday.opportunity.
OpportunityCandidate`) into a simulated paper fill and an open position,
or rejects it with a recorded reason -- this is the first phase authorized
to create a paper position. No new predictive model, entry rule, or
sizing formula is introduced: sizing reuses
`apex.intraday.strategy_gate.APEX_V1_SIZING_FN` (APEX-V1's own production
sizing, already established in Phase 3), and the only "risk engine" this
phase defers to is that same module's `evaluate_strategy_eligibility` --
APEX-V1 has no separate, formally validated Risk Engine or Portfolio
Engine to defer to beyond that; this module does not invent one. See
research/intraday_v1_spec.md's Phase 4 section for exactly which checks
in the originating request's sections 6-7 are, and are not, implemented,
and why.

`EntryEngine` performs no disk I/O itself (matching Phase 3's
SignalStateEngine/OpportunityEngine) -- persistence is the caller's job,
via `apex.intraday.entry_store`.
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass, field
from typing import Any

import pandas as pd

from apex.intraday.ids import new_id

from apex.intraday.bar import Bar, Quote
from apex.intraday.capital import PaperPortfolioLedger
from apex.intraday.entry_events import EntryEvent, EntryEventType
from apex.intraday.execution_model import ExecutionConfig, simulate_fill
from apex.intraday.opportunity import OpportunityCandidate, OpportunityEngine, OpportunityStatus, RejectionReason
from apex.intraday.options import OptionQuote
from apex.intraday.order import Fill, OrderStatus, PaperOrder, is_terminal_order_status, transition_order
from apex.intraday.position_registry import PositionRegistry
from apex.intraday.position_state_machine import PositionState, transition
from apex.intraday.signal_events import generate_event_id
from apex.intraday.signal_state import SignalState, SignalStateEngine
from apex.intraday.strategy_gate import APEX_V1_SIZING_FN, evaluate_strategy_eligibility
from apex.portfolio.sizing import SizingContext

_TERMINAL_CANDIDATE_STATUSES = {
    OpportunityStatus.REJECTED, OpportunityStatus.EXPIRED, OpportunityStatus.EXECUTED, OpportunityStatus.CLOSED,
}


@dataclass(frozen=True)
class EntryConfig:
    """Infrastructure/safety parameters (spec section 35's research
    boundary applies here exactly as it did to Phase 3's
    SignalStateConfig): these bound HOW an already-eligible signal gets
    executed and capped, never WHETHER the strategy considers it eligible
    (that is exclusively apex.intraday.strategy_gate). Deliberately
    conservative, un-tuned defaults -- not validated against historical
    performance.
    """
    validity_window_seconds: int = 300
    max_positions: int = 8
    max_position_dollars: float = 25_000.0
    # Restates APEX-V1's own SIZING_FN max_leverage=0.5 as an independent,
    # redundant hard safety cap (defense in depth) -- not a new value.
    max_position_pct_of_equity: float = 0.5
    max_pct_of_avg_volume: float = 0.05
    # An instrument this thin is not tradeable at any size, independent of
    # what sizing/caps computed -- distinct from max_pct_of_avg_volume
    # (which bounds size *relative* to volume and, since sizing already
    # applies that same cap before this check runs, would otherwise almost
    # never itself trigger a rejection here).
    min_bar_volume: float = 100.0
    max_spread_fraction: float | None = 0.02
    option_min_open_interest: int = 10
    option_min_dte_days: float = 1.0
    option_max_dte_days: float = 90.0
    execution: ExecutionConfig = field(default_factory=ExecutionConfig)


@dataclass(frozen=True)
class EntryAuditRecord:
    """Spec section 22 -- everything needed to reconstruct "what did APEX
    know when it entered."
    """
    candidate_id: str
    signal_id: str
    timestamp: pd.Timestamp
    market_timestamp: pd.Timestamp
    evaluation_timestamp: pd.Timestamp
    ticker: str
    asset_class: str
    strategy_version: str
    model_version: str
    regime: str | None
    signal: float
    confidence: float
    risk_state: str
    portfolio_state: str
    position_size: float
    expected_price: float
    fill_price: float | None
    spread: float | None
    slippage: float | None
    fees: float | None
    execution_model: str
    reason: str
    caps_applied: dict[str, Any] = field(default_factory=dict)
    # Added for Phase 7 (apex.performance): fields trade-level attribution
    # needs that were previously not persisted anywhere. All optional/None
    # when the source data doesn't supply them -- never assumed.
    direction: str | None = None  # "long" | "short" (the position's own direction)
    contract_multiplier: float = 1.0
    forecast_vol: float | None = None
    option_symbol: str | None = None
    underlying: str | None = None
    expiration: Any = None
    strike: float | None = None
    option_type: str | None = None
    dte_at_entry: float | None = None
    iv_at_entry: float | None = None
    delta_at_entry: float | None = None
    requested_size: float | None = None  # Phase 11: quantity sizing requested before caps (position_size is the approved quantity)


@dataclass
class EntryResult:
    order: PaperOrder | None
    events: list[EntryEvent]
    audit: EntryAuditRecord | None
    rejected: bool
    rejection_reason: RejectionReason | None = None


@dataclass(frozen=True)
class _CheckOutcome:
    approved: bool
    reason: RejectionReason | None
    detail: str


@dataclass(frozen=True)
class _SizingOutcome:
    quantity: float
    direction: str
    unit_price: float
    notional_per_unit: float
    contract_multiplier: float
    caps_applied: dict[str, Any]
    requested_quantity: float | None = None  # Phase 11: what sizing asked for BEFORE the safety caps (position_size is what was approved)


@dataclass(frozen=True)
class _SizingFailure:
    reason: RejectionReason
    detail: str


class EntryEngine:
    def __init__(
        self, ledger: PaperPortfolioLedger, config: EntryConfig | None = None,
        opportunity_engine: OpportunityEngine | None = None,
        position_registry: PositionRegistry | None = None,
        signal_state_engine: SignalStateEngine | None = None,
    ) -> None:
        self.ledger = ledger
        self.config = config or EntryConfig()
        self.opportunity_engine = opportunity_engine
        self.position_registry = position_registry
        self.signal_state_engine = signal_state_engine
        self._processed_candidate_ids: set[str] = set()
        self._pending_order_by_ticker: dict[str, PaperOrder] = {}
        self._order_counter = 0

    def _new_order_id(self, ticker: str, now: pd.Timestamp) -> str:
        self._order_counter += 1
        return f"APEX-ORDER-{now.strftime('%Y%m%d%H%M%S')}-{ticker}-{self._order_counter}"

    def recover_order(self, order: PaperOrder) -> None:
        """Restart recovery (spec section 33's "restart during pending
        order"): reseeds in-memory duplicate-guard state from a persisted
        PaperOrder (apex.intraday.entry_store.load_paper_orders) so a
        restarted process does not forget an order was already pending and
        submit a second one for the same ticker/candidate.
        """
        self._processed_candidate_ids.add(order.candidate_id)
        if not is_terminal_order_status(order.status):
            self._pending_order_by_ticker[order.ticker] = order

    def evaluate(
        self,
        candidate: OpportunityCandidate,
        current_signal_state: SignalState,
        now: pd.Timestamp,
        bar: Bar | None = None,
        quote: Quote | None = None,
        option_quote: OptionQuote | None = None,
        market_open: bool = True,
        portfolio_equity: float | None = None,
    ) -> EntryResult:
        events: list[EntryEvent] = []

        def _emit(event_type: EntryEventType, **data) -> None:
            events.append(EntryEvent(
                event_type, candidate.candidate_id, candidate.ticker, now,
                generate_event_id(event_type.value, candidate.ticker, now), data,
            ))

        def _reject(reason: RejectionReason, detail: str = "") -> EntryResult:
            _emit(EntryEventType.ENTRY_REJECTED, reason=reason.value, detail=detail)
            if self.opportunity_engine is not None and candidate.status not in _TERMINAL_CANDIDATE_STATUSES:
                self.opportunity_engine.reject(candidate, reason)
            self._processed_candidate_ids.add(candidate.candidate_id)
            return EntryResult(None, events, None, True, reason)

        # Candidate already in a terminal state (already rejected/expired/
        # executed/closed elsewhere) -- nothing to re-process.
        if candidate.status in _TERMINAL_CANDIDATE_STATUSES:
            _emit(EntryEventType.ENTRY_REJECTED, reason=RejectionReason.STALE_DATA.value, detail=f"candidate already {candidate.status.value}")
            self._processed_candidate_ids.add(candidate.candidate_id)
            return EntryResult(None, events, None, True, RejectionReason.STALE_DATA)

        if not market_open:
            return _reject(RejectionReason.MARKET_CLOSED, "market is not in regular session")

        # Duplicate-candidate / duplicate-order guard (section 16).
        if candidate.candidate_id in self._processed_candidate_ids:
            return _reject(RejectionReason.DUPLICATE, "candidate_id already processed")
        existing_pending = self._pending_order_by_ticker.get(candidate.ticker)
        if existing_pending is not None and not is_terminal_order_status(existing_pending.status):
            return _reject(RejectionReason.DUPLICATE, "an order for this ticker is already pending")

        # Candidate expiry / freshness (section 3).
        if candidate.expires_at is not None and now >= candidate.expires_at:
            return _reject(RejectionReason.STALE_DATA, "candidate past its TTL")
        candidate_age_seconds = (now - candidate.created_at).total_seconds()
        if candidate_age_seconds > self.config.validity_window_seconds:
            return _reject(RejectionReason.STALE_DATA, "candidate outside entry validity window")

        # Signal re-check / rapid reversal (section 4, 17): re-verify
        # eligibility and direction against the CURRENT signal state, never
        # the candidate's captured snapshot. Sign-flip (true reversal,
        # section 17) is checked independently of and before the general
        # eligibility re-check, so a reversal is always labeled
        # SIGNAL_REVERSAL rather than the more generic WEAK_SIGNAL a
        # regime/confidence drop produces.
        candidate_sign = 1 if candidate.signal >= 0 else -1
        current_sign = 1 if current_signal_state.current_signal >= 0 else -1
        if candidate_sign != current_sign:
            _emit(EntryEventType.ENTRY_CANCELLED, detail="signal direction reversed before execution")
            if self.opportunity_engine is not None:
                self.opportunity_engine.reject(candidate, RejectionReason.SIGNAL_REVERSAL)
            self._processed_candidate_ids.add(candidate.candidate_id)
            return EntryResult(None, events, None, True, RejectionReason.SIGNAL_REVERSAL)

        eligible_now = evaluate_strategy_eligibility(
            current_signal_state.current_regime, current_signal_state.current_signal,
            current_signal_state.current_confidence, current_signal_state.current_forecast_vol,
        )
        if not eligible_now:
            _emit(EntryEventType.ENTRY_CANCELLED, detail="strategy eligibility no longer holds (regime/confidence/vol)")
            if self.opportunity_engine is not None:
                self.opportunity_engine.reject(candidate, RejectionReason.WEAK_SIGNAL)
            self._processed_candidate_ids.add(candidate.candidate_id)
            return EntryResult(None, events, None, True, RejectionReason.WEAK_SIGNAL)

        # Position check (section 5): V1's frozen strategy has no
        # add-to-position behavior, so any existing exposure on this
        # ticker means this is not a new, distinct entry.
        if self.ledger.position_qty(candidate.ticker) != 0:
            return _reject(RejectionReason.DUPLICATE, "ticker already has an open paper position")

        if bar is None:
            return _reject(RejectionReason.STALE_DATA, "no market data available to size or execute against")

        sizing = self._size_candidate(candidate.asset_class, current_signal_state, bar, option_quote, portfolio_equity)
        if isinstance(sizing, _SizingFailure):
            return _reject(sizing.reason, sizing.detail)
        quantity = sizing.quantity
        direction = sizing.direction
        unit_price = sizing.unit_price
        notional_per_unit = sizing.notional_per_unit
        contract_multiplier = sizing.contract_multiplier
        caps_applied = sizing.caps_applied

        # Portfolio check (section 6) -- infrastructure-only; see module
        # docstring for what this deliberately does not compute (sector/
        # asset-class/correlation exposure, portfolio heat: no such model
        # exists in APEX-V1).
        if self.ledger.open_position_count() >= self.config.max_positions:
            return _reject(RejectionReason.PORTFOLIO_LIMIT, "max_positions reached")

        # Liquidity check (section 8).
        liquidity = self._check_liquidity(bar, quote, quantity)
        if not liquidity.approved:
            return _reject(liquidity.reason, liquidity.detail)

        # Options-specific checks (section 20-21).
        if candidate.asset_class == "OPTION":
            options_check = self._check_options(candidate, option_quote, now)
            if not options_check.approved:
                return _reject(options_check.reason, options_check.detail)

        # Capital reservation (section 19) -- a single atomic call; see
        # apex.intraday.capital's module docstring on why this prevents the
        # race condition section 27 describes.
        notional = quantity * notional_per_unit
        reserve_amount = notional
        if direction == "buy":
            # Phase 10 fix: a BUY costs its notional PLUS slippage and fees. Reserving only the notional let a fully invested portfolio overspend its cash by the
            # difference (found by the multi-asset run: available cash -7.01 -> reconciliation halt). The simulator is deterministic, so the expected cost is exact.
            try:
                p_bid, p_ask, p_last = self._extract_quote_prices(quote, option_quote, bar)
                est = simulate_fill(direction, quantity, now, p_bid, p_ask, p_last, self.config.execution, contract_multiplier)
                reserve_amount = max(notional, quantity * contract_multiplier * est.execution_price + est.fees)
            except Exception:  # noqa: BLE001 -- the fill step below reports its own error exactly as before
                reserve_amount = notional
        reservation = self.ledger.reserve(candidate.ticker, reserve_amount, now)
        if reservation is None:
            return _reject(RejectionReason.INSUFFICIENT_CAPITAL, "insufficient available cash for this notional")

        self._processed_candidate_ids.add(candidate.candidate_id)
        order = PaperOrder(
            order_id=self._new_order_id(candidate.ticker, now), candidate_id=candidate.candidate_id,
            ticker=candidate.ticker, asset_class=candidate.asset_class, strategy_id=current_signal_state.strategy_version,
            direction=direction, quantity=quantity, submitted_timestamp=now,
            expected_price=unit_price, reservation_id=reservation.reservation_id,
        )
        transition_order(order, OrderStatus.VALIDATING)
        transition_order(order, OrderStatus.APPROVED)
        _emit(EntryEventType.ENTRY_APPROVED, order_id=order.order_id, quantity=quantity)
        self._pending_order_by_ticker[candidate.ticker] = order

        transition_order(order, OrderStatus.SUBMITTED)
        _emit(EntryEventType.ENTRY_SUBMITTED, order_id=order.order_id)
        transition_order(order, OrderStatus.PENDING_FILL)

        # Paper execution simulation (section 11-12, 28).
        try:
            bid, ask, last = self._extract_quote_prices(quote, option_quote, bar)
            simulated = simulate_fill(direction, quantity, now, bid, ask, last, self.config.execution, contract_multiplier)
        except Exception as exc:
            transition_order(order, OrderStatus.ERROR)
            self.ledger.release(reservation.reservation_id)
            _emit(EntryEventType.ENTRY_ERROR, error=str(exc))
            if self.opportunity_engine is not None:
                self.opportunity_engine.reject(candidate, RejectionReason.OTHER)
            return EntryResult(order, events, None, True, RejectionReason.OTHER)

        fill = Fill(fill_id=new_id("fill"), order_id=order.order_id, quantity=quantity, price=simulated.execution_price, timestamp=now)
        order.apply_fill(fill)
        order.estimated_slippage = simulated.slippage
        order.fees = simulated.fees

        # Bug fix (Phase 7 audit): this used to be `gross + fees` for BOTH
        # sides, so a short entry (a sale) credited cash with its own fees
        # instead of deducting them. Buying costs gross + fees; selling
        # yields gross - fees.
        gross_notional = quantity * contract_multiplier * simulated.execution_price
        actual_cost = gross_notional + simulated.fees if direction == "buy" else gross_notional - simulated.fees
        finalized = self.ledger.finalize_fill(reservation.reservation_id, candidate.ticker, direction, quantity, actual_cost)
        if not finalized:
            # Section 28: portfolio state could not be updated -- do not
            # create another order; the caller must enter reconciliation
            # mode (apex.intraday.signal_state.SignalStateEngine.reconcile
            # is the analogous mechanism at the signal-state layer).
            transition_order(order, OrderStatus.ERROR)
            _emit(EntryEventType.ENTRY_ERROR, error="capital reservation could not be finalized -- portfolio state update failed")
            return EntryResult(order, events, None, True, RejectionReason.OTHER)

        # Position officially created only now that a fill is confirmed
        # (section 29) -- self.ledger.finalize_fill just did exactly that.
        if order.remaining_quantity <= 1e-9:
            transition_order(order, OrderStatus.FILLED)
            _emit(EntryEventType.ENTRY_FILLED, order_id=order.order_id, price=simulated.execution_price)
        else:
            transition_order(order, OrderStatus.PARTIALLY_FILLED)
            _emit(EntryEventType.ENTRY_PARTIAL, order_id=order.order_id, filled=quantity - order.remaining_quantity)

        if self.opportunity_engine is not None:
            self.opportunity_engine.approve(candidate)
            self.opportunity_engine.execute(candidate)

        if self.position_registry is not None:
            # Bookkeeping of what was just decided/executed above, not a
            # change to the decision itself -- Phase 5 needs this entry
            # attribution (entry price/signal/timestamp/cost basis) to
            # compute realized P&L, holding period, and signal-at-entry-
            # vs-at-exit, none of which Phase 4 retained anywhere queryable.
            self.position_registry.open_position(
                ticker=candidate.ticker, asset_class=candidate.asset_class,
                direction="long" if direction == "buy" else "short",
                quantity=quantity, contract_multiplier=contract_multiplier, entry_price=simulated.execution_price,
                entry_timestamp=now, entry_market_timestamp=bar.market_timestamp,
                entry_signal=current_signal_state.current_signal, entry_confidence=current_signal_state.current_confidence,
                entry_regime=current_signal_state.current_regime, entry_model_version=current_signal_state.model_version,
                entry_strategy_version=current_signal_state.strategy_version, entry_candidate_id=candidate.candidate_id,
                cost_basis=actual_cost, option_symbol=candidate.option_symbol, entry_fees=simulated.fees,
            )

        if self.signal_state_engine is not None:
            final_state = (
                PositionState.OPTIONS_POSITION if candidate.asset_class == "OPTION"
                else (PositionState.LONG if direction == "buy" else PositionState.SHORT)
            )
            current_signal_state = self._advance_position_state(current_signal_state, PositionState.PENDING_PAPER_ENTRY)
            current_signal_state = self._advance_position_state(current_signal_state, final_state)

        audit = EntryAuditRecord(
            candidate_id=candidate.candidate_id, signal_id=current_signal_state.fingerprint, timestamp=now,
            market_timestamp=bar.market_timestamp, evaluation_timestamp=current_signal_state.evaluation_timestamp,
            ticker=candidate.ticker, asset_class=candidate.asset_class, strategy_version=current_signal_state.strategy_version,
            model_version=current_signal_state.model_version, regime=current_signal_state.current_regime,
            signal=current_signal_state.current_signal, confidence=current_signal_state.current_confidence,
            risk_state="APPROVED", portfolio_state=f"open_positions={self.ledger.open_position_count()}",
            position_size=quantity, expected_price=simulated.expected_price, fill_price=simulated.execution_price,
            spread=simulated.spread, slippage=simulated.slippage, fees=simulated.fees,
            execution_model=self.config.execution.assumption.value, reason="ENTRY_EXECUTED", caps_applied=caps_applied,
            direction="long" if direction == "buy" else "short", contract_multiplier=contract_multiplier,
            forecast_vol=current_signal_state.current_forecast_vol,
            option_symbol=candidate.option_symbol,
            underlying=option_quote.underlying if option_quote is not None else None,
            expiration=option_quote.expiration if option_quote is not None else None,
            strike=option_quote.strike if option_quote is not None else None,
            option_type=option_quote.call_put if option_quote is not None else None,
            dte_at_entry=((option_quote.expiration - now).total_seconds() / 86400.0) if option_quote is not None else None,
            iv_at_entry=option_quote.implied_volatility if option_quote is not None else None,
            delta_at_entry=option_quote.delta if option_quote is not None else None,
            requested_size=sizing.requested_quantity,
        )
        return EntryResult(order, events, audit, False, None)

    def _check_liquidity(self, bar: Bar, quote: Quote | None, quantity: float) -> _CheckOutcome:
        if bar.volume <= 0:
            return _CheckOutcome(False, RejectionReason.INSUFFICIENT_LIQUIDITY, "zero recent volume")
        if bar.volume < self.config.min_bar_volume:
            return _CheckOutcome(False, RejectionReason.INSUFFICIENT_LIQUIDITY, f"bar volume {bar.volume} below min_bar_volume")
        if quantity > bar.volume * self.config.max_pct_of_avg_volume:
            return _CheckOutcome(False, RejectionReason.INSUFFICIENT_LIQUIDITY, "requested size exceeds max_pct_of_avg_volume")
        if quote is not None and quote.bid is not None and quote.ask is not None and quote.bid > 0:
            spread_frac = (quote.ask - quote.bid) / quote.bid
            if self.config.max_spread_fraction is not None and spread_frac > self.config.max_spread_fraction:
                return _CheckOutcome(False, RejectionReason.INSUFFICIENT_LIQUIDITY, f"spread {spread_frac:.2%} exceeds max_spread_fraction")
        return _CheckOutcome(True, None, "")

    def _check_options(self, candidate: OpportunityCandidate, option_quote: OptionQuote | None, now: pd.Timestamp) -> _CheckOutcome:
        if option_quote is None:
            return _CheckOutcome(False, RejectionReason.STALE_DATA, "no option quote available")
        if candidate.option_symbol is not None and option_quote.option_symbol != candidate.option_symbol:
            # Section 21: contract stability -- never silently substitute
            # a different contract for the one the candidate referenced.
            return _CheckOutcome(False, RejectionReason.OTHER, "option contract no longer matches the candidate's referenced contract")
        dte_days = (option_quote.expiration - now).total_seconds() / 86400
        if dte_days < self.config.option_min_dte_days or dte_days > self.config.option_max_dte_days:
            return _CheckOutcome(False, RejectionReason.OTHER, f"DTE {dte_days:.1f} outside configured window")
        if option_quote.open_interest is not None and option_quote.open_interest < self.config.option_min_open_interest:
            return _CheckOutcome(False, RejectionReason.INSUFFICIENT_LIQUIDITY, "open interest below minimum")
        if option_quote.bid is not None and option_quote.ask is not None and option_quote.bid > 0:
            spread_frac = (option_quote.ask - option_quote.bid) / option_quote.bid
            if self.config.max_spread_fraction is not None and spread_frac > self.config.max_spread_fraction:
                return _CheckOutcome(False, RejectionReason.INSUFFICIENT_LIQUIDITY, "option spread too wide")
        quote_age_seconds = (now - option_quote.received_timestamp).total_seconds()
        if quote_age_seconds > self.config.validity_window_seconds:
            return _CheckOutcome(False, RejectionReason.STALE_DATA, "option quote/IV/Greeks data too old")
        return _CheckOutcome(True, None, "")

    def _extract_quote_prices(
        self, quote: Quote | None, option_quote: OptionQuote | None, bar: Bar,
    ) -> tuple[float | None, float | None, float | None]:
        if option_quote is not None:
            return option_quote.bid, option_quote.ask, option_quote.last
        if quote is not None:
            return quote.bid, quote.ask, quote.last
        return None, None, bar.close

    def _advance_position_state(self, state: SignalState, new_position_state: PositionState) -> SignalState:
        """Bug fix (Phase 6, spec section 32 -- see research/
        intraday_v1_spec.md's Phase 6 bug report): Phase 4 never wired a
        successful entry's position_state (ENTRY_CANDIDATE ->
        PENDING_PAPER_ENTRY -> LONG/SHORT/OPTIONS_POSITION) back into
        apex.intraday.signal_state.SignalStateEngine at all -- unlike
        apex.intraday.exit_engine.ExitEngine, which Phase 5 built with
        this wiring from the start. Without it, a filled position stayed
        stuck at ENTRY_CANDIDATE in Phase 3's own tracking forever, so
        Phase 3's process() never recognized it as an open position (its
        `is_open_position()` check never matched) and never re-evaluated
        it for exit eligibility -- a real position that could never
        become an EXIT_CANDIDATE. Mirrors
        apex.intraday.exit_engine.ExitEngine._set_position_state exactly,
        including returning the updated state so a caller advancing
        through multiple transitions in one call (PENDING_PAPER_ENTRY,
        then LONG/SHORT/OPTIONS_POSITION) threads the evolving state
        rather than re-reading a now-stale `state.position_state`.
        """
        transition(state.position_state, new_position_state)  # raises if invalid -- never silently coerced
        updated = dataclasses.replace(state, position_state=new_position_state)
        if self.signal_state_engine is not None:
            self.signal_state_engine.load_state(updated)
        return updated

    def _size_candidate(
        self, asset_class: str, signal_state: SignalState, bar: Bar,
        option_quote: OptionQuote | None, portfolio_equity: float | None,
    ) -> _SizingOutcome | _SizingFailure:
        """The one sizing implementation `evaluate()` and
        `estimate_notional()` both use -- extracted (Phase 6) so
        apex.intraday.capital_allocator's pre-execution ranking estimate
        can never drift out of sync with what evaluate() actually does.
        """
        contract_multiplier = 1.0
        unit_price = bar.close
        if asset_class == "OPTION":
            contract_multiplier = 100.0
            if option_quote is None:
                return _SizingFailure(RejectionReason.STALE_DATA, "no option quote available to size against")
            unit_price = option_quote.mid if option_quote.mid is not None else option_quote.last
            if unit_price is None or unit_price <= 0:
                return _SizingFailure(RejectionReason.STALE_DATA, "no usable option price available to size against")
        notional_per_unit = unit_price * contract_multiplier

        direction = "buy" if signal_state.current_signal >= 0 else "sell"
        ctx = SizingContext(
            expected_return=signal_state.current_signal, confidence=signal_state.current_confidence,
            forecast_vol=signal_state.current_forecast_vol,
        )
        target_frac = APEX_V1_SIZING_FN(ctx)
        if pd.isna(target_frac) or target_frac == 0.0:
            return _SizingFailure(RejectionReason.WEAK_SIGNAL, "sizing produced a zero target position")

        equity_estimate = portfolio_equity if portfolio_equity is not None else self.ledger.cash
        quantity = (abs(target_frac) * equity_estimate) / notional_per_unit if notional_per_unit > 0 else 0.0
        requested_quantity = quantity

        caps_applied = {
            "max_position_dollars": self.config.max_position_dollars,
            "max_position_pct_of_equity": self.config.max_position_pct_of_equity,
            "max_pct_of_avg_volume": self.config.max_pct_of_avg_volume,
        }
        quantity = min(quantity, self.config.max_position_dollars / notional_per_unit if notional_per_unit > 0 else quantity)
        quantity = min(quantity, (self.config.max_position_pct_of_equity * equity_estimate) / notional_per_unit if notional_per_unit > 0 else quantity)
        if bar.volume > 0:
            quantity = min(quantity, bar.volume * self.config.max_pct_of_avg_volume)
        if quantity <= 0:
            return _SizingFailure(RejectionReason.WEAK_SIGNAL, "sized quantity rounded to zero after safety caps")

        return _SizingOutcome(quantity, direction, unit_price, notional_per_unit, contract_multiplier, caps_applied, requested_quantity)

    def estimate_notional(
        self, signal_state: SignalState, asset_class: str, bar: Bar | None,
        option_quote: OptionQuote | None = None, portfolio_equity: float | None = None,
    ) -> float | None:
        """Pre-sizing estimate for ranking/allocation purposes ONLY (spec
        sections 7-8) -- apex.intraday.capital_allocator.CapitalAllocator
        uses this to rank and provisionally approve candidates before any
        real order exists. Read-only: reserves no capital, creates no
        order, emits no event. Returns None if sizing cannot be computed
        (no data, zero target, caps reduce it to zero) -- `evaluate()`
        remains the sole authoritative, executing call.
        """
        if bar is None:
            return None
        sizing = self._size_candidate(asset_class, signal_state, bar, option_quote, portfolio_equity)
        if isinstance(sizing, _SizingFailure):
            return None
        return sizing.quantity * sizing.notional_per_unit
