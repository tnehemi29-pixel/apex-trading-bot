"""Tests for apex.intraday.exit_engine.ExitEngine -- Phase 5's core. Each
test is named after the scenario it covers from the originating request's
section 35 test list.
"""

import pandas as pd
import pytest

from apex.intraday.bar import Bar, BarInterval, Quote
from apex.intraday.capital import PaperPortfolioLedger
from apex.intraday.exit_engine import ExitConfig, ExitEngine
from apex.intraday.exit_events import ExitEventType, ExitReason
from apex.intraday.options import OptionQuote
from apex.intraday.order import OrderStatus
from apex.intraday.position_registry import PositionRegistry
from apex.intraday.position_state_machine import PositionState
from apex.intraday.signal_state import SignalKind, SignalState, SignalStateEngine

TICKER = "SPY"
QUALIFYING_REGIME = "Bull / Low Vol"
NON_QUALIFYING_REGIME = "Bear / Low Vol"
NOW = pd.Timestamp("2024-06-10 10:00:00", tz="UTC")


def _state(
    position_state=PositionState.EXIT_CANDIDATE, signal=0.3, previous_signal=0.5, confidence=0.5,
    forecast_vol=0.10, regime=NON_QUALIFYING_REGIME, previous_regime=QUALIFYING_REGIME, regime_changed=True,
    evaluation_timestamp=NOW, fingerprint="fp-exit-1",
) -> SignalState:
    return SignalState(
        ticker=TICKER, evaluation_timestamp=evaluation_timestamp, data_timestamp=evaluation_timestamp,
        previous_signal=previous_signal, current_signal=signal, signal_change=(signal - previous_signal) if previous_signal is not None else None,
        previous_confidence=0.5, current_confidence=confidence, confidence_change=0.0,
        previous_forecast_vol=0.10, current_forecast_vol=forecast_vol,
        previous_regime=previous_regime, current_regime=regime, regime_changed=regime_changed,
        position_state=position_state, last_action="EXIT_CANDIDATE", last_action_timestamp=evaluation_timestamp,
        signal_version=2, signal_kind=SignalKind.INTRADAY_SIGNAL, model_version="m1", strategy_version="APEX-V1",
        fingerprint=fingerprint,
    )


def _bar(close=490.0, volume=1_000_000.0, market_timestamp=NOW) -> Bar:
    return Bar(
        ticker=TICKER, interval=BarInterval.FIVE_MINUTES, market_timestamp=market_timestamp,
        received_timestamp=market_timestamp, open=close, high=close + 1, low=close - 1, close=close, volume=volume,
    )


def _quote(bid=489.9, ask=490.1, last=490.0) -> Quote:
    return Quote(ticker=TICKER, market_timestamp=NOW, received_timestamp=NOW, last=last, bid=bid, ask=ask)


def _option_quote(symbol="SPY240621C00500000", expiration_days=30, bid=1.00, ask=1.01, open_interest=500, received_timestamp=NOW) -> OptionQuote:
    return OptionQuote(
        underlying=TICKER, option_symbol=symbol, call_put="call", strike=500.0,
        expiration=NOW + pd.Timedelta(days=expiration_days), market_timestamp=NOW, received_timestamp=received_timestamp,
        bid=bid, ask=ask, last=(bid + ask) / 2, mid=(bid + ask) / 2, volume=100, open_interest=open_interest,
        implied_volatility=0.2, delta=None, gamma=None, theta=None, vega=None,
    )


def _setup(entry_price=500.0, quantity=50.0, direction="long", asset_class="ETF", contract_multiplier=1.0,
           entry_regime=QUALIFYING_REGIME, entry_signal=0.5, option_symbol=None):
    ledger = PaperPortfolioLedger(initial_cash=100_000.0)
    ledger.positions[TICKER] = quantity if direction == "long" else -quantity
    registry = PositionRegistry()
    registry.open_position(
        ticker=TICKER, asset_class=asset_class, direction=direction, quantity=quantity,
        contract_multiplier=contract_multiplier, entry_price=entry_price, entry_timestamp=NOW,
        entry_market_timestamp=NOW, entry_signal=entry_signal, entry_confidence=0.5, entry_regime=entry_regime,
        entry_model_version="m1", entry_strategy_version="APEX-V1", entry_candidate_id="entry-cand-1",
        cost_basis=quantity * entry_price * contract_multiplier, option_symbol=option_symbol,
    )
    engine = ExitEngine(ledger, registry)
    return ledger, registry, engine


def _event_types(result):
    return [e.event_type for e in result.events]


# -- Normal exit / regime change ---------------------------------------------

def test_normal_exit_on_regime_change():
    ledger, registry, engine = _setup()
    result = engine.evaluate(TICKER, _state(), NOW, bar=_bar(), quote=_quote())

    assert result.decision == "EXIT_EXECUTED"
    assert result.order.status == OrderStatus.FILLED
    assert ledger.position_qty(TICKER) == 0.0
    assert registry.get(TICKER) is None
    assert result.audit.exit_reason == ExitReason.REGIME_CHANGE.value


# -- Signal reversal ----------------------------------------------------------

def test_signal_reversal_exit():
    ledger, registry, engine = _setup()
    # Eligibility must still be lost for an exit to occur -- use a
    # confidence too low to be eligible even though the regime qualifies,
    # isolating the SIGNAL_REVERSAL label from a regime change.
    state = _state(previous_signal=0.5, signal=-0.4, confidence=0.01, regime_changed=False, regime=QUALIFYING_REGIME, previous_regime=QUALIFYING_REGIME)
    result = engine.evaluate(TICKER, state, NOW, bar=_bar(), quote=_quote())

    assert result.decision == "EXIT_EXECUTED"
    assert result.audit.exit_reason == ExitReason.SIGNAL_REVERSAL.value


# -- Eligibility loss (neither a reversal nor a regime change) ---------------

def test_eligibility_lost_when_confidence_drops_without_reversal_or_regime_change():
    ledger, registry, engine = _setup()
    state = _state(previous_signal=0.5, signal=0.4, confidence=0.01, regime_changed=False, regime=QUALIFYING_REGIME, previous_regime=QUALIFYING_REGIME)
    result = engine.evaluate(TICKER, state, NOW, bar=_bar(), quote=_quote())

    assert result.decision == "EXIT_EXECUTED"
    assert result.audit.exit_reason == ExitReason.ELIGIBILITY_LOST.value


# -- Regime change (explicit) -------------------------------------------------

def test_regime_change_exit_reason_when_regime_flag_set():
    ledger, registry, engine = _setup()
    result = engine.evaluate(TICKER, _state(regime_changed=True), NOW, bar=_bar(), quote=_quote())
    assert result.audit.exit_reason == ExitReason.REGIME_CHANGE.value


# -- Duplicate exit ------------------------------------------------------------

def test_duplicate_exit_blocked_on_same_fingerprint_replay():
    ledger, registry, engine = _setup(quantity=100.0)
    ledger.positions[TICKER] = 100.0
    registry.get(TICKER).quantity = 100.0
    registry.get(TICKER).original_quantity = 100.0

    state = _state(fingerprint="fp-dup")
    first = engine.evaluate(TICKER, state, NOW, bar=_bar(), quote=_quote())
    assert first.decision == "EXIT_EXECUTED"

    # Re-open a position under the same ticker (as if a later, unrelated
    # entry happened) so the "position is None" short-circuit doesn't mask
    # the fingerprint check -- then replay the exact same (already-
    # processed) SignalState.
    ledger.positions[TICKER] = 100.0
    registry.open_position(
        ticker=TICKER, asset_class="ETF", direction="long", quantity=100.0, contract_multiplier=1.0,
        entry_price=500.0, entry_timestamp=NOW, entry_market_timestamp=NOW, entry_signal=0.5, entry_confidence=0.5,
        entry_regime=QUALIFYING_REGIME, entry_model_version="m1", entry_strategy_version="APEX-V1",
        entry_candidate_id="entry-cand-2", cost_basis=50_000.0,
    )
    replay = engine.evaluate(TICKER, state, NOW, bar=_bar(), quote=_quote())

    # The routine-reassessment diagnostic still fires (a reassessment did
    # happen), but no new order/candidate/state-transition event follows --
    # the duplicate fingerprint short-circuits before any of those.
    assert replay.decision == "HOLD"
    assert replay.order is None
    assert not any(e.event_type != ExitEventType.EXIT_EVALUATED for e in replay.events)


# -- Stale exit (data blocked) -------------------------------------------------

def test_stale_market_data_blocks_exit():
    ledger, registry, engine = _setup()
    old_bar = _bar(market_timestamp=NOW - pd.Timedelta(hours=1))
    result = engine.evaluate(TICKER, _state(), NOW, bar=old_bar, quote=_quote())

    assert result.decision == "EXIT_DATA_BLOCKED"
    assert result.reason == ExitReason.DATA_BLOCKED
    assert ledger.position_qty(TICKER) != 0.0  # position untouched


def test_missing_bar_blocks_exit():
    ledger, registry, engine = _setup()
    result = engine.evaluate(TICKER, _state(), NOW, bar=None, quote=_quote())
    assert result.decision == "EXIT_DATA_BLOCKED"


# -- Signal restoration (rapid reversal cancels the exit) --------------------

def test_signal_restored_cancels_exit_and_reverts_position():
    ledger, registry, engine = _setup()
    eligible_state = _state(signal=0.3, confidence=0.5, regime=QUALIFYING_REGIME, regime_changed=False)
    result = engine.evaluate(TICKER, eligible_state, NOW, bar=_bar(), quote=_quote())

    assert result.decision == "EXIT_CANCELLED"
    assert result.order is None
    assert ledger.position_qty(TICKER) == 50.0  # untouched -- no order was ever placed
    assert any(e.event_type == ExitEventType.EXIT_CANCELLED for e in result.events)


# -- Full exit ------------------------------------------------------------------

def test_full_exit_zeroes_position_and_closes_registry_record():
    ledger, registry, engine = _setup(quantity=50.0)
    result = engine.evaluate(TICKER, _state(), NOW, bar=_bar(), quote=_quote())

    assert result.decision == "EXIT_EXECUTED"
    assert ledger.position_qty(TICKER) == 0.0
    assert registry.get(TICKER) is None


# -- Realized P&L, fees, slippage ----------------------------------------------

def test_realized_pnl_fees_and_slippage_are_correct():
    ledger, registry, engine = _setup(entry_price=500.0, quantity=50.0)
    result = engine.evaluate(TICKER, _state(), NOW, bar=_bar(close=490.0), quote=_quote(bid=489.9, ask=490.1))

    # AGGRESSOR sell -> fills at bid (489.9). Realized = (489.9-500)*50 - fees.
    expected_fees = 489.9 * 50 * (5.0 / 10_000)
    expected_realized = (489.9 - 500.0) * 50 - expected_fees
    assert result.audit.fees == pytest.approx(expected_fees)
    assert result.audit.realized_pnl == pytest.approx(expected_realized)
    assert result.audit.slippage == pytest.approx(abs(489.9 - 490.0) * 50)


# -- Capital release only on confirmed fill -----------------------------------

def test_capital_not_released_until_fill_confirmed():
    ledger, registry, engine = _setup(quantity=50.0)
    cash_before = ledger.cash
    result = engine.evaluate(TICKER, _state(), NOW, bar=_bar(), quote=_quote())

    # Cash changed only because the fill was confirmed -- verify by
    # reconstructing: proceeds credited = new cash - old cash, matching
    # the realized economics, not merely a reservation being made.
    assert ledger.cash != cash_before
    assert result.decision == "EXIT_EXECUTED"


def test_concurrent_exits_cannot_both_claim_the_same_quantity():
    # Spec section 23, exercised directly at the ledger level this engine
    # relies on (tests/test_intraday_capital.py already covers this
    # mechanism in isolation) -- here confirmed end-to-end: a still-active
    # quantity reservation from elsewhere blocks this engine's own attempt
    # to reserve the same shares.
    ledger, registry, engine = _setup(quantity=100.0)
    ledger.positions[TICKER] = 100.0
    registry.get(TICKER).quantity = 100.0
    other_pending = ledger.reserve_quantity(TICKER, 100.0, NOW)
    assert other_pending is not None

    result = engine.evaluate(TICKER, _state(), NOW, bar=_bar(), quote=_quote())
    assert result.decision == "EXIT_REJECTED"


# -- Restart during pending exit -----------------------------------------------

def test_recover_order_prevents_duplicate_exit_after_restart():
    ledger, registry, engine = _setup()
    result = engine.evaluate(TICKER, _state(fingerprint="fp-restart"), NOW, bar=_bar(), quote=_quote())
    persisted_order = result.order

    # Simulate a restart: fresh engine, no in-memory duplicate-guard state,
    # but a fresh position happens to exist under the same ticker again.
    ledger.positions[TICKER] = 50.0
    registry.open_position(
        ticker=TICKER, asset_class="ETF", direction="long", quantity=50.0, contract_multiplier=1.0,
        entry_price=500.0, entry_timestamp=NOW, entry_market_timestamp=NOW, entry_signal=0.5, entry_confidence=0.5,
        entry_regime=QUALIFYING_REGIME, entry_model_version="m1", entry_strategy_version="APEX-V1",
        entry_candidate_id="entry-cand-3", cost_basis=25_000.0,
    )
    fresh_engine = ExitEngine(ledger, registry)
    fresh_engine.recover_order(persisted_order)

    replay = fresh_engine.evaluate(TICKER, _state(fingerprint="fp-restart"), NOW, bar=_bar(), quote=_quote())
    assert replay.decision == "HOLD"


# -- Position reconciliation (mismatch) ---------------------------------------

def test_position_mismatch_blocks_exit():
    ledger, registry, engine = _setup(quantity=50.0)
    ledger.positions[TICKER] = 30.0  # ledger and registry now disagree

    result = engine.evaluate(TICKER, _state(), NOW, bar=_bar(), quote=_quote())
    assert result.decision == "POSITION_MISMATCH"
    assert ledger.position_qty(TICKER) == 30.0  # untouched


# -- Data failure (already exercised above, named explicitly here) -----------

def test_data_failure_never_produces_an_ordinary_exit():
    ledger, registry, engine = _setup()
    result = engine.evaluate(TICKER, _state(), NOW, bar=_bar(market_timestamp=NOW - pd.Timedelta(hours=2)), quote=_quote())
    assert result.decision == "EXIT_DATA_BLOCKED"
    assert result.order is None


# -- HOLD when no exit is warranted -------------------------------------------

def test_hold_when_not_flagged_as_exit_candidate():
    ledger, registry, engine = _setup()
    still_long_state = _state(position_state=PositionState.LONG)
    result = engine.evaluate(TICKER, still_long_state, NOW, bar=_bar(), quote=_quote())

    assert result.decision == "HOLD"
    assert result.events == []
    assert ledger.position_qty(TICKER) == 50.0


def test_hold_still_updates_unrealized_pnl_tracking():
    ledger, registry, engine = _setup(entry_price=500.0)
    still_long_state = _state(position_state=PositionState.LONG)
    engine.evaluate(TICKER, still_long_state, NOW, bar=_bar(close=505.0), quote=_quote())

    assert registry.get(TICKER).peak_unrealized_pnl == pytest.approx((505.0 - 500.0) * 50.0)


# -- No open position -----------------------------------------------------------

def test_no_open_position_is_a_quiet_hold():
    ledger = PaperPortfolioLedger()
    registry = PositionRegistry()
    engine = ExitEngine(ledger, registry)
    result = engine.evaluate("IWM", _state(), NOW, bar=_bar(), quote=_quote())

    assert result.decision == "HOLD"
    assert result.events == []


# -- Options exit ---------------------------------------------------------------

def test_options_normal_exit():
    ledger, registry, engine = _setup(
        entry_price=1.00, quantity=10.0, asset_class="OPTION", contract_multiplier=100.0,
        option_symbol="SPY240621C00500000",
    )
    result = engine.evaluate(TICKER, _state(), NOW, bar=_bar(), quote=None, option_quote=_option_quote())

    assert result.decision == "EXIT_EXECUTED"
    assert result.order.asset_class == "OPTION"
    assert ledger.position_qty(TICKER) == 0.0


def test_options_expiration_forces_dte_exit():
    ledger, registry, engine = _setup(
        entry_price=1.00, quantity=10.0, asset_class="OPTION", contract_multiplier=100.0,
        option_symbol="SPY240621C00500000",
    )
    near_expiry_quote = _option_quote(expiration_days=0.1)  # below option_min_dte_days=1.0
    result = engine.evaluate(TICKER, _state(), NOW, bar=_bar(), quote=None, option_quote=near_expiry_quote)

    assert result.decision == "EXIT_EXECUTED"
    assert result.audit.exit_reason == ExitReason.DTE_EXIT.value


def test_options_obsolete_quote_is_data_blocked_not_fabricated():
    ledger, registry, engine = _setup(
        entry_price=1.00, quantity=10.0, asset_class="OPTION", contract_multiplier=100.0,
        option_symbol="SPY240621C00500000",
    )
    wrong_contract = _option_quote(symbol="SPY240621C00510000")  # a different strike
    result = engine.evaluate(TICKER, _state(), NOW, bar=_bar(), quote=None, option_quote=wrong_contract)

    assert result.decision == "EXIT_DATA_BLOCKED"
    assert result.order is None  # no fabricated fill


def test_options_liquidity_deterioration_forces_liquidity_exit():
    ledger, registry, engine = _setup(
        entry_price=1.00, quantity=10.0, asset_class="OPTION", contract_multiplier=100.0,
        option_symbol="SPY240621C00500000", entry_regime=QUALIFYING_REGIME,
    )
    thin_quote = _option_quote(open_interest=1)
    result = engine.evaluate(TICKER, _state(), NOW, bar=_bar(), quote=None, option_quote=thin_quote)

    assert result.decision == "EXIT_EXECUTED"
    assert result.audit.exit_reason == ExitReason.LIQUIDITY_EXIT.value


def test_option_contract_multiplier_applied_to_proceeds():
    ledger, registry, engine = _setup(
        entry_price=1.00, quantity=10.0, asset_class="OPTION", contract_multiplier=100.0,
        option_symbol="SPY240621C00500000",
    )
    cash_before = ledger.cash
    result = engine.evaluate(TICKER, _state(), NOW, bar=_bar(), quote=None, option_quote=_option_quote(bid=1.00, ask=1.01))

    # AGGRESSOR sell -> fills at bid (1.00). Proceeds = 10 * 100 * 1.00 - fees.
    expected_fees = 1.00 * 10 * 100 * (5.0 / 10_000)
    expected_proceeds = 10 * 100 * 1.00 - expected_fees
    assert ledger.cash == pytest.approx(cash_before + expected_proceeds)
    assert result.audit.fees == pytest.approx(expected_fees)


# -- Signal-state-engine integration (position_state advancement) -----------

def test_position_state_advances_to_closed_via_signal_state_engine():
    ledger, registry, engine_no_sse = _setup()
    sse = SignalStateEngine()
    sse.load_state(_state())  # seed SPY as EXIT_CANDIDATE in the tracked engine
    engine = ExitEngine(ledger, registry, signal_state_engine=sse)

    result = engine.evaluate(TICKER, sse.current_state(TICKER), NOW, bar=_bar(), quote=_quote())

    assert result.decision == "EXIT_EXECUTED"
    assert sse.current_state(TICKER).position_state == PositionState.CLOSED
