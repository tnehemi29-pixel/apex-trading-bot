"""Tests for apex.intraday.capital.PaperPortfolioLedger."""

import pandas as pd
import pytest

from apex.intraday.capital import PaperPortfolioLedger, ReservationStatus

NOW = pd.Timestamp("2024-06-10 10:00:00", tz="UTC")


def test_reserve_reduces_available_cash():
    ledger = PaperPortfolioLedger(initial_cash=10_000.0)
    reservation = ledger.reserve("SPY", 4_000.0, NOW)
    assert reservation is not None
    assert ledger.available_cash() == 6_000.0
    assert ledger.cash == 10_000.0  # cash itself unaffected until finalized


def test_reserve_fails_when_insufficient_available_cash():
    ledger = PaperPortfolioLedger(initial_cash=10_000.0)
    assert ledger.reserve("SPY", 12_000.0, NOW) is None


def test_two_sequential_candidates_cannot_both_reserve_the_same_cash():
    # Spec section 27's race-condition example: two candidates both see
    # $10,000 and both try to spend $8,000. Sequential (single-threaded)
    # calls into reserve() must not allow both to succeed.
    ledger = PaperPortfolioLedger(initial_cash=10_000.0)
    first = ledger.reserve("SPY", 8_000.0, NOW)
    second = ledger.reserve("IWM", 8_000.0, NOW)

    assert first is not None
    assert second is None  # only $2,000 remained available
    assert ledger.available_cash() == 2_000.0


def test_release_restores_available_cash():
    ledger = PaperPortfolioLedger(initial_cash=10_000.0)
    reservation = ledger.reserve("SPY", 4_000.0, NOW)
    assert ledger.release(reservation.reservation_id)
    assert ledger.available_cash() == 10_000.0
    assert ledger.get_reservation(reservation.reservation_id).status == ReservationStatus.RELEASED


def test_release_is_idempotent_and_reports_false_on_repeat():
    ledger = PaperPortfolioLedger(initial_cash=10_000.0)
    reservation = ledger.reserve("SPY", 4_000.0, NOW)
    assert ledger.release(reservation.reservation_id)
    assert not ledger.release(reservation.reservation_id)  # already released


def test_finalize_fill_updates_cash_and_position():
    ledger = PaperPortfolioLedger(initial_cash=10_000.0)
    reservation = ledger.reserve("SPY", 5_010.0, NOW)
    finalized = ledger.finalize_fill(reservation.reservation_id, "SPY", "buy", 10.0, 5_010.0)

    assert finalized
    assert ledger.cash == pytest.approx(4_990.0)
    assert ledger.position_qty("SPY") == 10.0
    assert ledger.available_cash() == ledger.cash  # reservation finalized, no longer held aside


def test_finalize_sell_increases_cash_and_decreases_position():
    ledger = PaperPortfolioLedger(initial_cash=10_000.0)
    ledger.positions["SPY"] = 10.0  # simulate an existing long position being closed
    reservation = ledger.reserve("SPY", 0.0, NOW)  # a sell doesn't need cash reserved
    ledger.finalize_fill(reservation.reservation_id, "SPY", "sell", 10.0, 5_000.0)

    assert ledger.cash == 15_000.0
    assert ledger.position_qty("SPY") == 0.0


def test_equity_includes_mark_to_market_positions():
    ledger = PaperPortfolioLedger(initial_cash=5_000.0)
    ledger.positions["SPY"] = 10.0
    assert ledger.equity({"SPY": 500.0}) == 5_000.0 + 5_000.0


def test_open_position_count():
    ledger = PaperPortfolioLedger()
    ledger.positions["SPY"] = 10.0
    ledger.positions["IWM"] = 0.0
    assert ledger.open_position_count() == 1


def test_finalize_fails_for_unknown_reservation():
    ledger = PaperPortfolioLedger()
    assert not ledger.finalize_fill("nonexistent", "SPY", "buy", 10.0, 1000.0)


# -- Quantity reservations (Phase 5 exit-side analog of cash reservations) --

def test_reserve_quantity_reduces_available_quantity():
    ledger = PaperPortfolioLedger()
    ledger.positions["SPY"] = 100.0
    reservation = ledger.reserve_quantity("SPY", 40.0, NOW)
    assert reservation is not None
    assert ledger.available_quantity("SPY") == 60.0


def test_two_exits_cannot_both_reserve_the_same_100_shares():
    # Spec section 23's exact scenario: position=100 shares, Exit A
    # requests 100, Exit B requests 100 -- must not allow 200 to be exited.
    ledger = PaperPortfolioLedger()
    ledger.positions["SPY"] = 100.0
    exit_a = ledger.reserve_quantity("SPY", 100.0, NOW)
    exit_b = ledger.reserve_quantity("SPY", 100.0, NOW)

    assert exit_a is not None
    assert exit_b is None
    assert ledger.available_quantity("SPY") == 0.0


def test_release_quantity_restores_availability():
    ledger = PaperPortfolioLedger()
    ledger.positions["SPY"] = 100.0
    reservation = ledger.reserve_quantity("SPY", 100.0, NOW)
    assert ledger.release_quantity(reservation.reservation_id)
    assert ledger.available_quantity("SPY") == 100.0


def test_finalize_exit_reduces_long_position_and_credits_cash():
    ledger = PaperPortfolioLedger(initial_cash=0.0)
    ledger.positions["SPY"] = 100.0
    reservation = ledger.reserve_quantity("SPY", 40.0, NOW)
    finalized = ledger.finalize_exit(reservation.reservation_id, "SPY", 40.0, proceeds=20_000.0)

    assert finalized
    assert ledger.position_qty("SPY") == 60.0
    assert ledger.cash == 20_000.0


def test_finalize_exit_on_short_position_increases_qty_toward_zero():
    ledger = PaperPortfolioLedger(initial_cash=0.0)
    ledger.positions["SPY"] = -100.0  # short 100 shares
    reservation = ledger.reserve_quantity("SPY", 40.0, NOW)
    ledger.finalize_exit(reservation.reservation_id, "SPY", 40.0, proceeds=-19_000.0)  # buying back costs cash

    assert ledger.position_qty("SPY") == -60.0
    assert ledger.cash == -19_000.0


def test_capital_only_released_on_finalize_not_on_reserve():
    ledger = PaperPortfolioLedger(initial_cash=1_000.0)
    ledger.positions["SPY"] = 100.0
    reservation = ledger.reserve_quantity("SPY", 100.0, NOW)
    assert ledger.cash == 1_000.0  # unaffected by a mere reservation (spec section 24)
    ledger.finalize_exit(reservation.reservation_id, "SPY", 100.0, proceeds=500.0)
    assert ledger.cash == 1_500.0
