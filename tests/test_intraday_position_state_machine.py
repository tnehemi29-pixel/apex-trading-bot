"""Tests for apex.intraday.position_state_machine."""

import pytest

from apex.intraday.position_state_machine import (
    InvalidTransitionError, PositionState, is_open_position, is_valid_transition, transition,
)


def test_flat_to_entry_candidate_is_valid():
    assert transition(PositionState.FLAT, PositionState.ENTRY_CANDIDATE) == PositionState.ENTRY_CANDIDATE


def test_full_long_lifecycle_is_valid():
    state = PositionState.FLAT
    for target in [
        PositionState.ENTRY_CANDIDATE, PositionState.PENDING_PAPER_ENTRY, PositionState.LONG,
        PositionState.EXIT_CANDIDATE, PositionState.PENDING_PAPER_EXIT, PositionState.CLOSED, PositionState.FLAT,
    ]:
        state = transition(state, target)
    assert state == PositionState.FLAT


def test_exit_candidate_can_revert_to_open_position():
    # Spec section 8: "maintain position if no exit condition is satisfied"
    # requires a path back from EXIT_CANDIDATE to the open state.
    assert transition(PositionState.EXIT_CANDIDATE, PositionState.LONG) == PositionState.LONG


def test_closed_cannot_go_directly_to_pending_paper_exit():
    # The spec's own explicit example of an invalid transition.
    assert not is_valid_transition(PositionState.CLOSED, PositionState.PENDING_PAPER_EXIT)
    with pytest.raises(InvalidTransitionError):
        transition(PositionState.CLOSED, PositionState.PENDING_PAPER_EXIT)


def test_flat_cannot_jump_directly_to_long():
    assert not is_valid_transition(PositionState.FLAT, PositionState.LONG)
    with pytest.raises(InvalidTransitionError):
        transition(PositionState.FLAT, PositionState.LONG)


def test_long_cannot_become_entry_candidate_without_add_to_position_support():
    # Spec's own explicit example: LONG -> ENTRY_CANDIDATE must be rejected.
    with pytest.raises(InvalidTransitionError):
        transition(PositionState.LONG, PositionState.ENTRY_CANDIDATE)


def test_any_state_can_transition_to_error():
    for state in PositionState:
        if state == PositionState.ERROR:
            continue
        assert transition(state, PositionState.ERROR) == PositionState.ERROR


def test_error_only_recovers_to_flat():
    assert transition(PositionState.ERROR, PositionState.FLAT) == PositionState.FLAT
    with pytest.raises(InvalidTransitionError):
        transition(PositionState.ERROR, PositionState.LONG)


def test_same_state_transition_is_a_no_op_not_an_error():
    assert transition(PositionState.LONG, PositionState.LONG) == PositionState.LONG


def test_is_open_position():
    assert is_open_position(PositionState.LONG)
    assert is_open_position(PositionState.SHORT)
    assert is_open_position(PositionState.OPTIONS_POSITION)
    assert not is_open_position(PositionState.FLAT)
    assert not is_open_position(PositionState.ENTRY_CANDIDATE)
