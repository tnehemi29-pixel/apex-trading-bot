"""Position state machine (Phase 3, spec section 6).

Explicit states and an explicit, enforced transition graph -- an invalid
transition (e.g. CLOSED directly to PENDING_PAPER_EXIT "without an open
position," the spec's own example) is rejected with an exception, never
silently allowed or coerced.
"""

from __future__ import annotations

from enum import Enum


class PositionState(str, Enum):
    FLAT = "FLAT"
    ENTRY_CANDIDATE = "ENTRY_CANDIDATE"
    PENDING_PAPER_ENTRY = "PENDING_PAPER_ENTRY"
    LONG = "LONG"
    SHORT = "SHORT"
    OPTIONS_POSITION = "OPTIONS_POSITION"
    EXIT_CANDIDATE = "EXIT_CANDIDATE"
    PENDING_PAPER_EXIT = "PENDING_PAPER_EXIT"
    # Added for Phase 5 (apex.intraday.exit_engine): a partial exit fill
    # reduced quantity but did not zero it out -- the position is still
    # open and continues to be monitored, but distinguishable from a
    # never-exited LONG/SHORT/OPTIONS_POSITION for dashboard/audit purposes.
    PARTIALLY_CLOSED = "PARTIALLY_CLOSED"
    CLOSED = "CLOSED"
    ERROR = "ERROR"


_OPEN_POSITION_STATES = {
    PositionState.LONG, PositionState.SHORT, PositionState.OPTIONS_POSITION, PositionState.PARTIALLY_CLOSED,
}

# Explicit adjacency map. ERROR is reachable from every state (a universal
# escape hatch for an unrecoverable/unexpected condition) and is added
# programmatically below rather than repeated in every entry.
_BASE_TRANSITIONS: dict[PositionState, set[PositionState]] = {
    PositionState.FLAT: {PositionState.ENTRY_CANDIDATE},
    PositionState.ENTRY_CANDIDATE: {PositionState.PENDING_PAPER_ENTRY, PositionState.FLAT},
    PositionState.PENDING_PAPER_ENTRY: {
        PositionState.LONG, PositionState.SHORT, PositionState.OPTIONS_POSITION, PositionState.FLAT,
    },
    PositionState.LONG: {PositionState.EXIT_CANDIDATE},
    PositionState.SHORT: {PositionState.EXIT_CANDIDATE},
    PositionState.OPTIONS_POSITION: {PositionState.EXIT_CANDIDATE},
    # A candidate exit can be reconsidered (the position remains justified
    # after re-evaluation) as well as proceed -- spec section 8's exit
    # priority list ends with "maintain position if no exit condition is
    # satisfied," which requires a path back to the open state, not just
    # forward to PENDING_PAPER_EXIT.
    PositionState.EXIT_CANDIDATE: {
        PositionState.PENDING_PAPER_EXIT, PositionState.LONG, PositionState.SHORT, PositionState.OPTIONS_POSITION,
    },
    PositionState.PENDING_PAPER_EXIT: {
        PositionState.CLOSED, PositionState.PARTIALLY_CLOSED,
        PositionState.LONG, PositionState.SHORT, PositionState.OPTIONS_POSITION,
    },
    # A partially closed position keeps being monitored -- the remainder
    # can produce a fresh exit candidate, or reach fully CLOSED directly
    # once a later fill exhausts the remaining quantity.
    PositionState.PARTIALLY_CLOSED: {PositionState.EXIT_CANDIDATE, PositionState.CLOSED},
    PositionState.CLOSED: {PositionState.FLAT},
    PositionState.ERROR: {PositionState.FLAT},
}

VALID_TRANSITIONS: dict[PositionState, set[PositionState]] = {
    state: targets | {PositionState.ERROR} for state, targets in _BASE_TRANSITIONS.items()
}


class InvalidTransitionError(ValueError):
    pass


def is_valid_transition(current: PositionState, new: PositionState) -> bool:
    if current == new:
        return True  # re-affirming the same state is always a no-op, never rejected
    return new in VALID_TRANSITIONS.get(current, set())


def transition(current: PositionState, new: PositionState) -> PositionState:
    if not is_valid_transition(current, new):
        raise InvalidTransitionError(f"{current.value} -> {new.value} is not a valid position-state transition")
    return new


def is_open_position(state: PositionState) -> bool:
    return state in _OPEN_POSITION_STATES
