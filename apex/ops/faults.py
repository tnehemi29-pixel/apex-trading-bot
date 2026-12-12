"""Controlled failure injection and the crash-injection matrix (Phase 10, section 15).

`FaultInjector` is a fault hook (`PaperRuntime` and `PaperSystem` call it at every named durable boundary). `run_matrix` kills the process at each named
point, recovers with a fresh system, and records `failure_point, session_id, timestamp, recovery_action, final_state` for every one -- appended to
`<home>/ops/fault_matrix.jsonl` and to the audit log.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import pandas as pd

from apex.ops.audit import AuditEventType
from apex.ops.context import SYSTEM_VERSION, OpsContext
from apex.ops.runtime import SimulatedCrash
from apex.research_lab.common import JsonlStore, to_plain

#: (failure point, where it is triggered). Runtime points fire inside a cycle; system points fire around the loop / close.
MATRIX_POINTS = ("startup", "after_market_data", "after_signal_creation", "before_order", "after_order_creation", "after_fill", "after_position_update",
                 "before_portfolio_snapshot", "after_portfolio_snapshot", "during_performance", "during_base44_sync", "during_shutdown")


class FaultInjector:
    """Raises `SimulatedCrash` at the `nth` occurrence of `point`. `fired` records that it happened."""

    def __init__(self, point: str, nth: int = 1) -> None:
        self.point, self.nth, self.count, self.fired = point, nth, 0, False

    def __call__(self, point: str) -> None:
        if point == self.point and not self.fired:
            self.count += 1
            if self.count == self.nth:
                self.fired = True
                raise SimulatedCrash(f"{point}#{self.nth}")


@dataclass
class MatrixRecord:
    failure_point: str
    session_id: str | None
    timestamp: str
    recovery_action: str
    final_state: str
    reconciled: bool
    detail: str = ""


def record_fault(ops: OpsContext, rec: MatrixRecord) -> None:
    JsonlStore(ops.ops_dir / "fault_matrix.jsonl").append(to_plain(rec.__dict__))
    ops.audit.record(AuditEventType.FAULT_INJECTED, "fault_matrix", SYSTEM_VERSION, {"failure_point": rec.failure_point, "session_id": rec.session_id},
                     {"recovery_action": rec.recovery_action, "final_state": rec.final_state, "reconciled": rec.reconciled})


def run_matrix(env_factory: Callable[[str], "tuple[OpsContext, Callable[[Callable[[str], None] | None], object], object]"], points: tuple[str, ...] = MATRIX_POINTS,
               nth: Callable[[str], int] = lambda p: 1) -> list[MatrixRecord]:
    """For every point, in a FRESH home: run a session with the fault armed, let the 'process' die, then run again with NO fault -- the recovery path -- and verify
    the session ends CLOSED with clean reconciliation. `env_factory(point)` returns `(ops, build_system, plan)` where `build_system(hook)` makes a new PaperSystem
    (a new 'process': nothing in memory survives) over that home."""
    from apex.ops.daily_close import structural_reconciliation
    out: list[MatrixRecord] = []
    for point in points:
        ops, build_system, plan = env_factory(point)
        inj = FaultInjector(point, nth(point))
        crashed = False
        try:
            build_system(inj).run_session(plan)  # type: ignore[attr-defined]
        except SimulatedCrash:
            crashed = True
        second = build_system(None)
        rep = second.run_session(plan)  # type: ignore[attr-defined]
        problems: list[str] = []
        if second.rt is not None and second.rt.engine is not None:  # type: ignore[attr-defined]
            problems = structural_reconciliation(second.rt)  # type: ignore[attr-defined]
        recovery = "no crash occurred (point not reached)" if not crashed else "restart -> recover -> validate -> reconcile -> resume"
        rec = MatrixRecord(point, rep.session_id, pd.Timestamp(ops.clock()).isoformat(), recovery, rep.status, not problems and rep.status in ("CLOSED", "ALREADY_CLOSED"),
                           "; ".join(problems[:2]) or rep.detail)
        record_fault(ops, rec)
        out.append(rec)
    return out
