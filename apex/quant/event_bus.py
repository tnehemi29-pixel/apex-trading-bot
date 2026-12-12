"""A deterministic, idempotent event log (Phase 12, sections 12.5-12.7).

Not a new authoritative store: `EventBus` is a persisted, ordered PROJECTION of records that already live in the session
journal and the paper/research/governance stores. Appending the same event twice (a re-run of a projector, a recovered
session) is a no-op -- `event_id` is content-derived (see `events.Event.__post_init__`), so `append` de-duplicates by id
rather than relying on the caller not to call it twice. Sequence numbers are assigned by the log itself and are strictly
increasing; `verify_order` checks that within any one (event_type, ticker) stream, market_timestamp never goes backwards.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from apex.quant.events import Event
from apex.research_lab.common import JsonlStore


@dataclass
class OrderingViolation:
    stream: tuple[str, str | None]
    at_seq: int
    detail: str


class EventBus:
    def __init__(self, path: Path) -> None:
        self._store = JsonlStore(Path(path))
        self._seen: set[str] | None = None

    def _ids(self) -> set[str]:
        if self._seen is None:
            self._seen = {r["event_id"] for r in self._store.read_all()}
        return self._seen

    def append(self, event: Event) -> bool:
        """Returns True if this event was newly recorded, False if its id was already present (idempotent)."""
        seen = self._ids()
        if event.event_id in seen:
            return False
        seq = len(self._store.read_all()) + 1
        self._store.append({"seq": seq, **event.as_dict()})
        seen.add(event.event_id)
        return True

    def append_all(self, events: list[Event]) -> int:
        return sum(1 for e in events if self.append(e))

    def read_all(self) -> list[dict]:
        return self._store.read_all()

    def read_ordered(self) -> list[dict]:
        return sorted(self.read_all(), key=lambda r: r["seq"])

    def by_type(self, event_type: str) -> list[dict]:
        return [r for r in self.read_ordered() if r["event_type"] == event_type]

    def verify_order(self) -> list[OrderingViolation]:
        """market_timestamp must be non-decreasing within each (event_type, ticker) stream; seq must be exactly 1..N with
        no gaps or repeats (JsonlStore's own tail-repair means a torn last line is never counted as a record)."""
        rows = self.read_ordered()
        problems: list[OrderingViolation] = []
        for i, r in enumerate(rows, start=1):
            if r["seq"] != i:
                problems.append(OrderingViolation(("*", None), r["seq"], f"expected seq {i}, got {r['seq']}"))
        last: dict[tuple[str, str | None], str] = {}
        for r in rows:
            ticker = r.get("payload", {}).get("ticker")
            key = (r["event_type"], ticker)
            mt = r.get("market_timestamp")
            if mt is None:
                continue
            prev = last.get(key)
            if prev is not None and mt < prev:
                problems.append(OrderingViolation(key, r["seq"], f"market_timestamp went backwards: {prev} -> {mt}"))
            last[key] = mt
        return problems
