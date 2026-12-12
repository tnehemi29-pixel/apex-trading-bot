"""Research dataset registry, dataset builder and OOS lock (spec sections 6, 12).

`DatasetDefinition` records exactly what data an experiment may see and in which
ROLE (training / validation / test / OOS / prospective). The builder pulls data
only through the existing `apex.data` provider + validation interface
(`load_ohlcv`), records a content hash, and refuses anything past the dataset's
declared `data_timestamp`.

`OOSLockRegistry` implements OOS_LOCKED: a locked window may be *evaluated*
(logged, once the model is frozen) but never used for fitting, feature /
hyperparameter / threshold / model selection, or experiment iteration.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol, Sequence, cast

import pandas as pd

from apex.data.loader import load_ohlcv
from apex.research_lab.common import (
    Clock, GovernanceError, JsonlStore, OOSLockedError, ResearchRole, ResourceLimitExceeded, SpecError, hash_of,
    sha256_hex, to_plain, utc_now,
)
from apex.research_lab.spec import DatasetDefinition, PeriodSpec


class DataSource(Protocol):
    """Same shape as apex.data.providers.base.DataProvider."""

    def get_ohlcv(self, ticker: str, start: str, end: str, interval: str = "1d") -> pd.DataFrame: ...


@dataclass
class ResearchDataset:
    definition: DatasetDefinition
    frames: dict[str, pd.DataFrame]  # ticker -> OHLCV over [start_date, end_date]
    data_hash: str
    warnings: list[str] = field(default_factory=list)

    @property
    def rows(self) -> int:
        return sum(len(f) for f in self.frames.values())

    def role_index(self, ticker: str, role: ResearchRole) -> pd.DatetimeIndex:
        idx = self.frames[ticker].index
        mask = pd.Series(False, index=idx)
        for p in self.definition.slice_for(role):
            mask |= (idx >= p.start_ts) & (idx <= p.end_ts + pd.Timedelta(hours=23, minutes=59))
        return idx[mask.to_numpy()]


def data_content_hash(frames: dict[str, pd.DataFrame]) -> str:
    parts = {}
    for t in sorted(frames):
        f = frames[t]
        parts[t] = sha256_hex(f.round(8).to_csv())
    return hash_of(parts)


class DatasetRegistry:
    def __init__(self, path: Path, clock: Clock = utc_now) -> None:
        self._store = JsonlStore(path)
        self._clock = clock

    def register(self, definition: DatasetDefinition) -> str:
        problems = validate_definition(definition)
        if problems:
            raise SpecError("invalid dataset definition: " + "; ".join(problems))
        h = hash_of(definition)
        for r in self._store.read_all():
            if r["dataset_id"] == definition.dataset_id:
                if r["hash"] != h:
                    raise GovernanceError(f"dataset {definition.dataset_id!r} already registered with different content (immutable)")
                return h
        self._store.append({"dataset_id": definition.dataset_id, "hash": h, "definition": to_plain(definition), "registered_at": self._clock().isoformat()})
        return h

    def get_hash(self, dataset_id: str) -> str | None:
        for r in self._store.read_all():
            if r["dataset_id"] == dataset_id:
                return r["hash"]
        return None

    def all_ids(self) -> list[str]:
        return [r["dataset_id"] for r in self._store.read_all()]


def validate_definition(d: DatasetDefinition) -> list[str]:
    """Metadata validity (structural). Data-dependent problems are found by the leakage checks."""
    problems: list[str] = []
    if not d.dataset_id.strip():
        problems.append("dataset_id is empty")
    if not d.asset_universe:
        problems.append("asset_universe is empty")
    try:
        s, e, ts = pd.Timestamp(d.start_date), pd.Timestamp(d.end_date), pd.Timestamp(d.data_timestamp)
        if e < s:
            problems.append("end_date precedes start_date")
        if ts.tz is None:
            ts = ts.tz_localize("UTC")
        if e.tz_localize("UTC") > ts:
            problems.append("end_date is later than data_timestamp (the snapshot cannot contain future data)")
    except Exception as exc:  # unparseable dates
        problems.append(f"unparseable date in dataset definition: {exc}")
    for field_name in ("bar_frequency", "corporate_action_policy", "missing_data_policy", "feature_version", "label_version", "data_provider"):
        if not str(getattr(d, field_name)).strip():
            problems.append(f"{field_name} is empty")
    for s_ in d.slices:
        if not isinstance(s_.research_role, ResearchRole):
            problems.append(f"invalid research_role {s_.research_role!r}")
    return problems


def build_dataset(definition: DatasetDefinition, source: DataSource, max_rows: int | None = None, validate: bool = True) -> ResearchDataset:
    """Builds the dataset through the existing validated loader. Rows beyond the
    definition's end date are dropped (and reported); `max_rows` enforces the
    experiment's resource limit."""
    problems = validate_definition(definition)
    if problems:
        raise SpecError("invalid dataset definition: " + "; ".join(problems))
    frames: dict[str, pd.DataFrame] = {}
    warnings: list[str] = []
    for t in definition.asset_universe:
        if validate:
            df, report = load_ohlcv(cast(Any, source), t, definition.start_date, definition.end_date, interval=definition.bar_frequency)
            warnings += [f"{t}: {w}" for w in getattr(report, "warnings", [])]
        else:
            df = source.get_ohlcv(t, definition.start_date, definition.end_date, interval=definition.bar_frequency)
        df = df.sort_index()
        end = pd.Timestamp(definition.end_date)
        if df.index.tz is not None:
            end = end.tz_localize(df.index.tz)
        beyond = df.index > end + pd.Timedelta(hours=23, minutes=59)
        if beyond.any():
            warnings.append(f"{t}: dropped {int(beyond.sum())} row(s) after the dataset end_date")
            df = df[~beyond]
        frames[t] = df
        if max_rows is not None and sum(len(f) for f in frames.values()) > max_rows:
            raise ResourceLimitExceeded(f"dataset exceeds max_dataset_rows={max_rows}")
    return ResearchDataset(definition, frames, data_content_hash(frames), warnings)


# ------------------------------------------------------------------ OOS lock
class OOSLockRegistry:
    def __init__(self, path: Path, clock: Clock = utc_now) -> None:
        self._store = JsonlStore(path)
        self._clock = clock

    def lock(self, period: PeriodSpec, universe: Sequence[str], locked_by: str, reason: str) -> str:
        if not locked_by.strip() or not reason.strip():
            raise SpecError("locking OOS requires locked_by and reason")
        lock_id = "OOS-" + hash_of({"p": period, "u": sorted(universe)})[:10]
        if any(r["event"] == "LOCKED" and r["lock_id"] == lock_id for r in self._store.read_all()):
            return lock_id
        self._store.append({"event": "LOCKED", "lock_id": lock_id, "start": period.start, "end": period.end, "universe": sorted(universe),
                            "locked_by": locked_by, "reason": reason, "at": self._clock().isoformat(), "OOS_LOCKED": True})
        return lock_id

    def locks(self) -> list[dict]:
        return [r for r in self._store.read_all() if r["event"] == "LOCKED"]

    def overlapping(self, period: PeriodSpec, universe: Sequence[str]) -> list[dict]:
        u = set(universe)
        return [l for l in self.locks() if PeriodSpec(l["start"], l["end"]).overlaps(period) and u & set(l["universe"])]

    def assert_period_usable(self, period: PeriodSpec, universe: Sequence[str], purpose: str, experiment_id: str | None) -> None:
        """`purpose` must be 'EVALUATION' to touch a locked window; anything else
        (FITTING, FEATURE_SELECTION, HYPERPARAMETER_SELECTION, THRESHOLD_SELECTION,
        MODEL_SELECTION, ITERATION) raises OOSLockedError."""
        hits = self.overlapping(period, universe)
        if not hits:
            return
        if purpose != "EVALUATION":
            raise OOSLockedError(
                f"period {period.start}..{period.end} overlaps locked OOS {[h['lock_id'] for h in hits]}; purpose {purpose!r} is forbidden "
                "(a locked OOS may only be evaluated by a frozen model)"
            )
        for h in hits:
            self._store.append({"event": "ACCESS", "lock_id": h["lock_id"], "experiment_id": experiment_id, "purpose": purpose, "at": self._clock().isoformat()})

    def accesses(self, lock_id: str) -> list[dict]:
        return [r for r in self._store.read_all() if r["event"] == "ACCESS" and r["lock_id"] == lock_id]

    def evaluation_count(self, lock_id: str) -> int:
        return len({r["experiment_id"] for r in self.accesses(lock_id)})
