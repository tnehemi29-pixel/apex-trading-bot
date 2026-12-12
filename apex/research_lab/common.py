"""Shared primitives for the Phase 8 research/governance layer.

Everything here is deliberately boring: enums, errors, canonical JSON +
SHA-256 hashing (the basis of preregistration and artifact integrity), and a
tiny append-only JSON-Lines store. No module in `apex.research_lab` may import
order/execution/broker machinery (enforced by tests/test_research_isolation.py).
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import math
import os
from enum import Enum
from pathlib import Path
from typing import Any, Callable, Iterator, Mapping

import numpy as np
import pandas as pd


# ------------------------------------------------------------------ enums
class ModelState(str, Enum):
    RESEARCH = "RESEARCH"
    CANDIDATE = "CANDIDATE"
    VALIDATED = "VALIDATED"
    SHADOW = "SHADOW"
    PROMOTION_PENDING = "PROMOTION_PENDING"
    FROZEN_ACTIVE = "FROZEN_ACTIVE"
    REJECTED = "REJECTED"
    INVALID = "INVALID"
    FAILED_VALIDATION = "FAILED_VALIDATION"
    SUPERSEDED = "SUPERSEDED"


class ExperimentType(str, Enum):
    FEATURE_TEST = "FEATURE_TEST"
    MODEL_TEST = "MODEL_TEST"
    LABEL_TEST = "LABEL_TEST"
    REGIME_TEST = "REGIME_TEST"
    EXECUTION_TEST = "EXECUTION_TEST"
    COST_SENSITIVITY = "COST_SENSITIVITY"
    ROBUSTNESS_TEST = "ROBUSTNESS_TEST"
    ASSET_EXTENSION = "ASSET_EXTENSION"
    OPTIONS_RESEARCH = "OPTIONS_RESEARCH"
    DRIFT_ANALYSIS = "DRIFT_ANALYSIS"


class ExperimentStatus(str, Enum):
    PREREGISTERED = "PREREGISTERED"  # frozen; not yet started
    RUNNING = "RUNNING"
    COMPLETED = "COMPLETED"
    FAILED = "FAILED"  # structured failure record exists
    INVALID = "INVALID"  # e.g. leakage: no result may be labeled valid
    SUPERSEDED = "SUPERSEDED"  # amended by a newer preregistration


class DecisionState(str, Enum):
    """Outcome of the PREREGISTERED research question. Never a trading decision."""
    SUPPORTED = "SUPPORTED"
    PARTIALLY_SUPPORTED = "PARTIALLY_SUPPORTED"
    INCONCLUSIVE = "INCONCLUSIVE"
    REJECTED = "REJECTED"
    INVALID = "INVALID"


class ResearchRole(str, Enum):
    TRAINING = "TRAINING"
    VALIDATION = "VALIDATION"
    TEST = "TEST"
    OOS = "OOS"
    PROSPECTIVE = "PROSPECTIVE"


class PortfolioType(str, Enum):
    ACTIVE_PAPER = "ACTIVE_PAPER"
    SHADOW = "SHADOW"
    HISTORICAL_RESEARCH = "HISTORICAL_RESEARCH"


class TriggerType(str, Enum):
    FEATURE_DRIFT = "FEATURE_DRIFT"
    PERFORMANCE_DRIFT = "PERFORMANCE_DRIFT"
    TRADE_FREQUENCY_DRIFT = "TRADE_FREQUENCY_DRIFT"
    REGIME_DRIFT = "REGIME_DRIFT"
    COST_DRIFT = "COST_DRIFT"
    LIQUIDITY_DRIFT = "LIQUIDITY_DRIFT"
    MODEL_CONFIDENCE_DRIFT = "MODEL_CONFIDENCE_DRIFT"
    NEW_ASSET_REQUEST = "NEW_ASSET_REQUEST"


class TaskStatus(str, Enum):
    QUEUED = "QUEUED"
    RUNNING = "RUNNING"
    COMPLETED = "COMPLETED"
    FAILED = "FAILED"
    REJECTED = "REJECTED"


# ------------------------------------------------------------------ errors
class GovernanceError(Exception):
    """Base class for every deliberate refusal in the research/governance layer."""


class PreregistrationViolation(GovernanceError):
    pass


class OOSLockedError(GovernanceError):
    pass


class LeakageDetected(GovernanceError):
    pass


class IllegalTransition(GovernanceError):
    pass


class IntegrityError(GovernanceError):
    pass


class ActivationRejected(GovernanceError):
    pass


class ResourceLimitExceeded(GovernanceError):
    pass


class SpecError(GovernanceError):
    pass


# ------------------------------------------------------------------ canonical JSON / hashing
def _default(obj: Any) -> Any:
    if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
        return {f.name: getattr(obj, f.name) for f in dataclasses.fields(obj)}
    if isinstance(obj, Enum):
        return obj.value
    if isinstance(obj, Mapping):
        return {str(k): v for k, v in obj.items()}
    if isinstance(obj, (set, frozenset)):
        return sorted(obj, key=str)
    if isinstance(obj, (pd.Timestamp,)):
        return obj.isoformat()
    if isinstance(obj, np.generic):
        return obj.item()
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, Path):
        return str(obj)
    raise TypeError(f"not canonically serializable: {type(obj).__name__}")


def _sanitize(obj: Any) -> Any:
    """NaN/inf become None: a canonical spec/result never contains a non-finite number."""
    if isinstance(obj, float):
        return None if (math.isnan(obj) or math.isinf(obj)) else obj
    if isinstance(obj, np.floating):
        return _sanitize(float(obj))
    if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
        return {f.name: _sanitize(getattr(obj, f.name)) for f in dataclasses.fields(obj)}
    if isinstance(obj, Mapping):
        return {str(k): _sanitize(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize(v) for v in obj]
    if isinstance(obj, (set, frozenset)):
        return [_sanitize(v) for v in sorted(obj, key=str)]
    if isinstance(obj, Enum):
        return obj.value
    if isinstance(obj, pd.Timestamp):
        return obj.isoformat()
    if isinstance(obj, np.ndarray):
        return _sanitize(obj.tolist())
    if isinstance(obj, np.generic):
        return _sanitize(obj.item())
    return obj


def canonical_json(obj: Any) -> str:
    """Deterministic JSON: sorted keys, no whitespace, non-finite floats -> null."""
    return json.dumps(_sanitize(obj), sort_keys=True, separators=(",", ":"), allow_nan=False, default=_default)


def sha256_hex(text: str | bytes) -> str:
    data = text.encode("utf-8") if isinstance(text, str) else text
    return hashlib.sha256(data).hexdigest()


def hash_of(obj: Any) -> str:
    return sha256_hex(canonical_json(obj))


def to_plain(obj: Any) -> Any:
    """JSON-safe plain structure (same sanitization as canonical_json, without stringifying)."""
    return json.loads(canonical_json(obj))


# ------------------------------------------------------------------ clock
Clock = Callable[[], pd.Timestamp]


def utc_now() -> pd.Timestamp:
    return pd.Timestamp.now(tz="UTC")


def iso(ts: pd.Timestamp | str | None) -> str | None:
    if ts is None:
        return None
    return pd.Timestamp(ts).isoformat()


# ------------------------------------------------------------------ append-only JSONL store
class JsonlStore:
    """Append-only JSON-Lines file. Records are never rewritten. Reads tolerate
    a truncated/corrupt FINAL line (a crash mid-append): it is skipped and
    reported through `corrupt_lines`, never silently promoted to a record.
    Corruption anywhere except the tail is an IntegrityError.
    """

    def __init__(self, path: Path) -> None:
        self.path = Path(path)
        self.corrupt_lines: list[int] = []

    def _repair_torn_tail(self) -> None:
        """A crash mid-append leaves a final line without its newline. Appending after it would fuse the two into one corrupt line in the MIDDLE of the file
        (unrecoverable). The partial record was never acknowledged, so it is truncated away before the next append."""
        try:
            size = self.path.stat().st_size
        except FileNotFoundError:
            return
        if size == 0:
            return
        with open(self.path, "rb+") as f:
            f.seek(-1, 2)
            if f.read(1) == b"\n":
                return
            f.seek(0)
            data = f.read()
            cut = data.rfind(b"\n") + 1  # 0 when the whole file is one torn line
            f.truncate(cut)
            f.flush()
            os.fsync(f.fileno())
        self.repaired_tails = getattr(self, "repaired_tails", 0) + 1

    def append(self, record: Mapping[str, Any]) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        line = canonical_json(record)
        self._repair_torn_tail()
        with open(self.path, "a", encoding="utf-8") as f:
            f.write(line + "\n")
            f.flush()
            os.fsync(f.fileno())

    def read_all(self) -> list[dict]:
        self.corrupt_lines = []
        if not self.path.exists():
            return []
        raw = self.path.read_text(encoding="utf-8").split("\n")
        if raw and raw[-1] == "":
            raw = raw[:-1]
        out: list[dict] = []
        for i, line in enumerate(raw):
            if not line.strip():
                continue
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError:
                if i == len(raw) - 1:
                    self.corrupt_lines.append(i + 1)  # torn final write: tolerated, reported
                    continue
                raise IntegrityError(f"{self.path.name}: corrupt record on line {i + 1} (not the tail)") from None
        return out

    def __iter__(self) -> Iterator[dict]:
        return iter(self.read_all())


def get_code_version(root: Path | None = None) -> str:
    """Current git HEAD, or 'UNKNOWN' (never raises). Callers may inject their own."""
    import subprocess

    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root or Path(__file__).resolve().parents[2], text=True,
                                       stderr=subprocess.DEVNULL).strip()
    except Exception:
        return "UNKNOWN"
