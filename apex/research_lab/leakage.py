"""Automated data-leakage checks (spec section 7). The experiment FAILS CLOSED:
if any check reports a violation, no performance number from that experiment
may be labeled valid (the runner marks it INVALID and stores the violations).

Checks:
  * future timestamps (rows dated after the dataset snapshot time)
  * duplicate / non-monotonic observations
  * invalid dataset metadata
  * train/validation/test/OOS/prospective period overlap and ordering
  * walk-forward fold overlap, ordering and embargo
  * future-derived / look-ahead features and post-period normalization --
    detected EMPIRICALLY by a causality test: a causal function of the past
    must return the same value at row t whether or not the future is present
  * label (forward return) or a near-copy of it inside the feature matrix
  * survivorship-sensitive universe definitions
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Sequence

import numpy as np
import pandas as pd

from apex.research_lab.common import LeakageDetected, ResearchRole
from apex.research_lab.datasets import ResearchDataset, validate_definition
from apex.research_lab.spec import DatasetDefinition, ExperimentSpec, FeatureSetSpec, PeriodSpec


@dataclass(frozen=True)
class LeakageViolation:
    code: str
    detail: str
    affected_rows: int = 0


@dataclass
class LeakageCheck:
    passed: bool
    violations: list[LeakageViolation] = field(default_factory=list)
    affected_rows: int = 0

    @staticmethod
    def from_violations(v: list[LeakageViolation]) -> "LeakageCheck":
        return LeakageCheck(passed=not v, violations=v, affected_rows=int(sum(x.affected_rows for x in v)))

    def raise_if_failed(self) -> None:
        if not self.passed:
            raise LeakageDetected("; ".join(f"{v.code}: {v.detail}" for v in self.violations))


# ------------------------------------------------------------------ index / metadata
def check_index(index: pd.Index, name: str, data_timestamp: str | None = None) -> list[LeakageViolation]:
    out: list[LeakageViolation] = []
    dup = int(index.duplicated().sum())
    if dup:
        out.append(LeakageViolation("DUPLICATE_OBSERVATIONS", f"{name}: {dup} duplicate timestamp(s)", dup))
    if not index.is_monotonic_increasing:
        out.append(LeakageViolation("NON_MONOTONIC_INDEX", f"{name}: timestamps are not in chronological order", 0))
    if data_timestamp is not None and len(index):
        ts = pd.Timestamp(data_timestamp)
        ts = ts.tz_localize("UTC") if ts.tz is None else ts
        idx = index.tz_localize("UTC") if getattr(index, "tz", None) is None else index
        future = int((idx > ts).sum())
        if future:
            out.append(LeakageViolation("FUTURE_TIMESTAMP", f"{name}: {future} row(s) dated after the dataset snapshot {data_timestamp}", future))
    return out


def check_dataset_metadata(defn: DatasetDefinition) -> list[LeakageViolation]:
    return [LeakageViolation("INVALID_DATASET_METADATA", p) for p in validate_definition(defn)]


# ------------------------------------------------------------------ periods
_ROLE_ORDER = [ResearchRole.TRAINING, ResearchRole.VALIDATION, ResearchRole.TEST, ResearchRole.OOS, ResearchRole.PROSPECTIVE]


def _pair_code(a: str, b: str) -> str:
    return f"{a}_{b}_OVERLAP"


def check_period_set(named: Sequence[tuple[str, PeriodSpec | None]]) -> list[LeakageViolation]:
    """`named` must be given in required chronological order (train, validation, test/oos, ...).
    Reports overlap between any two periods and any ordering inversion."""
    present = [(n, p) for n, p in named if p is not None]
    out: list[LeakageViolation] = []
    for i, (na, pa) in enumerate(present):
        for nb, pb in present[i + 1:]:
            if pa.overlaps(pb):
                out.append(LeakageViolation(_pair_code(na, nb), f"{na} {pa.start}..{pa.end} overlaps {nb} {pb.start}..{pb.end}"))
            elif pb.end_ts < pa.start_ts:
                out.append(LeakageViolation("PERIOD_ORDER_INVERTED", f"{nb} ({pb.start}..{pb.end}) precedes {na} ({pa.start}..{pa.end})"))
    return out


def check_dataset_slices(defn: DatasetDefinition) -> list[LeakageViolation]:
    out: list[LeakageViolation] = []
    named: list[tuple[str, PeriodSpec]] = []
    for role in _ROLE_ORDER:
        for i, p in enumerate(defn.slice_for(role)):
            named.append((role.value if i == 0 else f"{role.value}#{i + 1}", p))
    # periods inside one role may be adjacent windows, but no two periods of ANY roles may overlap
    out += check_period_set(named)
    lo, hi = pd.Timestamp(defn.start_date), pd.Timestamp(defn.end_date)
    for n, p in named:
        if p.start_ts < lo or p.end_ts > hi:
            out.append(LeakageViolation("SLICE_OUTSIDE_DATASET", f"{n} {p.start}..{p.end} lies outside the dataset {defn.start_date}..{defn.end_date}"))
    return out


def check_experiment_periods(spec: ExperimentSpec) -> list[LeakageViolation]:
    named = [("TRAINING", spec.research_period), ("VALIDATION", spec.validation_period), ("OOS", spec.oos_period), ("PROSPECTIVE", spec.prospective_period)]
    return check_period_set(named)


# ------------------------------------------------------------------ folds
def check_folds(folds: Sequence, embargo: int) -> list[LeakageViolation]:
    """`folds`: objects with integer positions train_start/train_end/val_start/val_end/test_start/test_end (end exclusive)."""
    out: list[LeakageViolation] = []
    prev_test_end = -1
    for f in folds:
        if not (f.train_start < f.train_end <= f.val_start - embargo and f.val_start < f.val_end <= f.test_start - embargo and f.test_start < f.test_end):
            out.append(LeakageViolation("TRAIN_TEST_OVERLAP", f"fold {f.index}: train/validation/test windows overlap, are misordered or violate the {embargo}-row embargo"))
        if f.test_start < prev_test_end:
            out.append(LeakageViolation("TEST_WINDOW_OVERLAP", f"fold {f.index}: test window overlaps the previous fold's test window"))
        prev_test_end = max(prev_test_end, f.test_end)
    return out


# ------------------------------------------------------------------ causality (look-ahead)
def cut_points(n: int, k: int = 8, lo: float = 0.3, hi: float = 0.97) -> list[int]:
    pts = sorted({int(n * (lo + (hi - lo) * i / max(1, k - 1))) for i in range(k)})
    return [p for p in pts if 0 < p < n]


def check_causality(fn: Callable[..., pd.DataFrame | pd.Series], data: pd.DataFrame | pd.Series, name: str,
                    points: Sequence[int] | None = None, rtol: float = 1e-7, atol: float = 1e-9) -> list[LeakageViolation]:
    """A causal `fn` gives the same row-t value from data[:t+1] as from the full
    data. Any difference means row t depends on data after t (look-ahead) or on
    full-sample statistics (post-period normalization). `affected_rows` counts
    the SAMPLED rows found non-causal."""
    full = fn(data)
    bad: list[int] = []
    for c in (points if points is not None else cut_points(len(data))):
        label = data.index[c]
        trunc = fn(data.iloc[: c + 1])
        if label not in trunc.index or label not in full.index:
            continue
        a, b = np.asarray(trunc.loc[label], float).ravel(), np.asarray(full.loc[label], float).ravel()
        same = (np.isnan(a) & np.isnan(b)) | np.isclose(a, b, rtol=rtol, atol=atol, equal_nan=False)
        if not bool(np.all(same)):
            bad.append(c)
    if bad:
        return [LeakageViolation("LOOKAHEAD_FEATURE", f"{name}: value at {len(bad)} sampled row(s) changes when future data is removed (not causal)", len(bad))]
    return []


def check_normalization_scope(fset: FeatureSetSpec) -> list[LeakageViolation]:
    if fset.normalization_fit_scope == "FULL_SAMPLE":
        return [LeakageViolation("POST_PERIOD_NORMALIZATION", f"feature set {fset.feature_set_version}: normalization statistics fit on the full sample (includes the future)")]
    if fset.normalization_fit_scope not in ("TRAILING_CAUSAL", "TRAIN_ONLY"):
        return [LeakageViolation("UNKNOWN_NORMALIZATION_SCOPE", f"feature set {fset.feature_set_version}: unknown fit scope {fset.normalization_fit_scope!r}")]
    return []


def check_label_in_features(features: pd.DataFrame, close: pd.Series, horizon: int, label_names: Sequence[str] = ("label", "target", "forward_return", "fwd_return"),
                            corr_threshold: float = 0.98) -> list[LeakageViolation]:
    out: list[LeakageViolation] = []
    for c in features.columns:
        if str(c).lower() in {n.lower() for n in label_names}:
            out.append(LeakageViolation("LABEL_IN_FEATURES", f"feature column {c!r} is named like a label"))
    if len(features.columns):
        y = (close.shift(-horizon) / close - 1).rename("__y")
        joined = pd.concat([features, y], axis=1).dropna()
        if len(joined) >= 30:
            for c in features.columns:
                col = joined[c]
                if col.std() > 0 and joined["__y"].std() > 0:
                    r = abs(float(np.corrcoef(col, joined["__y"])[0, 1]))
                    if r >= corr_threshold:
                        out.append(LeakageViolation("LABEL_IN_FEATURES", f"feature {c!r} has |correlation| {r:.3f} with the forward-return label", len(joined)))
    return out


def check_universe(defn: DatasetDefinition, frames: dict[str, pd.DataFrame]) -> list[LeakageViolation]:
    out: list[LeakageViolation] = []
    train = defn.slice_for(ResearchRole.TRAINING)
    earliest = min((p.start_ts for p in train), default=pd.Timestamp(defn.start_date))
    if not defn.universe_point_in_time:
        if defn.universe_defined_at is None:
            out.append(LeakageViolation("SURVIVORSHIP_SENSITIVE_UNIVERSE", "universe definition date is not recorded and the universe is not point-in-time"))
        elif pd.Timestamp(defn.universe_defined_at) > earliest:
            out.append(LeakageViolation("SURVIVORSHIP_SENSITIVE_UNIVERSE",
                                        f"universe was chosen on {defn.universe_defined_at}, after the training period starts ({earliest.date()}); membership may reflect hindsight"))
    for t in defn.asset_universe:
        f = frames.get(t)
        if f is None or f.empty:
            out.append(LeakageViolation("UNIVERSE_CHANGE", f"{t}: no data in the dataset"))
        elif f.index.min() > earliest + pd.Timedelta(days=10):
            out.append(LeakageViolation("UNIVERSE_CHANGE", f"{t}: first observation {f.index.min().date()} is after the training start {earliest.date()} (asset entered the universe mid-sample)",
                                        int((pd.Timestamp(f.index.min()) - earliest).days)))
    return out


# ------------------------------------------------------------------ aggregate
def run_static_checks(spec: ExperimentSpec) -> LeakageCheck:
    v = check_dataset_metadata(spec.dataset) + check_dataset_slices(spec.dataset) + check_experiment_periods(spec)
    for arm in (spec.baseline, spec.challenger):
        v += check_normalization_scope(arm.feature_set)
    return LeakageCheck.from_violations(v)


def run_dataset_checks(spec: ExperimentSpec, dataset: ResearchDataset) -> LeakageCheck:
    v: list[LeakageViolation] = []
    for t, f in dataset.frames.items():
        v += check_index(f.index, t, spec.dataset.data_timestamp)
    v += check_universe(spec.dataset, dataset.frames)
    return LeakageCheck.from_violations(v)
