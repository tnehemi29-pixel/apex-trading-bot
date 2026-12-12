"""Per-experiment stage checkpoints (spec sections 20, 27 -- restart safety).

Each completed stage is written atomically as `<stage>.json` with a hash of its
own output. On restart the runner reuses a stage only if it verifies; a torn or
corrupt checkpoint is detected (IntegrityError) and the stage is recomputed --
experiments are deterministic, so recomputing yields the same output.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from apex.research_lab.common import IntegrityError, canonical_json, hash_of, sha256_hex, to_plain


class ExperimentRunStore:
    def __init__(self, root: Path, experiment_id: str) -> None:
        self.dir = Path(root) / experiment_id

    def _path(self, stage: str) -> Path:
        return self.dir / f"{stage}.json"

    #: records that are legitimately produced more than once (each check / each failed attempt): every version is KEPT as
    #: `<stage>.v<N>.json`; `<stage>.json` is only the pointer to the latest.
    VERSIONED = ("failure", "99_reproducibility")

    def write_stage(self, stage: str, output: Any) -> str:
        """Experiment results are IMMUTABLE: writing a stage that already exists with DIFFERENT content is refused (a new run
        is a new experiment/version); identical content is a no-op; an unreadable/corrupt existing file may be replaced."""
        self.dir.mkdir(parents=True, exist_ok=True)
        plain = to_plain(output)
        h = hash_of(plain)
        existing = self.try_read(stage) if self._path(stage).exists() else None
        if existing is not None:
            if stage in self.VERSIONED:
                n = len(list(self.dir.glob(f"{stage}.v*.json"))) + 1
                (self.dir / f"{stage}.v{n}.json").write_text(self._path(stage).read_text(encoding="utf-8"), encoding="utf-8")
            elif hash_of(existing) == h:
                return h
            else:
                raise IntegrityError(f"stage {stage!r} already has a recorded result; results are immutable (a new run must be a new experiment version)")
        tmp = self._path(stage).with_suffix(".tmp")
        tmp.write_text(canonical_json({"stage": stage, "output": plain, "output_hash": h}), encoding="utf-8")
        tmp.replace(self._path(stage))
        return h

    def has_stage(self, stage: str) -> bool:
        return self._path(stage).exists()

    def read_stage(self, stage: str) -> Any:
        p = self._path(stage)
        if not p.exists():
            raise IntegrityError(f"stage {stage!r} has no checkpoint")
        try:
            d = json.loads(p.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            raise IntegrityError(f"stage {stage!r} checkpoint is corrupt: {exc}") from exc
        try:
            ok = hash_of(d["output"]) == d["output_hash"]
        except (KeyError, TypeError) as exc:  # valid JSON of the wrong shape is corruption too
            raise IntegrityError(f"stage {stage!r} checkpoint is malformed: {exc!r}") from exc
        if not ok:
            raise IntegrityError(f"stage {stage!r} checkpoint failed its hash check")
        return d["output"]

    def try_read(self, stage: str) -> Any | None:
        try:
            return self.read_stage(stage)
        except IntegrityError:
            return None

    def stage_hash(self, stage: str) -> str | None:
        p = self._path(stage)
        if not p.exists():
            return None
        try:
            return json.loads(p.read_text())["output_hash"]
        except Exception:
            return None

    def completed_stages(self) -> list[str]:
        if not self.dir.exists():
            return []
        return sorted(p.stem for p in self.dir.glob("*.json") if self.try_read(p.stem) is not None)

    def write_text(self, name: str, text: str) -> str:
        self.dir.mkdir(parents=True, exist_ok=True)
        existing = self.read_text(name)
        if existing is not None and existing != text:
            raise IntegrityError(f"{name!r} already exists with different content; reports are immutable")
        tmp = self.dir / (name + ".tmp")
        tmp.write_text(text, encoding="utf-8")
        tmp.replace(self.dir / name)
        return sha256_hex(text)

    def read_text(self, name: str) -> str | None:
        p = self.dir / name
        return p.read_text(encoding="utf-8") if p.exists() else None


# Stage names shared by the runner, the promotion gate, the reproducibility check and the report.
STAGE_PREREG = "01_preregistration"
STAGE_OOS_LOCK = "02_oos_lock_check"
STAGE_DATASET = "03_dataset"
STAGE_LEAKAGE = "04_leakage"
STAGE_BASELINE = "05_baseline_walk_forward"
STAGE_CHALLENGER = "06_challenger_walk_forward"
STAGE_SELECTION = "07_selection_freeze"
STAGE_FINAL_FIT = "08_final_fit"
STAGE_OOS = "09_oos_evaluation"
STAGE_ROBUSTNESS = "10_robustness"
STAGE_STATISTICS = "11_statistics"
STAGE_COMPARISON = "12_comparison"
STAGE_DECISION = "13_decision"
STAGE_REPORT = "14_report"
STAGE_DRIFT = "drift_analysis"
STAGE_REPRODUCIBILITY = "99_reproducibility"
