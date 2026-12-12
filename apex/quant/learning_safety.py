"""Phase 18 -- kill switches, the emergency learning halt, and read-only activity reporting (sections 43-53).

`LearningConfig` mirrors Phase 17's own `IntegrationConfig` exactly: every flag defaults OFF, so importing or
attaching any Phase 18 module changes nothing until a deployment explicitly opts in, one capability at a time.

`LearningHaltSwitch` is deliberately its OWN, tiny, standalone thing: this module imports nothing from
`apex.ops.system` or any paper-engine code, so it has no path -- structurally, not just by convention -- to ever
stop a paper trading session. What it CAN do is stop the learning layer's own generative step: `is_halted()` is
checked inside `apex.quant.adaptive_hypothesis.AdaptiveHypothesisGenerator.generate` (an optional constructor
argument, defaulting to no switch at all, so existing callers are unaffected), which is the one place in this phase
where an automatic discovery could eventually turn into a proposed strategy change. Halting stops new hypotheses
from being minted; it does not touch, and cannot touch, order submission, model activation, or anything already
running in paper trading.

`learning_activity_report` is read-only saturation/rate monitoring (sections 52-53): counts of what the pipeline did
over a batch (generated / cooling down / throttled / suppressed as duplicate), never a decision or an adjustment --
if the queue looks saturated, that is for a human to act on, not for this function to fix.
"""

from __future__ import annotations

import dataclasses
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

from apex.quant.adaptive_hypothesis import OUTCOMES, HypothesisResult
from apex.research_lab.common import Clock, JsonlStore, hash_of, to_plain, utc_now

LEARNING_COMPONENTS = ("continuous_learning", "auto_hypothesis_generation", "shadow_adaptation", "adaptive_research")


class LearningSafetyError(ValueError):
    pass


@dataclass(frozen=True)
class LearningConfig:
    """Every flag defaults OFF. Attaching this config changes nothing on its own -- each flag only gates the one
    Phase 18 capability it names, checked by that capability's own caller (this module makes no assumption about
    who reads it)."""
    enable_continuous_learning: bool = False
    enable_auto_hypothesis_generation: bool = False
    enable_shadow_adaptation: bool = False
    enable_adaptive_research: bool = False

    def config_version(self) -> str:
        return "LCFG-" + hash_of(dataclasses.asdict(self))[:16]

    def enabled(self) -> tuple[str, ...]:
        pairs = (("continuous_learning", self.enable_continuous_learning), ("auto_hypothesis_generation", self.enable_auto_hypothesis_generation),
                 ("shadow_adaptation", self.enable_shadow_adaptation), ("adaptive_research", self.enable_adaptive_research))
        return tuple(n for n, on in pairs if on)

    def disabled(self) -> tuple[str, ...]:
        return tuple(n for n in LEARNING_COMPONENTS if n not in self.enabled())


@dataclass(frozen=True)
class LearningHaltRecord:
    halted: bool
    actor: str
    reason: str
    at: str


class LearningHaltSwitch:
    """Append-only, replay-by-last-record. Has no import of, and no path to, any paper-engine or order-submission
    code -- it can only ever be consulted by the learning layer's own call sites."""

    def __init__(self, path: Path, clock: Clock = utc_now) -> None:
        self._store = JsonlStore(Path(path))
        self._clock = clock

    def halt(self, actor: str, reason: str) -> LearningHaltRecord:
        return self._append(True, actor, reason)

    def resume(self, actor: str, reason: str) -> LearningHaltRecord:
        return self._append(False, actor, reason)

    def _append(self, halted: bool, actor: str, reason: str) -> LearningHaltRecord:
        if not actor.strip() or not reason.strip():
            raise LearningSafetyError("a halt or resume needs a named actor and a reason")
        rec = LearningHaltRecord(halted, actor, reason, self._clock().isoformat())
        self._store.append(to_plain(rec))
        return rec

    def is_halted(self) -> bool:
        rows = self._store.read_all()
        return bool(rows) and bool(rows[-1]["halted"])

    def history(self) -> list[dict]:
        return self._store.read_all()


def learning_activity_report(results: Sequence[HypothesisResult]) -> dict:
    """Pure counting over a batch of `AdaptiveHypothesisGenerator` results -- reports saturation, adjusts nothing.
    A human reading `by_outcome["FAMILY_THROTTLED"]` climbing every batch decides whether to raise
    `min_new_observations` or investigate the queue; this function only ever states the count."""
    by_outcome = Counter(r.outcome for r in results)
    return {"total": len(results), "by_outcome": {o: by_outcome.get(o, 0) for o in OUTCOMES},
           "generated_pattern_ids": sorted(r.pattern_id for r in results if r.outcome == "GENERATED")}
