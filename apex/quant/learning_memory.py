"""Phase 18 -- the permanent learning record (sections 20-22, 63). A `LearningEpisode` is the missing FRONT HALF of
the lineage the project already tracks: `apex.quant.research_case.APEXResearchCase` already links, by id only,
trigger -> hypothesis -> experiment -> shadow -> activation; nothing before this phase recorded which completed
TRADES, DIAGNOSES and PATTERN a hypothesis actually came from. `LearningEpisode` holds exactly that missing half --
`pattern_id`, `trade_learning_ids`, `diagnosis_ids` -- plus a `hypothesis_id` and a `case_id` once research on it
formally begins, and stops there: it never copies hypothesis/experiment/shadow/activation fields, it only points at
them by id, the same discipline `APEXResearchCase` itself already uses. `episode_lineage` composes the two halves
(this module's own trade/diagnosis/pattern links, plus `apex.quant.research_case.trace_case` for everything from
the hypothesis onward) into the one complete chain a "why did APEX become V2" question needs -- reconstructed on
demand from the real stores, never a second parallel copy of them.

An episode is identified by its PATTERN, not its trade set: two different patterns can be detected from an
overlapping (even identical) set of trades -- e.g. "category=X" and the narrower "category=X+entry_regime=Y" -- and
each is its own distinct thing worth its own research lineage, so a bare set of trade ids is not a safe identity key.
A hypothesis and a research case can only be attached in that order (never a case before a hypothesis) -- enforced
at construction, not by convention -- because a research case cannot exist without the hypothesis it is meant to
evaluate.
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from apex.quant.research_case import APEXResearchCase, ResearchCaseStore, TraceStage, trace_case
from apex.research_lab.common import Clock, JsonlStore, hash_of, to_plain, utc_now

EPISODE_STATUSES = ("PATTERN_LINKED", "HYPOTHESIS_LINKED", "CASE_LINKED")


class LearningMemoryError(ValueError):
    pass


@dataclass(frozen=True)
class LearningEpisode:
    episode_id: str
    pattern_id: str
    trade_learning_ids: tuple[str, ...]
    diagnosis_ids: tuple[str, ...]
    hypothesis_id: str | None = None
    case_id: str | None = None
    status: str = ""  # computed in __post_init__; never accepted as a caller-supplied value
    created_at: str = ""

    def __post_init__(self) -> None:
        if not self.pattern_id:
            raise LearningMemoryError("an episode must be opened against a real, already-detected pattern")
        if not self.trade_learning_ids or not self.diagnosis_ids:
            raise LearningMemoryError("an episode must be grounded in at least one real completed trade and its diagnosis")
        if self.case_id is not None and self.hypothesis_id is None:
            raise LearningMemoryError("a research case cannot be linked before a hypothesis exists to research")
        computed = "CASE_LINKED" if self.case_id else "HYPOTHESIS_LINKED" if self.hypothesis_id else "PATTERN_LINKED"
        object.__setattr__(self, "status", computed)

    def as_dict(self) -> dict:
        return to_plain({"episode_id": self.episode_id, "pattern_id": self.pattern_id, "trade_learning_ids": list(self.trade_learning_ids),
                         "diagnosis_ids": list(self.diagnosis_ids), "hypothesis_id": self.hypothesis_id, "case_id": self.case_id, "status": self.status,
                         "created_at": self.created_at})


class LearningEpisodeStore:
    """Append-only, replay-reconstructed -- the exact same discipline `apex.quant.research_case.ResearchCaseStore`
    already uses: a link is never overwritten in place, only appended as a new event, so an episode's history stays
    immutable even as new stages are attached to it over time."""

    def __init__(self, path: Path, clock: Clock = utc_now) -> None:
        self._store = JsonlStore(Path(path))
        self._clock = clock

    def _replay(self) -> dict[str, LearningEpisode]:
        episodes: dict[str, LearningEpisode] = {}
        for r in self._store.read_all():
            if r["event"] == "OPENED":
                episodes[r["episode_id"]] = LearningEpisode(r["episode_id"], r["pattern_id"], tuple(r["trade_learning_ids"]), tuple(r["diagnosis_ids"]),
                                                             created_at=r["at"])
            elif r["event"] == "LINKED":
                e = episodes[r["episode_id"]]
                episodes[r["episode_id"]] = dataclasses.replace(e, hypothesis_id=r.get("hypothesis_id", e.hypothesis_id), case_id=r.get("case_id", e.case_id))
        return episodes

    def open_episode(self, pattern_id: str, trade_learning_ids: list[str] | tuple[str, ...], diagnosis_ids: list[str] | tuple[str, ...]) -> LearningEpisode:
        """Idempotent by pattern: one pattern has at most one episode, ever. A second call for the same pattern
        returns the existing episode as-is -- it does not retroactively fold in a different trade/diagnosis set."""
        eid = "EPI-" + hash_of({"pattern_id": pattern_id})[:16]
        existing = self._replay()
        if eid in existing:
            return existing[eid]
        ep = LearningEpisode(eid, pattern_id, tuple(trade_learning_ids), tuple(diagnosis_ids), created_at=self._clock().isoformat())
        self._store.append({"event": "OPENED", "episode_id": eid, "pattern_id": pattern_id, "trade_learning_ids": list(ep.trade_learning_ids),
                            "diagnosis_ids": list(ep.diagnosis_ids), "at": ep.created_at})
        return ep

    def link_hypothesis(self, episode_id: str, hypothesis_id: str) -> LearningEpisode:
        return self._link(episode_id, "hypothesis_id", hypothesis_id)

    def link_case(self, episode_id: str, case_id: str) -> LearningEpisode:
        return self._link(episode_id, "case_id", case_id)

    def _link(self, episode_id: str, field_name: str, value: str) -> LearningEpisode:
        current = self._replay().get(episode_id)
        if current is None:
            raise LearningMemoryError(f"no such episode {episode_id!r}")
        existing_value = getattr(current, field_name)
        if existing_value is not None and existing_value != value:
            raise LearningMemoryError(f"episode {episode_id!r} already has {field_name}={existing_value!r}; a link is set once, never silently replaced")
        if field_name == "hypothesis_id":
            _ = dataclasses.replace(current, hypothesis_id=value)  # validates ordering via __post_init__; result is discarded on purpose
        else:
            _ = dataclasses.replace(current, case_id=value)
        self._store.append({"event": "LINKED", "episode_id": episode_id, "at": self._clock().isoformat(), field_name: value})
        return self._replay()[episode_id]

    def get(self, episode_id: str) -> LearningEpisode | None:
        return self._replay().get(episode_id)

    def all(self) -> list[LearningEpisode]:
        return list(self._replay().values())

    def get_by_pattern(self, pattern_id: str) -> LearningEpisode | None:
        return self.get("EPI-" + hash_of({"pattern_id": pattern_id})[:16])


def episode_lineage(ops: Any, episode: LearningEpisode, case_store: ResearchCaseStore, memory: Any = None) -> dict:
    """The complete trades -> diagnoses -> pattern -> hypothesis -> experiment -> candidate -> shadow -> result
    chain, composed entirely from existing records: this module's own episode links for the front half, and
    `apex.quant.research_case.trace_case` (unmodified) for everything from the hypothesis onward. Nothing here is
    a second copy of any of those stores -- a stage this episode has no case for yet is simply absent, not guessed."""
    case: APEXResearchCase | None = case_store.get(episode.case_id) if episode.case_id else None
    downstream: list[TraceStage] = trace_case(ops, case, memory) if case is not None else []
    return {"episode_id": episode.episode_id, "pattern_id": episode.pattern_id, "trade_learning_ids": list(episode.trade_learning_ids),
           "diagnosis_ids": list(episode.diagnosis_ids), "status": episode.status, "downstream": [to_plain(s) for s in downstream]}
