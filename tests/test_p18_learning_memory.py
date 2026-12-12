"""Phase 18 -- the permanent learning record (sections 20-22, 63). A LearningEpisode is identified by its PATTERN
(never a bare trade set, since two different patterns can share overlapping trades) and holds only ids -- trades,
diagnoses, pattern, hypothesis, case -- with its own ordering (hypothesis before case) enforced at construction."""

import pandas as pd
import pytest

from apex.quant.learning_memory import EPISODE_STATUSES, LearningEpisode, LearningEpisodeStore, LearningMemoryError, episode_lineage
from apex.quant.research_case import ResearchCaseStore
from apex.quant.trade_diagnosis import TradeErrorAnalyzer
from apex.quant.trade_patterns import LearningWindowConfig, PatternDetector
from tests.p11_fixtures import make_deploy_env, prospective_system, run_days


class Sink:
    def send(self, p):
        return type("R", (), {"status": "SYNCED", "attempts": 1, "error": None})()


# ================================================================== schema / ordering enforcement
def test_an_episode_must_be_opened_against_a_real_pattern():
    with pytest.raises(LearningMemoryError):
        LearningEpisode("EPI-x", "", ("LEARN-1",), ("DIAG-1",))


def test_an_episode_must_be_grounded_in_at_least_one_real_trade_and_diagnosis():
    with pytest.raises(LearningMemoryError):
        LearningEpisode("EPI-x", "PAT-1", (), ())


def test_a_case_cannot_be_linked_before_a_hypothesis():
    with pytest.raises(LearningMemoryError):
        LearningEpisode("EPI-x", "PAT-1", ("LEARN-1",), ("DIAG-1",), case_id="CASE-1")


def test_status_is_computed_never_a_free_field():
    assert LearningEpisode("EPI-x", "PAT-1", ("LEARN-1",), ("DIAG-1",)).status == "PATTERN_LINKED"
    with_hyp = LearningEpisode("EPI-x", "PAT-1", ("LEARN-1",), ("DIAG-1",), hypothesis_id="HYP-1")
    assert with_hyp.status == "HYPOTHESIS_LINKED"
    full = LearningEpisode("EPI-x", "PAT-1", ("LEARN-1",), ("DIAG-1",), hypothesis_id="HYP-1", case_id="CASE-1")
    assert full.status == "CASE_LINKED" and full.status in EPISODE_STATUSES


# ================================================================== store: open / link / idempotency
def test_opening_the_same_pattern_twice_is_idempotent_and_ignores_a_different_trade_set(tmp_path):
    store = LearningEpisodeStore(tmp_path / "episodes.jsonl")
    a = store.open_episode("PAT-1", ["LEARN-1", "LEARN-2"], ["DIAG-1", "DIAG-2"])
    b = store.open_episode("PAT-1", ["LEARN-9"], ["DIAG-9"])  # different evidence, same pattern
    assert a.episode_id == b.episode_id and b.trade_learning_ids == a.trade_learning_ids
    assert len(store.all()) == 1


def test_two_patterns_sharing_the_same_trades_get_two_separate_episodes(tmp_path):
    """A broader category pattern and a narrower category+regime pattern can match the identical trade set --
    each is a distinct thing worth its own lineage, not a collision."""
    store = LearningEpisodeStore(tmp_path / "episodes.jsonl")
    a = store.open_episode("PAT-broad", ["LEARN-1", "LEARN-2"], ["DIAG-1", "DIAG-2"])
    b = store.open_episode("PAT-narrow", ["LEARN-1", "LEARN-2"], ["DIAG-1", "DIAG-2"])
    assert a.episode_id != b.episode_id
    assert len(store.all()) == 2


def test_links_progress_in_order_and_are_immutable_once_set(tmp_path):
    store = LearningEpisodeStore(tmp_path / "episodes.jsonl")
    ep = store.open_episode("PAT-1", ["LEARN-1"], ["DIAG-1"])
    assert ep.status == "PATTERN_LINKED"
    with pytest.raises(LearningMemoryError):
        store.link_case(ep.episode_id, "CASE-1")  # no hypothesis yet
    ep = store.link_hypothesis(ep.episode_id, "HYP-1")
    assert ep.status == "HYPOTHESIS_LINKED"
    with pytest.raises(LearningMemoryError):
        store.link_hypothesis(ep.episode_id, "HYP-2")  # a different hypothesis_id -- refused, not silently replaced
    ep = store.link_case(ep.episode_id, "CASE-1")
    assert ep.status == "CASE_LINKED"
    assert store.get(ep.episode_id) == ep


def test_linking_an_unknown_episode_is_refused(tmp_path):
    store = LearningEpisodeStore(tmp_path / "episodes.jsonl")
    with pytest.raises(LearningMemoryError):
        store.link_hypothesis("EPI-does-not-exist", "HYP-1")


def test_get_by_pattern_finds_the_episode_opened_for_it(tmp_path):
    store = LearningEpisodeStore(tmp_path / "episodes.jsonl")
    a = store.open_episode("PAT-1", ["LEARN-1"], ["DIAG-1"])
    assert store.get_by_pattern("PAT-1").episode_id == a.episode_id
    assert store.get_by_pattern("PAT-does-not-exist") is None


# ================================================================== lineage composition (reuses trace_case, no second copy)
def test_lineage_is_absent_not_guessed_when_no_case_is_linked_yet(tmp_path):
    store = LearningEpisodeStore(tmp_path / "episodes.jsonl")
    ep = store.open_episode("PAT-1", ["LEARN-1"], ["DIAG-1"])
    lineage = episode_lineage(None, ep, ResearchCaseStore(tmp_path / "cases.jsonl"))
    assert lineage["downstream"] == [] and lineage["pattern_id"] == "PAT-1"


def test_lineage_reports_a_linked_but_unresolvable_hypothesis_id_as_not_found_rather_than_silently_dropped(tmp_path):
    store = LearningEpisodeStore(tmp_path / "episodes.jsonl")
    case_store = ResearchCaseStore(tmp_path / "cases.jsonl")
    ep = store.open_episode("PAT-1", ["LEARN-1"], ["DIAG-1"])
    ep = store.link_hypothesis(ep.episode_id, "HYP-nonexistent")
    case = case_store.open_case(hypothesis_id="HYP-nonexistent")
    ep = store.link_case(ep.episode_id, case.case_id)
    lineage = episode_lineage(None, ep, case_store)
    assert lineage["downstream"] == [{"stage": "HYPOTHESIS", "ref_id": "HYP-nonexistent", "found": False, "summary": None}]


# ================================================================== on real data
def test_an_episode_can_be_opened_for_every_real_actionable_pattern(tmp_path):
    import apex.quant.trade_learning as tl
    ops, market, dep, svc = make_deploy_env(tmp_path, 6)
    system = prospective_system(ops, market, svc, sinks=Sink())
    run_days(system, market, 6)
    closed = pd.read_csv(ops.paper_dir / "stores" / "closed_trades.csv")
    records = [tl.build_trade_learning_record(ops, row["prov_session_id"], row["position_id"]) for _, row in closed.iterrows()]
    diagnoses = [TradeErrorAnalyzer().diagnose(r) for r in records]
    patterns = PatternDetector(LearningWindowConfig(1, 1, 1, 1)).detect(records, diagnoses)
    store = LearningEpisodeStore(tmp_path / "episodes.jsonl")
    by_id = {r.trade_id: r for r in records}
    diag_by_learning_id = {d.learning_id: d for d in diagnoses}
    actionable = [p for p in patterns if p.actionable]
    assert len(actionable) > 0
    for p in actionable:
        matching = [by_id[tid] for tid in p.trade_ids]
        ep = store.open_episode(p.pattern_id, [r.learning_id for r in matching], [diag_by_learning_id[r.learning_id].diagnosis_id for r in matching])
        assert ep.status == "PATTERN_LINKED" and ep.pattern_id == p.pattern_id
    assert len(store.all()) == len(actionable)  # every actionable pattern got its own distinct episode
