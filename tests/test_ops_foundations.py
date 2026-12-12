"""State codec, deterministic ids, secrets, repository state, audit log, health model (Phase 9 sections 6, 11-12, 15, 20, 35)."""

import json

import pandas as pd
import pytest

from apex.intraday.ids import deterministic_ids, new_id
from apex.intraday.portfolio_engine import ManifestRequiredError, PortfolioEngine
from apex.ops import secrets as sec
from apex.ops.audit import AuditEventType as A, OperationalAuditLog
from apex.ops.health import COMPONENTS, ComponentStatus as CS, HealthEventType as HE, HealthRegistry
from apex.ops.repo_state import CLEAN_HASH, RepoState, clean_state, get_repo_state
from apex.ops.state_codec import CodecError, decode, encode, roundtrip
from apex.research_lab.common import IntegrityError
from tests.ops_fixtures import TickClock
from tests.perf_sim import BEAR, START, Sim


# ------------------------------------------------------------------ codec
def _used_engine(tmp_path):
    sim = Sim(tmp_path)
    sim.cycle(START, {"SPY": 0.6, "TLT": -0.5}, {"SPY": 500.0, "TLT": 90.0})
    sim.cycle(START + pd.Timedelta(minutes=5), {"SPY": 0.6, "TLT": -0.5}, {"SPY": 500.0, "TLT": 90.0})
    sim.cycle(START + pd.Timedelta(days=1), {"SPY": (0.6, BEAR), "TLT": -0.5}, {"SPY": 510.0, "TLT": 88.0})
    return sim.engine


def test_the_whole_engine_graph_roundtrips_with_shared_references(tmp_path):
    e = _used_engine(tmp_path)
    r = decode(json.loads(json.dumps(encode(e))))
    assert r.ledger.cash == e.ledger.cash and r.ledger.positions == e.ledger.positions and len(r.order_history) == len(e.order_history) == 3
    assert r.entry_engine.ledger is r.ledger and r.exit_engine.ledger is r.ledger and r.entry_engine.position_registry is r.position_registry  # shared objects stay shared
    assert [p.ticker for p in r.position_registry.open_positions()] == [p.ticker for p in e.position_registry.open_positions()]
    assert encode(r) == encode(e)  # bit-for-bit identical state after a round trip


def test_enum_typed_fields_stay_enums_after_a_roundtrip(tmp_path):
    from apex.intraday.order import OrderStatus
    e = _used_engine(tmp_path)
    r = roundtrip(e)
    assert all(isinstance(o.status, OrderStatus) for o in r.order_history) and isinstance(r.risk_engine.is_halted, bool)
    st = r.signal_state_engine.current_state("SPY")
    from apex.intraday.position_state_machine import PositionState
    assert isinstance(st.position_state, PositionState)


def test_a_restored_engine_behaves_identically_to_the_original(tmp_path):
    e = _used_engine(tmp_path)
    r = roundtrip(e)
    from tests.perf_sim import market, obs
    t = START + pd.Timedelta(days=2)
    with deterministic_ids("x"):
        a = e.process_cycle([obs("TLT", -0.5, t)], {"TLT": market("TLT", 87.0, t)}, t)
    with deterministic_ids("x"):
        b = r.process_cycle([obs("TLT", -0.5, t)], {"TLT": market("TLT", 87.0, t)}, t)
    assert encode(e) == encode(r) and a.portfolio_state.equity == b.portfolio_state.equity


def test_codec_refuses_unknown_classes_and_callables():
    with pytest.raises(CodecError):
        encode(pd.DataFrame({"a": [1]}))  # a class outside the whitelist
    with pytest.raises(CodecError):
        encode(lambda: 1)
    evil = {"__obj__": "os:system", "id": 0, "state": {}}
    with pytest.raises(CodecError, match="not allowed"):
        decode(evil)
    with pytest.raises(CodecError, match="not allowed"):
        decode({"__obj__": "subprocess:Popen", "id": 0, "state": {}})
    with pytest.raises(CodecError):
        decode({"__enum__": "apex.intraday.order:PaperOrder", "v": "x"})


def test_codec_preserves_special_values():
    v = {"nan": float("nan"), "inf": float("inf"), "ts": pd.Timestamp("2024-01-01", tz="UTC"), "t": (1, 2), "s": {3, 1}, "n": None, 7: "int key"}
    out = decode(json.loads(json.dumps(encode(v))))
    assert out["nan"] != out["nan"] and out["inf"] == float("inf") and out["ts"] == v["ts"] and out["t"] == (1, 2) and out["s"] == {1, 3} and out[7] == "int key"


# ------------------------------------------------------------------ ids
def test_default_ids_are_random_and_deterministic_ids_repeat():
    assert new_id("fill") != new_id("fill")
    with deterministic_ids("ns"):
        a = [new_id("fill"), new_id("position")]
    with deterministic_ids("ns"):
        b = [new_id("fill"), new_id("position")]
    with deterministic_ids("other"):
        c = [new_id("fill"), new_id("position")]
    assert a == b and a != c and a[0] != a[1] and new_id("x") != new_id("x")  # generator is removed afterwards


def test_deterministic_ids_cannot_nest_and_release_on_error():
    with pytest.raises(RuntimeError):
        with deterministic_ids("a"):
            with deterministic_ids("b"):
                pass
    with pytest.raises(ValueError):
        with deterministic_ids("a"):
            raise ValueError
    assert new_id("z") != new_id("z")


def test_engine_requires_the_manifest_by_default():
    with pytest.raises(ManifestRequiredError, match="active frozen manifest"):
        PortfolioEngine(initial_cash=1000.0)
    assert PortfolioEngine(initial_cash=1000.0, allow_unmanifested=True).manifest_guard is None


# ------------------------------------------------------------------ secrets
def test_secret_status_never_reveals_values():
    env = {"K": "s3cr3t-value", "EMPTY": "  ", "URL": "not-a-url"}
    assert sec.secret_status("K", env) == "CONFIGURED" and sec.secret_status("EMPTY", env) == "MISSING" and sec.secret_status("NOPE", env) == "MISSING"
    assert sec.secret_status("URL", env, lambda v: v.startswith("http")) == "INVALID"


def test_redact_scrubs_secret_keys_values_urls_and_bearer_tokens():
    env = {"BASE44_WEBHOOK_API_KEY": "abcd1234efgh", "PLAIN": "hello"}
    text = "POST https://user:pw123@host.example/hook?token=zzz111&x=1 Authorization: Bearer abcdefgh12345 key abcd1234efgh"  # synthetic-secret: redaction fixture
    out = sec.redact({"api_key": "abcd1234efgh", "note": text, "nested": [{"password": "p"}], "ok": "hello"}, env)
    dumped = json.dumps(out)
    for secret in ("abcd1234efgh", "pw123", "zzz111", "abcdefgh12345"):
        assert secret not in dumped
    assert out["api_key"] == "[REDACTED]" and out["ok"] == "hello" and out["nested"][0]["password"] == "[REDACTED]"
    assert "CONFIGURED" in json.dumps(sec.redact({"api_key": "CONFIGURED"}, env))  # status words are not secrets


# ------------------------------------------------------------------ repo state
def _runner(**outputs):
    def run(args, cwd):
        key = " ".join(args)
        if key not in outputs:
            raise OSError("no git")
        return outputs[key]
    return run


def test_clean_repository_state(tmp_path):
    st = get_repo_state(tmp_path, _runner(**{"rev-parse HEAD": "abc123\n", "status --porcelain --untracked-files=all": ""}))
    assert st == RepoState("abc123", True, CLEAN_HASH, 0)


def test_dirty_repository_state_hashes_the_uncommitted_content(tmp_path):
    (tmp_path / "a.py").write_text("print(1)")
    git = _runner(**{"rev-parse HEAD": "abc\n", "status --porcelain --untracked-files=all": " M a.py\n?? b.py\n"})
    s1 = get_repo_state(tmp_path, git)
    (tmp_path / "a.py").write_text("print(2)")
    s2 = get_repo_state(tmp_path, git)
    assert not s1.working_tree_clean and s1.dirty_file_count == 2 and s1.uncommitted_file_hash != CLEAN_HASH and s1.uncommitted_file_hash != s2.uncommitted_file_hash
    assert s1.git_commit == "abc"


def test_unavailable_git_is_not_clean():
    st = get_repo_state(runner=_runner())
    assert st.git_commit == "UNKNOWN" and not st.working_tree_clean and "unavailable" in st.note


def test_real_repository_state_is_queryable():
    st = get_repo_state()
    assert len(st.git_commit) == 40 and isinstance(st.working_tree_clean, bool)


# ------------------------------------------------------------------ audit log
def test_audit_records_have_the_required_fields_and_chain(tmp_path):
    log = OperationalAuditLog(tmp_path / "a.jsonl", TickClock())
    r1 = log.record(A.SESSION_START, "session", "v9", {"session_id": "S1"}, "started")
    r2 = log.record(A.PAPER_ORDER, "entry_engine", "v9", {"session_id": "S1", "order_id": "O1"}, "FILLED")
    for f in ("timestamp", "event_type", "subsystem", "version", "ids", "seq", "hash", "prev_hash", "severity"):
        assert f in r1
    assert r2["prev_hash"] == r1["hash"] and log.verify_chain()
    assert [r["event_type"] for r in log.read(subsystem="entry_engine")] == ["PAPER_ORDER"] and len(log.read(A.SESSION_START)) == 1


def test_audit_log_detects_edits_and_deletions(tmp_path):
    p = tmp_path / "a.jsonl"
    log = OperationalAuditLog(p, TickClock())
    for i in range(3):
        log.record(A.HEARTBEAT, "s", "v", {"i": i})
    lines = p.read_text().splitlines()
    edited = json.loads(lines[1])
    edited["ids"]["i"] = 99
    p.write_text("\n".join([lines[0], json.dumps(edited), lines[2]]) + "\n")
    with pytest.raises(IntegrityError):
        log.verify_chain()
    p.write_text("\n".join([lines[0], lines[2]]) + "\n")  # a deleted record
    with pytest.raises(IntegrityError):
        log.verify_chain()


def test_audit_log_never_stores_secrets(tmp_path):
    env = {"BASE44_WEBHOOK_API_KEY": "topsecretvalue1"}
    log = OperationalAuditLog(tmp_path / "a.jsonl", TickClock(), env)
    log.record(A.BASE44_SYNC, "base44", "v", {"url": "https://h/x?token=abc12345"}, "failed with topsecretvalue1 in the message")  # synthetic-secret: redaction fixture
    assert "topsecretvalue1" not in (tmp_path / "a.jsonl").read_text() and "abc12345" not in (tmp_path / "a.jsonl").read_text()


def test_record_once_is_idempotent(tmp_path):
    log = OperationalAuditLog(tmp_path / "a.jsonl", TickClock())
    assert log.record_once(A.PAPER_FILL, "x", "v", {"fill_id": "F1"}) is not None
    assert log.record_once(A.PAPER_FILL, "x", "v", {"fill_id": "F1"}) is None and len(log.read()) == 1
    assert log.record_once(A.PAPER_FILL, "x", "v", {"fill_id": "F2"}) is not None


def test_all_required_audit_event_types_exist():
    need = {"SESSION_START", "SESSION_STOP", "MANIFEST_LOAD", "MANIFEST_FAILURE", "CONFIGURATION_LOAD", "MODEL_LOAD", "MARKET_DATA_OUTAGE", "RISK_HALT", "PAPER_ORDER", "PAPER_FILL",
            "POSITION_CHANGE", "RESEARCH_TASK", "EXPERIMENT_COMPLETED", "MODEL_VALIDATION", "PROMOTION_REQUEST", "PROMOTION_APPROVAL", "ROLLBACK", "BASE44_SYNC", "SYSTEM_FAILURE",
            "SYSTEM_RECOVERY"}
    assert need <= {e.value for e in A}


# ------------------------------------------------------------------ health
def _health(tmp_path, clock=None, **kw):
    return HealthRegistry(tmp_path / "h.jsonl", clock or TickClock(), **kw)


def test_all_fifteen_components_exist_with_the_required_fields(tmp_path):
    h = _health(tmp_path)
    assert set(COMPONENTS) == {"data_feed", "feature_engine", "signal_engine", "portfolio_engine", "entry_engine", "exit_engine", "execution_simulator", "research_worker", "research_queue",
                               "storage", "performance_engine", "reporting", "base44_sync", "active_manifest", "risk_engine"}
    snap = h.snapshot()
    assert set(snap) == set(COMPONENTS) and set(snap["data_feed"]) == {"status", "last_success", "last_error", "last_heartbeat", "version"}
    assert {s.value for s in CS} == {"HEALTHY", "DEGRADED", "STALE", "FAILED", "DISABLED"}


def test_failure_recovery_and_events(tmp_path):
    h = _health(tmp_path)
    h.report_success("data_feed")
    h.report_error("data_feed", "connection reset")
    assert h.status_of("data_feed") == CS.FAILED and h.component("data_feed").last_error == "connection reset"
    h.report_success("data_feed")
    assert h.status_of("data_feed") == CS.HEALTHY
    kinds = [e["event_type"] for e in h.events()]
    assert kinds == ["COMPONENT_HEALTH_CHANGED", "DATA_FEED_FAILURE", "COMPONENT_FAILURE", "COMPONENT_HEALTH_CHANGED", "COMPONENT_RECOVERED"]


@pytest.mark.parametrize("component,specific", [("storage", HE.STORAGE_FAILURE), ("active_manifest", HE.MANIFEST_FAILURE), ("research_worker", HE.RESEARCH_WORKER_FAILURE), ("data_feed", HE.DATA_FEED_FAILURE)])
def test_specific_failure_events(tmp_path, component, specific):
    h = _health(tmp_path)
    h.report_error(component, "boom")
    assert specific.value in [e["event_type"] for e in h.events()]


def test_degraded_status_and_views(tmp_path):
    h = _health(tmp_path)
    h.report_degraded("base44_sync", "slow")
    assert h.status_of("base44_sync") == CS.DEGRADED and h.degraded_components() == ["base44_sync"]
    h.disable("reporting", "off")
    h.report_error("reporting", "ignored")  # a disabled component does not change status
    assert h.status_of("reporting") == CS.DISABLED and "reporting" not in h.degraded_components()


def test_heartbeat_timeout_marks_stale_and_a_heartbeat_recovers(tmp_path):
    clock = TickClock()
    h = _health(tmp_path, clock, heartbeat_timeouts={"research_worker": 60.0})
    h.heartbeat("research_worker")
    assert h.check_heartbeats(pd.Timestamp(clock()) + pd.Timedelta(seconds=30)) == []
    assert h.check_heartbeats(pd.Timestamp(clock()) + pd.Timedelta(seconds=120)) == ["research_worker"]
    assert h.status_of("research_worker") == CS.STALE and HE.HEARTBEAT_MISSED.value in [e["event_type"] for e in h.events()]
    assert h.check_heartbeats(pd.Timestamp(clock()) + pd.Timedelta(seconds=500)) == []  # not re-flagged
    h.heartbeat("research_worker")
    assert h.status_of("research_worker") == CS.HEALTHY and HE.COMPONENT_RECOVERED.value in [e["event_type"] for e in h.events()]


def test_components_without_heartbeats_are_not_marked_stale(tmp_path):
    h = _health(tmp_path, heartbeat_timeouts={"research_worker": 1.0})
    assert h.check_heartbeats(pd.Timestamp("2030-01-01", tz="UTC")) == []


def test_health_state_survives_restart_and_events_are_append_only(tmp_path):
    h = _health(tmp_path)
    h.report_success("storage")
    h.report_error("data_feed", "down")
    h.heartbeat("research_worker")
    again = _health(tmp_path)
    assert again.status_of("data_feed") == CS.FAILED and again.component("storage").last_success and again.component("research_worker").last_heartbeat
    n = len((tmp_path / "h.jsonl").read_text().splitlines())
    again.report_success("data_feed")
    assert len((tmp_path / "h.jsonl").read_text().splitlines()) > n


def test_health_errors_are_redacted(tmp_path):
    h = _health(tmp_path, env={"BASE44_WEBHOOK_API_KEY": "supersecret99"})
    h.report_error("base44_sync", "auth failed for supersecret99")
    assert "supersecret99" not in (tmp_path / "h.jsonl").read_text() and "supersecret99" not in json.dumps(h.snapshot())


def test_unknown_component_is_an_error(tmp_path):
    with pytest.raises(KeyError):
        _health(tmp_path).report_success("nope")


def test_clean_state_helper():
    assert clean_state("x").working_tree_clean
