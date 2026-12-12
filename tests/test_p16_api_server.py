"""Phase 16.1-16.2 -- the local read-only APEX API. Fincept itself is explicitly out of scope for this pass; these
tests prove the API is genuinely read-only end to end, which is the part of section 16.8 ("Fincept cannot mutate
source-of-truth state") that does not actually require Fincept to verify."""

import hashlib
import http.client
import json
from pathlib import Path

import pytest

from apex.quant.api_server import ROUTES, ApexApiServer, ApiError, route
from tests.p10_fixtures import make_env, new_system, run_sessions

ROOT = Path(__file__).resolve().parents[1]


def _session(tmp_path, sessions=1):
    ops, market = make_env(tmp_path, sessions)
    system = new_system(ops, market)
    reps = run_sessions(system, market, sessions)
    return ops, market, reps


def _hash_tree(root: Path) -> dict:
    out = {}
    for p in sorted(root.rglob("*")):
        if p.is_file():
            out[str(p.relative_to(root))] = hashlib.sha256(p.read_bytes()).hexdigest()
    return out


def _get(ops, endpoint: str, **query) -> dict:
    q = {k: [v] if not isinstance(v, list) else v for k, v in query.items()}
    return route(ops, f"/api/v1/apex/{endpoint}", q)


# ================================================================== envelope / routing
def test_every_response_carries_the_required_envelope_fields(tmp_path):
    ops, market, reps = _session(tmp_path)
    for f in ("timestamp", "system_version", "strategy_version", "data_period", "reporting_category", "data"):
        assert f in _get(ops, "status")

    for endpoint in ROUTES:
        body = _get(ops, endpoint, session_id=reps[0].session_id, ticker=market.tickers[0])
        for f in ("timestamp", "system_version", "strategy_version", "data_period", "reporting_category", "data"):
            assert f in body, (endpoint, f)


def test_an_unknown_route_or_endpoint_is_a_404(tmp_path):
    ops, market, reps = _session(tmp_path)
    with pytest.raises(ApiError) as exc:
        route(ops, "/api/v1/apex/not_a_real_endpoint", {})
    assert exc.value.status == 404
    with pytest.raises(ApiError):
        route(ops, "/api/v2/apex/status", {})
    with pytest.raises(ApiError):
        route(ops, "/wrong/prefix", {})


def test_every_endpoint_in_the_section_161_list_is_present():
    """Section 16.1 says 'at minimum provide' -- a later phase (17) legitimately adds more routes to the same table, so
    this is a subset check, not an exact one."""
    required = {"status", "session", "portfolio", "positions", "trades", "signals", "regimes", "performance", "attribution", "research", "experiments",
               "drift", "governance", "health"}
    assert required <= set(ROUTES)


# ================================================================== per-endpoint content, on real data
def test_status_reflects_the_real_session(tmp_path):
    ops, market, reps = _session(tmp_path)
    body = _get(ops, "status")
    assert body["data"]["paper_session"]["session_id"] == reps[0].session_id


def test_session_endpoint_returns_the_real_state_and_404s_for_a_bad_id(tmp_path):
    ops, market, reps = _session(tmp_path)
    body = _get(ops, "session", session_id=reps[0].session_id)
    assert body["data"]["state"] == "CLOSED"
    with pytest.raises(ApiError) as exc:
        _get(ops, "session", session_id="SES-NEVERRAN")
    assert exc.value.status == 404


def test_portfolio_and_positions_reflect_the_real_stores(tmp_path):
    ops, market, reps = _session(tmp_path)
    sid = reps[0].session_id
    port = _get(ops, "portfolio", session_id=sid)
    assert "equity" in port["data"] and "cash" in port["data"]
    positions = _get(ops, "positions", session_id=sid)
    assert isinstance(positions["data"], list)


def test_experiments_endpoint_lists_and_looks_up_by_id(tmp_path):
    ops, market, reps = _session(tmp_path)
    all_body = _get(ops, "experiments")
    assert all_body["data"] == []  # nothing preregistered yet in this fresh home
    missing = _get(ops, "experiments", experiment_id="EXP-doesnotexist")
    assert missing["data"] is None


def test_governance_endpoint_reports_the_real_active_manifest(tmp_path):
    ops, market, reps = _session(tmp_path)
    body = _get(ops, "governance")
    assert body["data"]["active_manifest"]["strategy_id"] == "APEX-V1"
    assert isinstance(body["data"]["activation_history"], list) and body["data"]["activation_history"]


def test_signals_requires_no_ticker_and_regimes_requires_one(tmp_path):
    ops, market, reps = _session(tmp_path)
    sig = _get(ops, "signals", session_id=reps[0].session_id)
    assert isinstance(sig["data"], list)
    with pytest.raises(ApiError, match="ticker is required"):
        route(ops, "/api/v1/apex/regimes", {})


# ================================================================== read-only proof (the behavioral isolation guarantee)
def test_hitting_every_endpoint_changes_nothing_on_disk(tmp_path):
    ops, market, reps = _session(tmp_path)
    sid, tk = reps[0].session_id, market.tickers[0]
    before = _hash_tree(ops.root)
    for endpoint in ROUTES:
        try:
            _get(ops, endpoint, session_id=sid, ticker=tk, experiment_id="EXP-x")
        except ApiError:
            pass  # a 404/400 is a legitimate response; it must still touch nothing
    after = _hash_tree(ops.root)
    assert before == after


def test_only_get_is_supported_at_the_http_layer(tmp_path):
    ops, market, reps = _session(tmp_path)
    server = ApexApiServer(ops, port=0)
    import threading
    t = threading.Thread(target=server.serve_forever, daemon=True)
    t.start()
    try:
        conn = http.client.HTTPConnection("127.0.0.1", server.port, timeout=5)
        conn.request("GET", "/api/v1/apex/status")
        r = conn.getresponse()
        body = json.loads(r.read())
        assert r.status == 200 and body["data"]["system_version"]

        conn.request("POST", "/api/v1/apex/status", body=b"{}")
        r2 = conn.getresponse()
        r2.read()
        assert r2.status == 405
    finally:
        server.shutdown()
        t.join(timeout=5)


def test_the_http_server_only_binds_to_localhost(tmp_path):
    ops, market, reps = _session(tmp_path)
    server = ApexApiServer(ops, host="127.0.0.1", port=0)
    try:
        assert server._httpd.server_address[0] == "127.0.0.1"
    finally:
        server.shutdown()
