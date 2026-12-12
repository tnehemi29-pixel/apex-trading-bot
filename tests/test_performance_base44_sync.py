"""Base44 structured performance sync (spec section 27): fake transport,
bounded retry, never blocks or raises, dedicated endpoint only."""

import json
import threading

import pytest

from apex.performance.base44_sync import (
    PERFORMANCE_WEBHOOK_URL_ENV, SCHEMA_VERSION, PerformanceSyncer, RetryPolicy, build_performance_payload, default_transport,
)
from tests.perf_frames import evaluate, golden_frames


class Resp:
    def __init__(self, code):
        self.status_code = code


class FakeTransport:
    def __init__(self, *outcomes):
        self.outcomes = list(outcomes)
        self.calls = []

    def __call__(self, payload):
        self.calls.append(payload)
        outcome = self.outcomes.pop(0) if self.outcomes else Resp(200)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome


@pytest.fixture(scope="module")
def res():
    return evaluate(golden_frames())


@pytest.fixture(scope="module")
def payload(res):
    return build_performance_payload(res, "2024-06-12")


def _syncer(transport, sleeps=None, **kw):
    log = sleeps if sleeps is not None else []
    return PerformanceSyncer(transport, RetryPolicy(max_attempts=3, base_delay_seconds=1.0, max_delay_seconds=2.0), sleep=log.append, **kw), log


# ------------------------------------------------------------ payload
def test_payload_is_labeled_simulated_and_json_safe(payload):
    json.dumps(payload, allow_nan=False)
    assert payload["schema_version"] == SCHEMA_VERSION and payload["simulated"] is True and payload["source"] == "APEX-INTRADAY-V1"
    assert payload["idempotency_key"].startswith("golden:2024-06-12:")


def test_payload_contains_every_structured_record_type(payload):
    for key in ("portfolio_snapshot", "performance_metrics", "trade_attribution", "strategy_attribution", "asset_attribution",
                "asset_class_attribution", "regime_attribution", "risk_events", "daily_report", "cost_summary", "reconciliation", "provenance"):
        assert key in payload, key
    snap = payload["portfolio_snapshot"]
    assert snap["equity"] == pytest.approx(100_335.10) and snap["daily_pnl"] == pytest.approx(-25.50) and snap["open_position_count"] == 1
    assert [t["ticker"] for t in payload["trade_attribution"]] == ["SPY"]  # only trades closed that day
    assert payload["trade_attribution"][0]["net_pnl"] == pytest.approx(949.5)
    assert {r["group"] for r in payload["asset_attribution"]} >= {"SPY", "IWM", "TLT"}


def test_payload_marks_unavailable_metrics_with_null_and_status(payload):
    m = payload["performance_metrics"]["sharpe_ratio"]
    assert m["value"] is not None  # LOW_CFG has 5 observations; the golden portfolio has 6 days
    strict = build_performance_payload(evaluate(golden_frames(), __import__("apex.performance.common", fromlist=["PerformanceConfig"]).PerformanceConfig()), "2024-06-12")
    s = strict["performance_metrics"]["sharpe_ratio"]
    assert s["value"] is None and s["status"] == "INSUFFICIENT_DATA"


def test_payload_numbers_reconcile_to_the_result(res, payload):
    assert payload["cost_summary"]["net_pnl"] == pytest.approx(res.costs.overall.net_pnl)
    assert sum(r["net_pnl"] for r in payload["strategy_attribution"]) == pytest.approx(payload["reconciliation"]["portfolio_total_pnl"])
    assert payload["reconciliation"]["reconciles"] is True and payload["integrity_ok"] is True


def test_payload_for_a_day_without_a_snapshot_has_a_null_snapshot_not_zeros(res):
    p = build_performance_payload(res, "2024-06-15")
    assert p["portfolio_snapshot"] is None and p["daily_report"]["structured"]["available"] is False


def test_payload_is_deterministic(res):
    assert build_performance_payload(res, "2024-06-13") == build_performance_payload(res, "2024-06-13")


# ------------------------------------------------------------ retry policy
def test_success_on_first_attempt():
    t = FakeTransport(Resp(200))
    s, sleeps = _syncer(t)
    r = s.sync({"a": 1})
    assert (r.status, r.attempts, r.http_status) == ("SYNCED", 1, 200) and sleeps == [] and len(t.calls) == 1


def test_retries_5xx_with_capped_exponential_backoff_then_succeeds():
    t = FakeTransport(Resp(503), Resp(500), Resp(200))
    s, sleeps = _syncer(t)
    r = s.sync({"a": 1})
    assert (r.status, r.attempts) == ("SYNCED", 3) and sleeps == [1.0, 2.0]


def test_gives_up_after_the_bounded_number_of_attempts_without_raising(tmp_path):
    t = FakeTransport(Resp(500), Resp(500), Resp(500), Resp(200))  # the 4th (would-be success) must never be requested
    s, sleeps = _syncer(t, outbox_path=tmp_path / "outbox.jsonl")
    r = s.sync({"a": 1})
    assert (r.status, r.attempts, r.http_status) == ("FAILED", 3, 500) and len(t.calls) == 3 and len(sleeps) == 2
    assert (tmp_path / "outbox.jsonl").read_text().strip() == json.dumps({"a": 1})  # kept locally for a later bounded retry


def test_network_errors_are_retried_and_never_propagate():
    t = FakeTransport(ConnectionError("down"), TimeoutError("slow"), Resp(200))
    s, _ = _syncer(t)
    assert s.sync({"a": 1}).status == "SYNCED"
    t2 = FakeTransport(ConnectionError("down"), ConnectionError("down"), ConnectionError("down"))
    r = _syncer(t2)[0].sync({"a": 1})
    assert r.status == "FAILED" and "ConnectionError" in r.error and r.attempts == 3


def test_429_is_retried_but_other_4xx_are_permanent():
    assert _syncer(FakeTransport(Resp(429), Resp(200)))[0].sync({}).attempts == 2
    t = FakeTransport(Resp(400), Resp(200))
    r = _syncer(t)[0].sync({})
    assert (r.status, r.attempts, r.http_status) == ("FAILED", 1, 400) and len(t.calls) == 1


def test_transport_that_explodes_in_an_unexpected_way_still_does_not_raise():
    class Bad:
        def __call__(self, payload):
            raise KeyboardInterrupt if False else RuntimeError("boom")
    r = _syncer(Bad())[0].sync({})
    assert r.status == "FAILED"


def test_outbox_retry_resends_and_clears_successes(tmp_path):
    outbox = tmp_path / "outbox.jsonl"
    down, _ = _syncer(FakeTransport(*([Resp(503)] * 3)), outbox_path=outbox)
    down.sync({"k": 1})
    assert len(outbox.read_text().splitlines()) == 1
    up_transport = FakeTransport(Resp(200))
    up, _ = _syncer(up_transport, outbox_path=outbox)
    results = up.retry_outbox()
    assert [r.status for r in results] == ["SYNCED"] and up_transport.calls == [{"k": 1}] and outbox.read_text() == ""


def test_background_sync_does_not_block_the_caller():
    gate, done = threading.Event(), threading.Event()

    def slow(payload):
        gate.wait(timeout=5)
        return Resp(200)

    s = PerformanceSyncer(slow, RetryPolicy(max_attempts=1))
    seen = []
    t = s.sync_in_background({"a": 1}, on_done=lambda r: (seen.append(r), done.set()))
    assert t.is_alive() and seen == []  # the caller got control back immediately while the "dashboard" is still slow
    gate.set()
    assert done.wait(timeout=5) and seen[0].status == "SYNCED"


# ------------------------------------------------------------ dedicated endpoint / configuration
def test_unconfigured_sync_reports_not_configured_and_does_nothing(monkeypatch):
    for var in (PERFORMANCE_WEBHOOK_URL_ENV, "BASE44_WEBHOOK_URL", "BASE44_WEBHOOK_API_KEY"):
        monkeypatch.delenv(var, raising=False)
    r = PerformanceSyncer(default_transport(), RetryPolicy(max_attempts=3), sleep=lambda s: None).sync({"a": 1})
    assert (r.status, r.attempts) == ("NOT_CONFIGURED", 1)


def test_never_falls_back_to_the_v1_real_account_endpoint(monkeypatch):
    monkeypatch.delenv(PERFORMANCE_WEBHOOK_URL_ENV, raising=False)
    monkeypatch.setenv("BASE44_WEBHOOK_URL", "https://example.invalid/ingestApexPortfolio")  # V1's endpoint IS configured
    monkeypatch.setenv("BASE44_WEBHOOK_API_KEY", "secret")
    import requests
    monkeypatch.setattr(requests, "post", lambda *a, **k: pytest.fail("must not post to the V1 endpoint"))
    assert PerformanceSyncer(default_transport(), sleep=lambda s: None).sync({"a": 1}).status == "NOT_CONFIGURED"


def test_default_transport_posts_to_the_dedicated_url_with_shared_auth_and_bounded_timeout(monkeypatch):
    monkeypatch.setenv(PERFORMANCE_WEBHOOK_URL_ENV, "https://example.invalid/apex-performance")
    monkeypatch.setenv("BASE44_WEBHOOK_API_KEY", "s3cret")
    monkeypatch.delenv("BASE44_AUTH_HEADER", raising=False)
    monkeypatch.delenv("BASE44_AUTH_SCHEME", raising=False)
    seen = {}
    import requests

    def fake_post(url, json=None, headers=None, timeout=None):
        seen.update(url=url, json=json, headers=headers, timeout=timeout)
        return Resp(200)

    monkeypatch.setattr(requests, "post", fake_post)
    r = PerformanceSyncer(default_transport(RetryPolicy(request_timeout_seconds=4.0))).sync({"x": 1})
    assert r.status == "SYNCED" and seen["url"] == "https://example.invalid/apex-performance" and seen["timeout"] == 4.0
    assert seen["headers"]["Authorization"] == "Bearer s3cret" and seen["json"] == {"x": 1}
    assert "s3cret" not in repr(r)  # the secret never appears in a result object


def test_sync_failure_never_affects_local_evaluation(res):
    before = res.metrics["total_return"].value
    _syncer(FakeTransport(ConnectionError("down"), ConnectionError("down"), ConnectionError("down")))[0].sync(build_performance_payload(res, "2024-06-12"))
    assert res.metrics["total_return"].value == before  # the source-of-truth result is untouched by a failed sync


def test_performance_module_does_not_import_the_v1_daily_job_or_a_broker():
    import ast
    import pathlib
    root = pathlib.Path("apex/performance")
    forbidden = ("alpaca", "scripts.prospective_daily_job", "apex.execution.broker")
    for path in root.glob("*.py"):
        for node in ast.walk(ast.parse(path.read_text())):
            names = [a.name for a in node.names] if isinstance(node, ast.Import) else ([node.module or ""] if isinstance(node, ast.ImportFrom) else [])
            for n in names:
                assert not any(n == f or n.startswith(f + ".") or n.split(".")[0] == f for f in forbidden), (path.name, n)
