"""Phase 16.1-16.2 -- a local, read-only APEX API. No Fincept integration is built (explicitly out of scope for this
pass); this is a general local API any future terminal or dashboard could read, with nothing Fincept-specific in it.

APEX remains the source of truth (section 16.8): every handler is a GET-only read of an EXISTING store or an existing,
already-computed structure (`apex.ops.status.build_system_status`, `apex.quant.research_council.ResearchTools`, the
governance registries) -- nothing here computes a new number, and nothing here can mutate state. Unlike the Phase
12-15 modules, this one is DELIBERATELY allowed to read paper/session state (that is its whole purpose, matching the
request's own architecture: "APEX API -> APEX CORE (Portfolio / Signals / Research / Performance / Governance)"); what
must never happen is a WRITE, and `tests/test_p16_api_server.py` proves that concretely by hashing every file under
the deployment root before and after hitting every endpoint and asserting nothing changed -- a behavioral proof, not
just an import-closure one, because this module's job requires broad read access an import-closure check would have
to allow anyway.

Uses only the standard library (`http.server`): no new dependency was added for a single local, single-user, read-only
API. `route()` is the pure, dependency-free core -- it takes an ops context, a path and a query dict and returns the
response body; the tiny `BaseHTTPRequestHandler` subclass is just a thin adapter so the same logic can be tested
without ever opening a socket, and used for real when a server is actually wanted.
"""

from __future__ import annotations

import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Callable
from urllib.parse import parse_qs, urlparse

import pandas as pd

from apex.ops.context import SYSTEM_VERSION
from apex.ops.session import SessionStore, read_current_pointer
from apex.ops.status import build_system_status
from apex.quant.research_council import ResearchTools
from apex.research_lab.common import JsonlStore, to_plain

API_VERSION = "v1"
STRATEGY_ID = "APEX-V1"


class ApiError(Exception):
    def __init__(self, status: int, message: str) -> None:
        super().__init__(message)
        self.status = status


def _current_session_id(ops: Any, query: dict) -> str | None:
    given = query.get("session_id", [None])[0]
    return given or read_current_pointer(ops.paper_dir)


def _require_session(ops: Any, query: dict) -> str:
    sid = _current_session_id(ops, query)
    if sid is None:
        raise ApiError(404, "no session_id given and no current session pointer exists")
    return sid


def _envelope(ops: Any, data: Any, data_period: str | None = None, reporting_category: str = "SYSTEM") -> dict:
    m = ops.gov.manifests.load_active(STRATEGY_ID)
    return {"timestamp": pd.Timestamp(ops.clock()).isoformat(), "system_version": SYSTEM_VERSION, "strategy_version": m.strategy_version if m else None,
           "data_period": data_period, "reporting_category": reporting_category, "data": to_plain(data)}


# ---------------------------------------------------------------------------------------------------------- handlers
def h_status(ops: Any, query: dict) -> dict:
    return _envelope(ops, build_system_status(ops))


def h_session(ops: Any, query: dict) -> dict:
    sid = _require_session(ops, query)
    st = SessionStore(ops.paper_dir, sid).read_state()
    if st is None:
        raise ApiError(404, f"no session state for {sid}")
    return _envelope(ops, st, reporting_category=st.get("manifest", {}).get("period_type", "ACTIVE_PAPER"))


def h_portfolio(ops: Any, query: dict) -> dict:
    sid = _require_session(ops, query)
    tools = ResearchTools(ops, ops.clock)
    return _envelope(ops, tools.get_portfolio_snapshot(sid).result)


def h_positions(ops: Any, query: dict) -> dict:
    sid = _require_session(ops, query)
    tools = ResearchTools(ops, ops.clock)
    tickers = query.get("ticker", [])
    if tickers:
        out = [tools.get_position(sid, tk).result for tk in tickers]
    else:
        p = ops.paper_dir / "stores" / "position_snapshots.csv"
        out = []
        if p.exists():
            import pandas as _pd
            df = _pd.read_csv(p)
            mine = df[df.get("prov_session_id") == sid] if "prov_session_id" in df.columns else df.iloc[0:0]
            last_ts = mine["timestamp"].max() if len(mine) else None
            out = mine[mine["timestamp"] == last_ts].to_dict("records") if last_ts is not None else []
    return _envelope(ops, [o for o in out if o])


def h_trades(ops: Any, query: dict) -> dict:
    sid = _require_session(ops, query)
    return _envelope(ops, ResearchTools(ops, ops.clock).get_trade_history(sid).result)


def h_signals(ops: Any, query: dict) -> dict:
    sid = _require_session(ops, query)
    tools = ResearchTools(ops, ops.clock)
    tickers = query.get("ticker", [])
    if not tickers:
        rows = [r for r in JsonlStore(ops.root / "prospective" / "drift_observations.jsonl").read_all() if r.get("session_id") == sid] \
            if (ops.root / "prospective" / "drift_observations.jsonl").exists() else []
        tickers = sorted({r["ticker"] for r in rows})
    out = [tools.get_market_data(sid, tk).result for tk in tickers]
    return _envelope(ops, [o for o in out if o])


def h_regimes(ops: Any, query: dict) -> dict:
    tickers = query.get("ticker", [])
    if not tickers:
        raise ApiError(400, "ticker is required")
    tools = ResearchTools(ops, ops.clock)
    return _envelope(ops, {tk: tools.get_regime_history(tk).result for tk in tickers})


def h_performance(ops: Any, query: dict) -> dict:
    sid = _require_session(ops, query)
    row = ResearchTools(ops, ops.clock).get_performance(sid).result
    return _envelope(ops, row, data_period=row.get("date") if row else None,
                     reporting_category=(row or {}).get("period_type", "ACTIVE_PAPER"))


def h_attribution(ops: Any, query: dict) -> dict:
    sid = _require_session(ops, query)
    return _envelope(ops, ResearchTools(ops, ops.clock).get_evidence(sid, "attribution.json").result)


def h_research(ops: Any, query: dict) -> dict:
    events = JsonlStore(ops.gov.root / "research_events.jsonl").read_all() if (ops.gov.root / "research_events.jsonl").exists() else []
    queue = JsonlStore(ops.gov.root / "research_queue.jsonl").read_all() if (ops.gov.root / "research_queue.jsonl").exists() else []
    return _envelope(ops, {"research_events": events, "research_queue": queue}, reporting_category="RESEARCH")


def h_experiments(ops: Any, query: dict) -> dict:
    eid = query.get("experiment_id", [None])[0]
    if eid:
        try:
            data = to_plain(ops.gov.experiments.get(eid))
        except Exception:  # noqa: BLE001 -- "no such experiment" is a real answer, not a server error
            data = None
    else:
        data = [to_plain(e) for e in ops.gov.experiments.all()]
    return _envelope(ops, data, reporting_category="RESEARCH")


def h_drift(ops: Any, query: dict) -> dict:
    return _envelope(ops, ResearchTools(ops, ops.clock).get_drift_events().result, reporting_category="RESEARCH")


def h_governance(ops: Any, query: dict) -> dict:
    manifest = ops.gov.manifests.load_active(STRATEGY_ID)
    history = [to_plain(r) for r in ops.gov.manifests.history(STRATEGY_ID)]
    versions = [to_plain(v) for v in ops.gov.versions.all()]
    return _envelope(ops, {"active_manifest": to_plain(manifest) if manifest else None, "activation_history": history, "model_versions": versions},
                     reporting_category="GOVERNANCE")


def h_health(ops: Any, query: dict) -> dict:
    return _envelope(ops, ops.health.snapshot(), reporting_category="SYSTEM")


# ---------------------------------------------------------------------------------------------------------- Phase 17 additions (section 28)
def h_events(ops: Any, query: dict) -> dict:
    """The Phase 17 live-projected event log for one session (`session_id` required) -- read-only, the same file
    `apex.quant.integration.Phase17Integration.events` appends to."""
    sid = _require_session(ops, query)
    p = ops.root / "prospective" / "events" / f"{sid}.jsonl"
    rows = JsonlStore(p).read_all() if p.exists() else []
    return _envelope(ops, rows, reporting_category="RESEARCH")


def h_target_weights(ops: Any, query: dict) -> dict:
    sid = _current_session_id(ops, query)
    p = ops.root / "prospective" / "target_weight_shadow.jsonl"
    rows = JsonlStore(p).read_all() if p.exists() else []
    if sid is not None:
        rows = [r for r in rows if r.get("session_id") == sid]
    return _envelope(ops, rows, reporting_category="RESEARCH")


def h_research_cases(ops: Any, query: dict) -> dict:
    case_id = query.get("case_id", [None])[0]
    p = ops.root / "prospective" / "research_cases.jsonl"
    from apex.quant.research_case import ResearchCaseStore
    store = ResearchCaseStore(p)
    if case_id:
        c = store.get(case_id)
        data = to_plain(c) if c is not None else None
    else:
        data = [to_plain(c) for c in store.all()]
    return _envelope(ops, data, reporting_category="RESEARCH")


def h_research_queue(ops: Any, query: dict) -> dict:
    p = ops.gov.root / "research_queue.jsonl"
    return _envelope(ops, JsonlStore(p).read_all() if p.exists() else [], reporting_category="RESEARCH")


ROUTES: dict[str, Callable[[Any, dict], dict]] = {
    "status": h_status, "session": h_session, "portfolio": h_portfolio, "positions": h_positions, "trades": h_trades, "signals": h_signals,
    "regimes": h_regimes, "performance": h_performance, "attribution": h_attribution, "research": h_research, "experiments": h_experiments,
    "drift": h_drift, "governance": h_governance, "health": h_health,
    "events": h_events, "target-weights": h_target_weights, "research-cases": h_research_cases, "research-queue": h_research_queue,
}


def route(ops: Any, path: str, query: dict) -> dict:
    """The pure core: `path` like `/api/v1/apex/status`, `query` a `urllib.parse.parse_qs`-shaped dict. Every response
    carries the versioned envelope (timestamp / system_version / strategy_version / data_period / reporting_category)."""
    parts = [p for p in path.split("/") if p]
    if len(parts) != 4 or parts[0] != "api" or parts[1] != API_VERSION or parts[2] != "apex":
        raise ApiError(404, f"unknown route {path!r}; expected /api/{API_VERSION}/apex/<endpoint>")
    endpoint = parts[3]
    handler = ROUTES.get(endpoint)
    if handler is None:
        raise ApiError(404, f"unknown endpoint {endpoint!r}; known endpoints are {sorted(ROUTES)}")
    return handler(ops, query)


class _Handler(BaseHTTPRequestHandler):
    ops: Any = None  # set by ApexApiServer before serving

    def _write(self, status: int, body: dict) -> None:
        payload = json.dumps(body).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    def do_GET(self) -> None:  # noqa: N802 -- http.server's own required method name
        parsed = urlparse(self.path)
        try:
            body = route(self.ops, parsed.path, parse_qs(parsed.query))
            self._write(200, body)
        except ApiError as exc:
            self._write(exc.status, {"error": str(exc)})

    def _refuse_write(self) -> None:
        self._write(405, {"error": "this API is read-only; only GET is supported"})

    do_POST = do_PUT = do_PATCH = do_DELETE = _refuse_write  # noqa: N815 -- http.server's own method-name convention

    def log_message(self, fmt: str, *args: Any) -> None:  # silence default stderr logging; callers can add their own if wanted
        pass


class ApexApiServer:
    """A local-only (127.0.0.1) HTTP server. Not started automatically anywhere; a caller (a script, a notebook, a
    future terminal integration) opts in explicitly."""

    def __init__(self, ops: Any, host: str = "127.0.0.1", port: int = 0) -> None:
        handler = type("BoundHandler", (_Handler,), {"ops": ops})
        self._httpd = ThreadingHTTPServer((host, port), handler)
        self._serving = False

    @property
    def port(self) -> int:
        return self._httpd.server_address[1]

    def serve_forever(self) -> None:
        self._serving = True
        self._httpd.serve_forever()

    def shutdown(self) -> None:
        """Safe whether or not `serve_forever` ever actually ran: `BaseServer.shutdown()` blocks forever waiting for a
        serving loop to notice a shutdown request that a server which was never started will never make."""
        if self._serving:
            self._httpd.shutdown()
        self._httpd.server_close()
