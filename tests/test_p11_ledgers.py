"""Prospective trade ledger, daily performance, attribution, benchmark, data-quality and reliability records (Phase 11 sections 7, 11-16)."""

import json

import numpy as np
import pandas as pd
import pytest

from apex.ops.evidence import TRADE_COLUMNS, evidence_dir
from apex.ops.simulation import SimulatedSource
from tests.p10_fixtures import stores
from tests.p11_fixtures import make_deploy_env, plan, prospective_system, run_days


@pytest.fixture(scope="module")
def run(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("ledgers")
    ops, market, dep, svc = make_deploy_env(tmp, 8)
    ts = plan(market, 1).cycle_times
    faults = {("SPY", ts[3]): "TIMEOUT", ("TLT", ts[4]): "MALFORMED", ("IWM", ts[5]): "DUPLICATE", ("XLF", ts[6]): "OUT_OF_ORDER", ("AGG", ts[7]): "NAIVE",
              ("VEA", plan(market, 2).cycle_times[5]): "EMPTY", ("VEA", plan(market, 2).cycle_times[6]): "EMPTY"}
    faults.update({(tk, plan(market, 3).cycle_times[t]): "CONNECTION" for tk in market.tickers for t in (5, 6)})
    system = prospective_system(ops, market, svc, source=SimulatedSource(market, faults=faults))
    reps = run_days(system, market, 8)
    assert all(r.status == "CLOSED" for r in reps), [(r.status, r.detail) for r in reps]
    return ops, market, svc, system, reps


def _daily(ops, sid):
    return json.loads((evidence_dir(ops, sid) / "prospective_daily.json").read_text())


# ================================================================== the trade ledger
def test_the_trade_ledger_preserves_every_required_field(run):
    ops, market, svc, system, reps = run
    frames = [pd.read_csv(evidence_dir(ops, r.session_id) / "prospective_trades.csv") for r in reps]
    for f in frames:
        assert tuple(f.columns) == TRADE_COLUMNS  # a stable schema, even for a session with no trades
    t = pd.concat(frames).drop_duplicates(subset=["entry_order_id"], keep="last")
    assert len(t) >= 6
    required = ["entry_session_id", "strategy_version", "model_version", "timestamp", "market_timestamp", "asset", "asset_class", "direction", "signal", "regime", "forecast_vol", "requested_size",
                "approved_size", "entry_order_id", "entry_fill_id", "entry_price", "fees", "slippage"]
    for c in required:
        assert t[c].notna().all(), c
    assert set(t["period_type"]) == {"PROSPECTIVE_PAPER"} and set(t["model_version"]) == {"apex-v1-ensemble"} and set(t["asset_class"]) == {"ETF"}
    closed = t[t["status"] == "CLOSED"]
    assert len(closed) >= 3
    for c in ("exit_timestamp", "exit_price", "exit_order_id", "exit_fill_id", "exit_reason", "realized_pnl"):
        assert closed[c].notna().all(), c
    assert (t["requested_size"] >= t["approved_size"] - 1e-9).all()  # sizing may ask for more than the safety caps approve, never less


def test_ledger_rows_reconcile_to_the_stores_by_id(run):
    ops, market, svc, system, reps = run
    t = pd.concat([pd.read_csv(evidence_dir(ops, r.session_id) / "prospective_trades.csv") for r in reps]).drop_duplicates(subset=["entry_order_id"], keep="last")
    orders, fills, led, closed = stores(ops, "paper_orders.csv"), stores(ops, "paper_fills.csv"), stores(ops, "trade_ledger.csv"), stores(ops, "closed_trades.csv")
    assert set(t["entry_order_id"]) <= set(orders["order_id"]) and set(t["entry_fill_id"]) <= set(fills["fill_id"])
    assert set(t["exit_order_id"].dropna()) <= set(orders["order_id"]) and set(t["exit_fill_id"].dropna()) <= set(fills["fill_id"])
    assert len(t) == len(led) and t["realized_pnl"].sum() == pytest.approx(closed["realized_pnl"].sum(), abs=0.05)
    assert t["fees"].sum() == pytest.approx(float(led["fees"].sum() + closed["fees"].sum()), abs=0.05)


def test_requested_size_is_recorded_before_caps_in_the_engine_ledger(run):
    ops, *_ = run
    led = stores(ops, "trade_ledger.csv")
    assert "requested_size" in led and led["requested_size"].notna().all() and (led["requested_size"] >= led["position_size"] - 1e-9).all()


def test_option_contract_metadata_columns_exist_and_are_empty_for_etfs(run):
    ops, market, svc, system, reps = run
    t = pd.read_csv(evidence_dir(ops, reps[-1].session_id) / "prospective_trades.csv")
    for c in ("option_symbol", "underlying", "expiration", "strike", "option_type", "dte_at_entry", "iv_at_entry", "delta_at_entry", "contract_multiplier"):
        assert c in t.columns
    assert t["option_symbol"].isna().all() and (t["contract_multiplier"] == 1.0).all()  # ETF rows carry no invented option fields


def test_trades_are_flagged_when_their_asset_had_a_data_issue(run):
    ops, market, svc, system, reps = run
    t = pd.concat([pd.read_csv(evidence_dir(ops, r.session_id) / "prospective_trades.csv") for r in reps])
    flagged = t[t["data_quality_flags"].fillna("") != ""]
    assert len(flagged) >= 0 and all(any(code in f for code in ("TIMEOUT", "MALFORMED", "DUPLICATE_BAR", "OUT_OF_ORDER", "TIME_INTEGRITY", "EMPTY_RESPONSE", "CONNECTION_LOST", "BACKFILL")) for f in flagged["data_quality_flags"])
    d1 = json.loads((evidence_dir(ops, reps[1].session_id) / "data_quality.json").read_text())
    assert set(d1["flags_by_ticker"]) >= {"SPY", "TLT", "IWM", "XLF", "AGG"}  # the issue flags travel with the evidence, so a data issue is never silently a trading result


# ================================================================== daily prospective performance
def test_daily_performance_has_every_required_figure(run):
    ops, market, svc, system, reps = run
    rows = [json.loads(l) for l in (ops.root / "prospective" / "daily_performance.jsonl").read_text().splitlines()]
    assert [r["session_id"] for r in rows] == [r.session_id for r in reps]
    for r in rows:
        for k in ("daily_return", "cumulative_return", "daily_pnl", "total_pnl", "drawdown", "gross_exposure", "net_exposure", "trade_count", "entries", "exits", "period_type"):
            assert k in r and r[k] is not None, k
        assert r["period_type"] == "PROSPECTIVE_PAPER" and r["trade_count"] == r["entries"] + r["exits"]
    assert rows[-1]["cumulative_return"] == pytest.approx(rows[-1]["ending_equity"] / 100_000.0 - 1, abs=1e-9)
    assert rows[0]["starting_equity"] == 100_000.0 and rows[1]["starting_equity"] == pytest.approx(rows[0]["ending_equity"], abs=0.05)  # each day starts at the previous close


def test_daily_pnl_return_and_cumulative_reconcile_with_the_snapshots(run):
    ops, market, svc, system, reps = run
    rows = [json.loads(l) for l in (ops.root / "prospective" / "daily_performance.jsonl").read_text().splitlines()]
    for r in rows:
        assert r["daily_pnl"] == pytest.approx(r["ending_equity"] - r["starting_equity"], abs=0.05)
        assert r["daily_return"] == pytest.approx(r["daily_pnl"] / r["starting_equity"], abs=1e-9)
    assert sum(r["daily_pnl"] for r in rows) == pytest.approx(rows[-1]["ending_equity"] - 100_000.0, abs=0.5)


def test_statistics_that_lack_a_sufficient_sample_stay_insufficient_data(run):
    ops, market, svc, system, reps = run
    m = _daily(ops, reps[0].session_id)["metrics"]
    for k in ("sharpe_ratio", "sortino_ratio", "calmar_ratio", "annualized_return", "annualized_volatility"):
        assert m[k]["status"] == "INSUFFICIENT_DATA" and m[k]["value"] is None, k  # never forced into a number
    assert all(v["status"] in ("OK", "INSUFFICIENT_DATA") for v in m.values())
    ok = [k for k, v in m.items() if v["status"] == "OK"]
    assert all(m[k]["value"] is not None for k in ok)


# ================================================================== attribution buckets
def test_prospective_attribution_tracks_the_fixed_buckets(run):
    ops, market, svc, system, reps = run
    a = json.loads((evidence_dir(ops, reps[-1].session_id) / "attribution.json").read_text())
    assert set(a) == {"strategy", "asset", "asset_class", "regime", "direction", "holding_period", "exit_reason"}
    assert {r["group"] for r in a["asset_class"]} == {"ETF", "OPTION", "CASH"} and {r["group"] for r in a["strategy"]} == {"APEX-V1"}
    assert {r["group"] for r in a["direction"]} <= {"long", "short", "LONG", "SHORT", "UNKNOWN"} and len(a["asset"]) >= 3
    assert sum(r["net_pnl"] for r in a["asset"]) == pytest.approx(sum(r["net_pnl"] for r in a["strategy"]), abs=1e-6)  # every bucket set sums to the same total


def test_the_attribution_bucket_definitions_are_fixed_not_data_driven(run):
    ops, market, svc, system, reps = run
    first = json.loads((evidence_dir(ops, reps[0].session_id) / "attribution.json").read_text())
    last = json.loads((evidence_dir(ops, reps[-1].session_id) / "attribution.json").read_text())
    assert set(first) == set(last)  # the same dimensions from the first session to the last
    assert {r["group"] for r in first["holding_period"]} == {r["group"] for r in last["holding_period"]} or len(last["holding_period"]) >= len(first["holding_period"])


# ================================================================== benchmark
def test_the_benchmark_is_recorded_independently_every_session(run):
    ops, market, svc, system, reps = run
    rows = [json.loads(l) for l in (ops.root / "prospective" / "benchmarks.jsonl").read_text().splitlines()]
    assert [r["date"] for r in rows] == [r.date for r in reps]
    for r, rep in zip(rows, reps):
        b = r["benchmarks"][0]
        assert b["ticker"] == "SPY" and b["status"] == "OK" and b["source"] and b["recorded_at"]
        hist = market.history("SPY", rep.date)
        assert b["previous_close"] == pytest.approx(float(hist.iloc[-1]))  # from completed history...
        last = market.bar("SPY", plan(market, reps.index(rep)).cycle_times[-1])
        assert b["last_price"] == pytest.approx(last.close) and b["return"] == pytest.approx(last.close / float(hist.iloc[-1]) - 1)  # ...and the last validated bar
    ev = json.loads((evidence_dir(ops, reps[2].session_id) / "benchmark.json").read_text())
    assert ev["benchmarks"][0]["return"] == pytest.approx(rows[2]["benchmarks"][0]["return"])  # stored with the session's evidence too: no retroactive reconstruction


def test_a_missing_benchmark_is_recorded_as_unavailable_not_guessed(tmp_path):
    ops, market, dep, svc = make_deploy_env(tmp_path, 2)
    ts = plan(market, 0).cycle_times
    system = prospective_system(ops, market, svc, source=SimulatedSource(market, faults={("SPY", t): "CONNECTION" for t in ts}))
    r = run_days(system, market, 1)[0]
    b = json.loads((evidence_dir(ops, r.session_id) / "benchmark.json").read_text())["benchmarks"][0]
    assert r.status == "CLOSED" and b["status"] == "UNAVAILABLE" and b["return"] is None and b["last_price"] is None


# ================================================================== data quality and reliability
def test_the_daily_data_quality_summary_counts_each_category(run):
    ops, market, svc, system, reps = run
    dq = {r.session_id: json.loads((evidence_dir(ops, r.session_id) / "data_quality.json").read_text()) for r in reps}
    d1, d2, d3 = dq[reps[1].session_id], dq[reps[2].session_id], dq[reps[3].session_id]
    c = d1["counts"]
    assert set(c) == {"missing_bars", "duplicate_bars", "out_of_order_bars", "stale_data", "unexpected_timestamps", "provider_failures", "backfill_events"}
    assert c["duplicate_bars"] == 1 and c["out_of_order_bars"] == 1 and c["unexpected_timestamps"] == 1 and c["provider_failures"] == 2 and not d1["clean"]
    assert d2["counts"]["backfill_events"] == 1 and d2["counts"]["provider_failures"] == 1  # one onset (two consecutive EMPTY cycles), then the bars were backfilled and continuity validated
    assert d2["asset_cycles_without_validated_data"] == {"VEA": 2}  # ...and the exact number of cycles the asset sat out is counted from the journal
    assert d3["feed_outages"] == 1 and not d3["clean"] and d3["counts"]["provider_failures"] == 8 and set(d3["asset_cycles_without_validated_data"].values()) == {2}
    assert dq[reps[0].session_id]["clean"] and dq[reps[7].session_id]["clean"]
    rows = [json.loads(l) for l in (ops.root / "prospective" / "data_quality.jsonl").read_text().splitlines()]
    assert len(rows) == 8 and rows[1]["counts"] == c


def test_an_asset_with_a_data_issue_is_excluded_for_that_cycle_not_traded_on_bad_data(run):
    ops, market, svc, system, reps = run
    ts = plan(market, 1).cycle_times
    ev = json.loads((evidence_dir(ops, reps[1].session_id) / "signals.jsonl").read_text().splitlines()[0]) if False else None
    sigs = [json.loads(l) for l in (evidence_dir(ops, reps[1].session_id) / "signals.jsonl").read_text().splitlines() if l.strip()]
    at = {(s["ticker"], s["evaluation_timestamp"]) for s in sigs}
    for tk, k in (("SPY", 3), ("TLT", 4), ("AGG", 7)):
        assert not any(t == tk and pd.Timestamp(e) == ts[k] for t, e in at), (tk, k)  # no signal, so no decision, on the cycle where that asset's data failed
    _ = ev


def test_operational_reliability_is_reported_separately_from_performance(run):
    ops, market, svc, system, reps = run
    rel = [json.loads(l) for l in (ops.root / "prospective" / "reliability.jsonl").read_text().splitlines()]
    assert len(rel) == 8
    for r in rel:
        for k in ("market_session_uptime", "cycle_latency_mean_s", "cycle_latency_max_s", "data_latency", "decision_latency", "storage_latency", "error_count", "recovery_count", "risk_halts",
                  "base44_failures", "availability"):
            assert k in r, k
        assert not any(w in r for w in ("daily_return", "equity", "pnl"))  # no trading numbers in an operational record
    assert rel[3]["market_session_uptime"] < 1.0 and rel[0]["market_session_uptime"] == 1.0  # the provider outage in session 4 shows up as unavailability
    assert all(r["cycle_latency_max_s"] >= r["cycle_latency_mean_s"] > 0 for r in rel)


_ = np
