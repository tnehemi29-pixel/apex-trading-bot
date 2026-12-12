"""End-to-end deterministic paper-trading simulation (spec section 34):

    signals -> entries -> execution -> positions -> exits -> portfolio
    accounting -> persisted snapshots -> performance analytics ->
    attribution -> daily report -> Base44 payload

and verifies that these reconcile with each other:

    trade ledger <-> position ledger <-> portfolio ledger <-> performance
    engine <-> daily report <-> Base44 payload
"""

import json

import pandas as pd
import pytest

from apex.intraday.daily_snapshot import build_daily_snapshot
from apex.performance.base44_sync import PerformanceSyncer, RetryPolicy, build_performance_payload
from apex.performance.common import MetricConfig, PerformanceConfig
from apex.performance.daily import build_daily_performance, daily_performance_dict, render_daily_text
from apex.performance.engine import PerformanceEngine, result_to_dict
from apex.performance.events import append_performance_events, load_performance_events
from apex.performance.report import render_report
from tests.perf_sim import BEAR, START, Sim

DAY = pd.Timedelta(days=1)
CFG = PerformanceConfig(metrics=MetricConfig(min_obs_volatility=3, min_obs_risk_adjusted=4, min_obs_annualized=4, min_obs_beta=4, min_trades_distribution=2,
                                             min_trades_bootstrap=2), bootstrap_resamples=100)
# day -> (SPY, TLT, IWM) closes
PRICES = [(500.0, 90.0, 200.0), (503.0, 91.0, 202.0), (507.0, 89.0, 201.0), (505.0, 88.0, 205.0), (509.0, 90.0, 207.0)]


def _bench():
    return pd.Series([500.0 * 0.998, *[p[0] for p in PRICES]], index=pd.bdate_range(end="2024-06-14", periods=6))  # base close Jun 7


def _run(tmp_path):
    sim = Sim(tmp_path)
    for d, (spy, tlt, iwm) in enumerate(PRICES):
        t = START + d * DAY
        signals = {}
        prices = {"SPY": spy, "TLT": tlt, "IWM": iwm}
        if d == 0:
            signals = {"SPY": 0.6, "TLT": -0.5}
        elif d == 1:
            signals = {"SPY": 0.6, "TLT": -0.5, "IWM": 0.4}
        elif d == 2:
            signals = {"SPY": (0.6, BEAR), "TLT": -0.5, "IWM": 0.4}  # SPY regime turns: exit
        elif d == 3:
            signals = {"TLT": (-0.5, BEAR), "IWM": 0.4}  # TLT regime turns: exit; IWM stays
        else:
            signals = {"IWM": 0.4}
        for minute in (0, 5):  # two cycles per day (the entry debounce needs a second qualifying cycle)
            sim.cycle(t + pd.Timedelta(minutes=minute), signals, {k_: v for k_, v in prices.items() if k_ in signals or k_ in {"SPY", "TLT", "IWM"}})
    return sim


@pytest.fixture()
def sim(tmp_path):
    return _run(tmp_path)


def test_simulation_actually_trades_long_short_partial_states(sim):
    ledger = pd.read_csv(sim.ledger_path)
    closed = pd.read_csv(sim.closed_path)
    assert set(ledger["ticker"]) == {"SPY", "TLT", "IWM"} and set(ledger["direction"]) == {"long", "short"}
    assert set(closed["ticker"]) == {"SPY", "TLT"} and len(closed) == 2
    assert sim.engine.position_registry.open_positions()[0].ticker == "IWM"  # one position still open at the end


def test_full_reconciliation_chain(sim):
    res = PerformanceEngine(CFG).evaluate(sim.inputs({"SPY": _bench()}))
    final = sim.results[-1].portfolio_state
    ledger = pd.read_csv(sim.ledger_path)
    closed = pd.read_csv(sim.closed_path)
    registry = sim.engine.position_registry

    # (1) trade ledger <-> position ledger: every entry is either fully exited or still open with the persisted remaining quantity
    for _, e in ledger.iterrows():
        exited = closed.loc[closed["entry_candidate_id"] == e["candidate_id"], "quantity_exited"].sum()
        open_qty = sum(p.quantity for p in registry.open_positions() if p.entry_candidate_id == e["candidate_id"])
        assert exited + open_qty == pytest.approx(e["position_size"]), e["ticker"]
    # (2) position ledger <-> portfolio ledger: open positions' value is the state's exposure; equity identity holds
    marks = {"SPY": PRICES[-1][0], "TLT": PRICES[-1][1], "IWM": PRICES[-1][2]}
    open_value = sum(p.quantity * p.contract_multiplier * marks[p.ticker] for p in registry.open_positions())
    assert final.gross_exposure == pytest.approx(open_value, abs=0.01)
    assert final.equity == pytest.approx(sim.engine.ledger.cash + open_value, abs=0.01)
    assert final.equity - sim.initial_cash == pytest.approx(final.realized_pnl + final.unrealized_pnl, abs=0.02)
    # (3) portfolio ledger <-> performance engine: same equity, same realized/unrealized split, trade-derived P&L equals ledger P&L
    assert res.integrity_ok, [i for i in res.issues if i.severity == "ERROR"]
    assert res.ending_equity == pytest.approx(final.equity)
    assert res.positions["realized_net"].sum() == pytest.approx(final.realized_pnl, abs=0.02)
    assert res.positions["unrealized_net"].sum() == pytest.approx(final.unrealized_pnl, abs=0.02)
    assert res.reconciliation["reconciles"] and res.waterfall.reconciles
    for dim, table in res.attribution.items():
        assert table.reconciles, dim
        assert table.total_net_pnl == pytest.approx(final.total_pnl, abs=0.05), dim
    # trade-level net P&L equals the exit engine's persisted realized P&L
    assert res.positions["realized_net"].sum() == pytest.approx(closed["realized_pnl"].sum(), abs=0.01)


def test_daily_report_ties_to_the_ledger_every_day_and_days_chain_to_the_total(sim):
    res = PerformanceEngine(CFG).evaluate(sim.inputs({"SPY": _bench()}))
    by_day = {}
    for r in sim.results:
        by_day[str(r.now.tz_convert("America/New_York").date())] = r.portfolio_state  # the last cycle of each local day wins
    assert len(by_day) == 5
    total, cumulative = 0.0, 0.0
    for date, state in by_day.items():
        dp = build_daily_performance(res, date)
        assert dp.available and dp.portfolio_equity == pytest.approx(state.equity)
        assert dp.cumulative_pnl == pytest.approx(state.total_pnl, abs=0.02) and dp.gross_exposure == pytest.approx(state.gross_exposure)
        assert dp.net_exposure == pytest.approx(state.net_exposure) and len(dp.open_positions) == state.open_position_count
        assert sum(dp.strategy_contribution.values()) == pytest.approx(dp.daily_pnl, abs=0.03)
        assert sum(dp.asset_contribution.values()) == pytest.approx(dp.daily_pnl, abs=0.03)
        total += dp.daily_pnl
        cumulative = dp.cumulative_pnl
    assert total == pytest.approx(cumulative, abs=0.01) and cumulative == pytest.approx(sim.results[-1].portfolio_state.total_pnl, abs=0.02)


def test_daily_snapshot_integration_and_email_sized_text(sim):
    res = PerformanceEngine(CFG).evaluate(sim.inputs({"SPY": _bench()}))
    last = sim.results[-1]
    dp = build_daily_performance(res, "2024-06-14", risk_events=[e.event_id for e in last.events][:0])
    audits = [r.audit for x in sim.results for r in x.exit_results.values() if r.audit is not None]
    snap = build_daily_snapshot("2024-06-14", last.portfolio_state, sim.engine.position_registry, audits, last.events, ["APEX-V1"],
                                performance=daily_performance_dict(dp))
    assert snap.performance["portfolio_equity"] == pytest.approx(snap.portfolio_equity)  # daily snapshot and performance section agree
    assert snap.performance["cumulative_pnl"] == pytest.approx(snap.total_pnl, abs=0.02)
    assert len(render_daily_text(dp)) < 1800


def test_base44_payload_reconciles_with_the_daily_report_and_dashboard_transport(sim):
    res = PerformanceEngine(CFG).evaluate(sim.inputs({"SPY": _bench()}))
    final = sim.results[-1].portfolio_state
    payload = build_performance_payload(res, "2024-06-14")
    sent = []

    def transport(p):
        sent.append(json.loads(json.dumps(p)))  # what Base44 would receive on the wire

        class R:
            status_code = 200
        return R()

    result = PerformanceSyncer(transport, RetryPolicy(max_attempts=1)).sync(payload)
    assert result.status == "SYNCED" and len(sent) == 1
    wire = sent[0]
    dp = build_daily_performance(res, "2024-06-14")
    assert wire["portfolio_snapshot"]["equity"] == pytest.approx(final.equity) == pytest.approx(dp.portfolio_equity)
    assert wire["daily_report"]["structured"]["cumulative_pnl"] == pytest.approx(final.total_pnl, abs=0.02)
    assert sum(r["net_pnl"] for r in wire["strategy_attribution"]) == pytest.approx(final.total_pnl, abs=0.05)
    assert sum(r["net_pnl"] for r in wire["asset_attribution"]) == pytest.approx(final.total_pnl, abs=0.05)
    assert sum(r["net_pnl"] for r in wire["asset_class_attribution"]) == pytest.approx(final.total_pnl, abs=0.05)
    assert wire["reconciliation"]["reconciles"] is True and wire["simulated"] is True
    closed_today = wire["trade_attribution"]
    assert all(t["net_pnl"] == pytest.approx(t["gross_pnl_mid"] - t["slippage"] - t["fees"]) for t in closed_today)


def test_evaluation_is_reproducible_and_as_of_never_uses_future_records(sim):
    inputs = sim.inputs({"SPY": _bench()})
    a, b = PerformanceEngine(CFG).evaluate(inputs), PerformanceEngine(CFG).evaluate(sim.inputs({"SPY": _bench()}))
    assert result_to_dict(a) == result_to_dict(b)
    for d in range(5):
        cutoff = (START + d * DAY).replace(hour=23, minute=59)  # 23:59Z of that day
        r = PerformanceEngine(CFG).evaluate(sim.inputs({"SPY": _bench()}), as_of=cutoff)
        state = [s for s in (x.portfolio_state for x in sim.results) if s.timestamp <= cutoff][-1]
        assert r.ending_equity == pytest.approx(state.equity) and r.reconciled and r.integrity_ok, d
        assert r.positions["net_pnl"].sum() == pytest.approx(state.total_pnl, abs=0.05)
        if d < 4:  # IWM is entered on day 1 (index 1); before that it must not exist in the as-of view
            assert (d >= 1) == ("IWM" in set(r.positions["ticker"]))


def test_report_dashboard_and_events_from_the_simulation(sim, tmp_path):
    res = PerformanceEngine(CFG).evaluate(sim.inputs({"SPY": _bench()}))
    text = render_report(res)
    assert "reconciled to the portfolio ledger" in text and "NOT reconciled" not in text and "ERRORS PRESENT" not in text
    path = tmp_path / "events.csv"
    n = append_performance_events(path, res.events)
    assert n == len(res.events) and len(load_performance_events(path)) == n
    assert append_performance_events(path, PerformanceEngine(CFG).evaluate(sim.inputs({"SPY": _bench()})).events) == 0


def test_rerunning_persistence_does_not_double_count(sim):
    """Restart-style replay: appending the same final records again (append_dedup) leaves every figure unchanged."""
    from apex.intraday.entry_store import append_trade_ledger_entry
    from apex.intraday.exit_store import append_closed_trade
    from apex.intraday.portfolio_store import append_portfolio_state, append_position_snapshots

    before = result_to_dict(PerformanceEngine(CFG).evaluate(sim.inputs({"SPY": _bench()})))
    for r in sim.results:
        for res in r.entry_results.values():
            if res.audit is not None and not res.rejected:
                append_trade_ledger_entry(sim.ledger_path, res.audit)
        for res in r.exit_results.values():
            if res.audit is not None:
                append_closed_trade(sim.closed_path, res.audit)
        append_portfolio_state(sim.states_path, r.portfolio_state)
        append_position_snapshots(sim.positions_path, r.portfolio_state)
    assert result_to_dict(PerformanceEngine(CFG).evaluate(sim.inputs({"SPY": _bench()}))) == before
