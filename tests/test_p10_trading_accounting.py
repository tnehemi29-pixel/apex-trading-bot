"""Multi-asset independence, ETF / OPTION / CASH separation, execution simulation, and the accounting gate that fails a session
(Phase 10 sections 8, 9, 11, 12, 13)."""

import pandas as pd
import pytest

from apex.intraday.bar import Bar, BarInterval, Quote
from apex.intraday.capital import PaperPortfolioLedger
from apex.intraday.entry_engine import EntryConfig, EntryEngine
from apex.intraday.entry_events import EntryEventType
from apex.intraday.exit_engine import ExitEngine
from apex.intraday.opportunity import RejectionReason
from apex.intraday.options import OptionQuote
from apex.intraday.order import Fill, OrderStatus, PaperOrder
from apex.intraday.portfolio_engine import MarketDataSlice, PortfolioEngine
from apex.intraday.position_registry import PositionRegistry
from apex.intraday.reconciliation import reconcile_portfolio
from apex.intraday.risk_engine import RiskLimits
from apex.ops import daily_close as DC
from apex.ops.audit import AuditEventType as A
from apex.ops.runtime import PaperRuntime, RuntimeConfig
from apex.ops.session import S, SessionStore
from apex.ops.simulation import UNIVERSE
from tests.ops_fixtures import BEAR, T0, cycle_inputs, drive, make_ops, md, new_runtime, obs, register_baseline
from tests.p10_fixtures import cycle_time, make_env, new_system, plan, run_sessions, stores
from tests.test_intraday_entry_engine import NOW, _bar, _candidate, _quote, _signal_state
from tests.test_intraday_exit_engine import _state as exit_state


# ================================================================== multi-asset
def test_the_universe_is_the_eight_configured_assets_and_comes_from_the_active_artifact(tmp_path):
    ops, market = make_env(tmp_path, 2)
    _, source = new_system(ops, market).startup_check(cycle_time(market))
    assert set(source.universe) == {"SPY", "IWM", "VEA", "XLF", "TLT", "IEF", "SHY", "AGG"} == set(UNIVERSE)
    assert list(source.universe) == list(ops.configs.get("CFG-V1-BASELINE").sections["strategy"]["universe"])


def test_signals_are_asset_specific(tmp_path):
    ops, market = make_env(tmp_path, 2)
    system = new_system(ops, market)
    _, source = system.startup_check(cycle_time(market))
    t = cycle_time(market, 0, 6)
    full = {tk: MarketDataSlice(bar=market.bar(tk, t), quote=market.quote(tk, t)) for tk in market.tickers}
    all_obs = {o.ticker: o for o in source.observations(t, full)}
    assert set(all_obs) == set(market.tickers)
    for tk in market.tickers:
        alone = {o.ticker: o for o in source.observations(t, {tk: full[tk]})}
        assert alone == {tk: all_obs[tk]}  # an asset's observation does not depend on any other asset's data
    assert len({(o.signal, o.regime) for o in all_obs.values()}) > 1


def test_one_failing_asset_cannot_change_any_other_assets_signals_or_positions(tmp_path):
    def collect(bad):
        ops, market = make_env(tmp_path / ("bad" if bad else "ok"), 5)
        faults = {(bad, t): "MALFORMED" for i in range(5) for t in plan(market, i).cycle_times} if bad else {}
        from apex.ops.simulation import SimulatedSource
        system = new_system(ops, market, SimulatedSource(market, faults=faults))
        seen: dict = {}
        real = PaperRuntime.run_cycle

        def spy(self, observations, market_data, now, *a, **k):
            for o in observations:
                seen[(o.ticker, now)] = (o.signal, o.confidence, o.forecast_vol, o.regime)
            return real(self, observations, market_data, now, *a, **k)
        PaperRuntime.run_cycle = spy  # type: ignore[method-assign]
        try:
            reports = run_sessions(system, market, 5)
        finally:
            PaperRuntime.run_cycle = real  # type: ignore[method-assign]
        return ops, seen, reports
    ops_ok, ok, r_ok = collect(None)
    ops_bad, bad, r_bad = collect("IWM")
    assert all(r.ok for r in r_ok) and all(r.ok for r in r_bad)  # a dead asset does not halt the system
    others = {k: v for k, v in ok.items() if k[0] != "IWM"}
    assert others and {k: v for k, v in bad.items() if k[0] != "IWM"} == others  # every other asset's signal is bit-identical
    assert not any(k[0] == "IWM" for k in bad)  # and IWM produced nothing at all
    assert "IWM" not in set(stores(ops_bad, "trade_ledger.csv")["ticker"])
    assert "IWM" in set(stores(ops_ok, "trade_ledger.csv")["ticker"])  # (in the healthy run IWM does trade, so the comparison is meaningful)


def test_portfolio_limits_apply_across_assets(tmp_path):
    ops = make_ops(tmp_path)
    register_baseline(ops)
    rt = PaperRuntime(ops, RuntimeConfig(risk_limits=RiskLimits(max_positions=2, max_position_weight_pct=0.25, max_gross_exposure_pct=0.4, max_net_exposure_pct=0.4)))
    rt.start("SES-LIM")
    px = {tk: 100.0 + 10 * k for k, tk in enumerate(UNIVERSE)}
    for k in range(3):
        t = T0 + pd.Timedelta(minutes=5 * k)
        o, m = cycle_inputs(t, {tk: 0.6 for tk in UNIVERSE}, px)  # all eight assets qualify at once
        rt.run_cycle(o, m, t)
    held = rt.engine.position_registry.open_positions()
    assert 1 <= len(held) <= 2  # the portfolio-wide position cap, not any single asset's rule, is what stopped the rest
    gross = sum(p.quantity * p.entry_price for p in held)
    equity = rt.engine.ledger.cash + gross
    assert gross / equity <= 0.4 + 1e-9
    rejected = pd.read_csv(rt.stores_dir / "portfolio_events.csv")
    assert (rejected["event_type"] == "ALLOCATION_REJECTED").any()


def test_positions_are_independent_per_asset(tmp_path):
    ops, market = make_env(tmp_path, 6)
    run_sessions(new_system(ops, market), market, 6)
    cl = stores(ops, "closed_trades.csv")
    led = stores(ops, "trade_ledger.csv")
    assert len(led) >= 5 and set(led["ticker"]) == set(cl["ticker"]) or set(cl["ticker"]) <= set(led["ticker"])
    for tk, g in cl.groupby("ticker"):  # each asset's closed trades map 1:1 onto its own entries; quantities never leak across tickers
        entries = led[led["ticker"] == tk]
        assert (g["quantity_exited"].sum() <= entries["position_size"].sum() + 1e-6) and set(g["direction"]) <= set(entries["direction"])


def test_attribution_per_asset_equals_that_assets_own_records(tmp_path):
    ops, market = make_env(tmp_path, 8)
    reports = run_sessions(new_system(ops, market), market, 8)
    res = reports[-1].close.performance
    cl = stores(ops, "closed_trades.csv")
    rows = {r.group: r for r in res.attribution["asset"].rows}
    open_marks = {r.ticker for r in res.marks.itertuples()} if len(res.marks) else set()
    for tk, g in cl.groupby("ticker"):
        if tk not in open_marks:
            assert rows[tk].net_pnl == pytest.approx(float(g["realized_pnl"].sum()), abs=0.02), tk
    assert sum(r.net_pnl for r in rows.values()) == pytest.approx(res.costs.overall.net_pnl, abs=1e-6)


# ================================================================== ETF / OPTION / CASH separation
SYMBOL = "SPY240621C00500000"


def _oq(now, bid, ask, days=30, iv=0.2, delta=0.5):
    return OptionQuote(underlying="SPY", option_symbol=SYMBOL, call_put="call", strike=500.0, expiration=NOW + pd.Timedelta(days=days), market_timestamp=now,
                       received_timestamp=now, bid=bid, ask=ask, last=(bid + ask) / 2, mid=(bid + ask) / 2, volume=100, open_interest=500, implied_volatility=iv, delta=delta,
                       gamma=None, theta=None, vega=None)


@pytest.fixture()
def mixed_book():
    """One ledger holding an ETF (TLT) and an option (SPY call): both entered, both exited, through the real Entry/Exit engines."""
    ledger = PaperPortfolioLedger(initial_cash=100_000.0)
    registry = PositionRegistry()
    entry, exit_ = EntryEngine(ledger, position_registry=registry), ExitEngine(ledger, registry)
    etf = entry.evaluate(_candidate(ticker="TLT", candidate_id="etf-1"), _signal_state(ticker="TLT"), NOW, bar=_bar("TLT", 90.0), quote=Quote("TLT", NOW, NOW, 90.0, 89.95, 90.05))
    opt = entry.evaluate(_candidate(asset_class="OPTION", option_symbol=SYMBOL, candidate_id="opt-1"), _signal_state(), NOW, bar=_bar(), quote=None, option_quote=_oq(NOW, 1.00, 1.01))
    assert not etf.rejected and not opt.rejected, (etf.rejection_reason, opt.rejection_reason)
    cash_after_entries = ledger.cash
    later = NOW + pd.Timedelta(hours=3)
    import dataclasses
    ex_opt = exit_.evaluate("SPY", exit_state(evaluation_timestamp=later), later, bar=_bar(market_timestamp=later), quote=None, option_quote=_oq(later, 1.40, 1.41, days=30 - 3 / 24, iv=0.25, delta=0.62))
    ex_etf = exit_.evaluate("TLT", dataclasses.replace(exit_state(evaluation_timestamp=later, fingerprint="fp-exit-tlt"), ticker="TLT"), later, bar=_bar("TLT", 91.0, market_timestamp=later),
                            quote=Quote("TLT", later, later, 91.0, 90.95, 91.05))
    assert ex_etf.audit is not None and ex_opt.audit is not None
    return {"ledger": ledger, "registry": registry, "etf": etf, "opt": opt, "ex_etf": ex_etf, "ex_opt": ex_opt, "cash_after_entries": cash_after_entries}


def test_asset_class_stays_distinct_through_order_fill_position_and_ledger(mixed_book):
    b = mixed_book
    assert (b["etf"].order.asset_class, b["opt"].order.asset_class) == ("ETF", "OPTION")
    assert (b["etf"].audit.asset_class, b["opt"].audit.asset_class) == ("ETF", "OPTION")
    assert (b["ex_etf"].audit.asset_class, b["ex_opt"].audit.asset_class) == ("ETF", "OPTION")
    assert (b["etf"].audit.contract_multiplier, b["opt"].audit.contract_multiplier) == (1.0, 100.0)  # the multiplier is a property of the contract, carried from entry to exit
    assert (b["ex_etf"].audit.contract_multiplier, b["ex_opt"].audit.contract_multiplier) == (1.0, 100.0)


def test_option_accounting_uses_the_contract_multiplier_not_the_etf_formula(mixed_book):
    b = mixed_book
    o_in, o_out = b["opt"].audit, b["ex_opt"].audit
    qty = o_out.quantity_exited
    gross_contract = qty * 100.0 * (o_out.exit_price - o_out.entry_price)
    gross_etf_formula = qty * (o_out.exit_price - o_out.entry_price)
    assert o_out.gross_pnl == pytest.approx(gross_contract, abs=1e-6) and o_out.gross_pnl != pytest.approx(gross_etf_formula)
    assert o_out.realized_pnl == pytest.approx(gross_contract - o_in.fees - o_out.fees, abs=0.01)
    e_out = b["ex_etf"].audit
    assert e_out.gross_pnl == pytest.approx(e_out.quantity_exited * (e_out.exit_price - e_out.entry_price), abs=1e-6)  # while the ETF uses the plain formula


def test_cash_reconciles_exactly_across_both_asset_classes(mixed_book):
    b = mixed_book
    total_realized = b["ex_etf"].audit.realized_pnl + b["ex_opt"].audit.realized_pnl
    assert b["ledger"].cash == pytest.approx(100_000.0 + total_realized, abs=0.02)  # CASH: everything flowed back through the same account
    assert not b["registry"].open_positions()
    engine_like = PortfolioEngine(allow_unmanifested=True)
    engine_like.ledger, engine_like.position_registry = b["ledger"], b["registry"]
    orders = [b["etf"].order, b["opt"].order, b["ex_etf"].order, b["ex_opt"].order]
    assert reconcile_portfolio(b["ledger"], b["registry"], orders, NOW + pd.Timedelta(hours=4)).ok


def test_option_metadata_is_preserved_and_etf_rows_carry_none(mixed_book):
    o_in, o_out, e_in = mixed_book["opt"].audit, mixed_book["ex_opt"].audit, mixed_book["etf"].audit
    assert (o_in.option_symbol, o_in.underlying, o_in.strike, o_in.option_type) == (SYMBOL, "SPY", 500.0, "call")
    assert o_in.expiration is not None and o_in.dte_at_entry == pytest.approx(30, abs=0.1) and o_in.iv_at_entry == 0.2 and o_in.delta_at_entry == 0.5
    assert o_out.dte_at_exit < o_in.dte_at_entry and o_out.iv_at_exit == 0.25 and o_out.delta_at_exit == 0.62
    assert o_in.spread == pytest.approx(0.01, abs=1e-9)  # bid / ask spread recorded
    assert e_in.option_symbol is None and e_in.strike is None and e_in.expiration is None  # an ETF row has NO option fields


def test_persisted_rows_reporting_and_performance_keep_the_classes_separate(mixed_book, tmp_path):
    from apex.intraday.entry_store import append_trade_ledger_entry, load_trade_ledger
    from apex.intraday.exit_store import append_closed_trade, load_closed_trades
    from apex.performance.common import PerformanceConfig
    from apex.performance.trades import build_position_table
    from tests.perf_frames import LOW_CFG
    b = mixed_book
    lp, cp = tmp_path / "ledger.csv", tmp_path / "closed.csv"
    for a in (b["etf"].audit, b["opt"].audit):
        append_trade_ledger_entry(lp, a)
    for a in (b["ex_etf"].audit, b["ex_opt"].audit):
        append_closed_trade(cp, a)
    ledger_df, closed_df = load_trade_ledger(lp), load_closed_trades(cp)
    assert set(ledger_df["asset_class"]) == {"ETF", "OPTION"} and set(closed_df["asset_class"]) == {"ETF", "OPTION"}
    positions, issues, legs = build_position_table(ledger_df, closed_df, pd.DataFrame(), PerformanceConfig(metrics=LOW_CFG.metrics), as_of=NOW + pd.Timedelta(hours=4), snapshot_timestamp=NOW)
    by = positions.set_index("asset_class")
    assert set(by.index) == {"ETF", "OPTION"} and by.loc["OPTION", "contract_multiplier"] == 100.0 and by.loc["ETF", "contract_multiplier"] == 1.0
    assert by.loc["OPTION", "net_pnl"] == pytest.approx(b["ex_opt"].audit.realized_pnl, abs=0.02) and by.loc["ETF", "net_pnl"] == pytest.approx(b["ex_etf"].audit.realized_pnl, abs=0.02)
    assert not [i for i in issues if i.severity == "ERROR"]


def test_options_are_marked_from_their_own_quote_never_from_the_underlying_etf():
    eng = PortfolioEngine(allow_unmanifested=True, initial_cash=100_000.0)
    c = _candidate(asset_class="OPTION", option_symbol=SYMBOL, candidate_id="opt-x")
    r = eng.entry_engine.evaluate(c, _signal_state(), NOW, bar=_bar(), quote=None, option_quote=_oq(NOW, 1.00, 1.01))
    assert not r.rejected
    qty = eng.position_registry.get("SPY").quantity
    later = NOW + pd.Timedelta(minutes=30)
    with_quote = {"SPY": MarketDataSlice(bar=_bar(close=500.0, market_timestamp=later), option_quote=_oq(later, 1.50, 1.52))}
    marks = eng._mark_prices(with_quote)
    assert marks["SPY"] == pytest.approx(1.51)  # the option's mid, not the ETF's 500
    st = eng._snapshot(later, with_quote)
    assert st.options_exposure == pytest.approx(qty * 100 * 1.51, abs=0.02) and st.etf_exposure == 0
    no_quote = {"SPY": MarketDataSlice(bar=_bar(close=500.0, market_timestamp=later))}
    assert "SPY" not in eng._mark_prices(no_quote)  # no option quote: NOT valued at the ETF price
    assert eng._snapshot(later, no_quote).options_exposure == pytest.approx(qty * 100 * eng.position_registry.get("SPY").entry_price, abs=0.02)


# ================================================================== execution simulation
def _fresh():
    ledger = PaperPortfolioLedger(initial_cash=100_000.0)
    return ledger, PositionRegistry()


def test_market_order_fill_position_cash_and_pnl_reconcile_exactly():
    ledger, reg = _fresh()
    ent, ext = EntryEngine(ledger, position_registry=reg), ExitEngine(ledger, reg)
    r = ent.evaluate(_candidate(), _signal_state(), NOW, bar=_bar(), quote=_quote(bid=499.9, ask=500.1, last=500.0))
    o = r.order
    assert o.status == OrderStatus.FILLED and len(o.fills) == 1 and o.fills[0].price > 500.0  # a buy fills at/above the ask (spread + slippage)
    assert o.execution_price == o.fills[0].price and o.fees > 0 and o.estimated_slippage is not None
    cost = o.quantity * o.execution_price + o.fees
    assert ledger.cash == pytest.approx(100_000.0 - cost, abs=1e-6) and ledger.position_qty("SPY") == o.quantity
    later = NOW + pd.Timedelta(hours=2)
    x = ext.evaluate("SPY", exit_state(evaluation_timestamp=later), later, bar=_bar(close=505.0, market_timestamp=later), quote=Quote("SPY", later, later, 505.0, 504.9, 505.1))
    assert x.decision == "EXIT_EXECUTED" and ledger.position_qty("SPY") == 0
    xo = x.order
    assert xo.execution_price < 505.1 + 1e-9  # a sell fills at/below the bid
    realized = xo.quantity * (xo.execution_price - o.execution_price) - o.fees - xo.fees
    assert x.audit.realized_pnl == pytest.approx(realized, abs=0.02) and ledger.cash == pytest.approx(100_000.0 + realized, abs=0.02)
    assert reconcile_portfolio(ledger, reg, [o, xo], later).ok


def test_wide_spread_and_thin_volume_are_rejected_and_leave_no_trace():
    for kw, cfg in ((dict(quote=_quote(bid=490.0, ask=510.0), bar=_bar()), EntryConfig(max_spread_fraction=0.001)), (dict(quote=_quote(), bar=_bar(volume=1.0)), EntryConfig())):
        ledger, reg = _fresh()
        r = EntryEngine(ledger, config=cfg, position_registry=reg).evaluate(_candidate(), _signal_state(), NOW, **kw)
        assert r.rejected and r.rejection_reason == RejectionReason.INSUFFICIENT_LIQUIDITY
        assert ledger.cash == 100_000.0 and ledger.position_qty("SPY") == 0 and ledger.total_reserved_cash() == 0 and not reg.open_positions()  # nothing reserved, nothing filled


def test_an_expired_candidate_never_executes():
    ledger, reg = _fresh()
    old = _candidate(created_at=NOW, ttl_seconds=60)
    r = EntryEngine(ledger, position_registry=reg).evaluate(old, _signal_state(evaluation_timestamp=NOW + pd.Timedelta(minutes=10)), NOW + pd.Timedelta(minutes=10),
                                                           bar=_bar(market_timestamp=NOW + pd.Timedelta(minutes=10)), quote=_quote())
    assert r.rejected and ledger.cash == 100_000.0 and ledger.position_qty("SPY") == 0 and (r.order is None or r.order.fills == [])


def test_signal_reversal_before_execution_cancels_the_order_and_frees_capital():
    ledger, reg = _fresh()
    r = EntryEngine(ledger, position_registry=reg).evaluate(_candidate(signal=0.2), _signal_state(signal=-0.2), NOW, bar=_bar(), quote=_quote())
    assert r.rejected and r.rejection_reason == RejectionReason.SIGNAL_REVERSAL and EntryEventType.ENTRY_CANCELLED in [e.event_type for e in r.events]
    assert ledger.cash == 100_000.0 and ledger.total_reserved_cash() == 0


def test_duplicate_execution_of_the_same_candidate_is_blocked():
    ledger, reg = _fresh()
    ent = EntryEngine(ledger, position_registry=reg)
    c = _candidate()
    first = ent.evaluate(c, _signal_state(), NOW, bar=_bar(), quote=_quote())
    again = ent.evaluate(c, _signal_state(), NOW, bar=_bar(), quote=_quote())
    assert not first.rejected and again.rejected and again.rejection_reason == RejectionReason.DUPLICATE and len(reg.open_positions()) == 1


def test_partial_fills_are_accounted_exactly_at_the_order_and_position_level():
    """The paper simulator always fills a whole order (documented limitation); the ACCOUNTING for partial fills is nevertheless exact."""
    o = PaperOrder("o1", "c1", "SPY", "ETF", "APEX-V1", "buy", 100.0, NOW, 500.0)
    o.apply_fill(Fill("f1", "o1", 40.0, 500.0, NOW))
    assert o.remaining_quantity == 60.0 and o.execution_price == 500.0
    o.apply_fill(Fill("f2", "o1", 60.0, 501.0, NOW))
    assert o.remaining_quantity == 0.0 and o.execution_price == pytest.approx((40 * 500 + 60 * 501) / 100)  # quantity-weighted average price
    ledger = PaperPortfolioLedger(initial_cash=100_000.0)
    r = ledger.reserve("SPY", 50_060.0, NOW)
    assert r is not None and ledger.finalize_fill(r.reservation_id, "SPY", "buy", 100.0, 50_060.0) and ledger.cash == pytest.approx(49_940.0)
    assert ledger.position_qty("SPY") == 100.0


def test_rapid_signal_reversals_are_debounced_and_every_step_reconciles(tmp_path):
    ops = make_ops(tmp_path)
    register_baseline(ops)
    rt = new_runtime(ops)
    rt.start("SES-REV")
    t = lambda k: T0 + pd.Timedelta(minutes=5 * k)  # noqa: E731
    px = {"SPY": 500.0}
    seq = [(0, 0.6, None), (1, 0.6, None), (2, 0.6, BEAR), (3, 0.6, None), (4, 0.6, BEAR), (5, 0.6, None), (6, 0.6, None)]
    for k, sig, reg in seq:
        o, m = cycle_inputs(t(k), {"SPY": (sig, reg) if reg else sig}, px)
        rt.run_cycle(o, m, t(k))
    sides = [(o.direction, o.status.value) for o in rt.engine.order_history]
    assert sides == [("buy", "FILLED"), ("sell", "FILLED"), ("buy", "FILLED")]  # in, out, and back in only after two fresh confirmations
    cash, probs = DC.rebuild_cash(rt.engine, 100_000.0, rt.stores_dir)
    assert not probs and rt.engine.ledger.cash == pytest.approx(cash, abs=0.02)
    assert reconcile_portfolio(rt.engine.ledger, rt.engine.position_registry, rt.engine.order_history, t(7)).ok


# ================================================================== the accounting gate and the daily close
def test_a_session_whose_accounting_does_not_reconcile_is_failed_not_closed(tmp_path):
    ops, market = make_env(tmp_path, 3)
    system = new_system(ops, market)
    r0 = system.run_session(plan(market, 0))
    assert r0.status == "CLOSED"
    system2 = new_system(ops, market, fault_hook=lambda p: setattr(system2.rt.engine.ledger, "cash", system2.rt.engine.ledger.cash + 10.0) if p == "during_performance" else None)
    r1 = system2.run_session(plan(market, 1))
    assert r1.status == "FAILED" and r1.close.accounting is not None and not r1.close.accounting.ok
    assert any("cash_rebuild" in f or "snapshot_cash" in f for f in r1.close.accounting.failures)
    assert system2.rt.state == S.HALTED  # NOT closed: unresolved accounting never sits behind a CLOSED label
    assert SessionStore(ops.paper_dir, r1.session_id).read_state()["state"] == "HALTED"
    v = ops.audit.read(A.INVARIANT_VIOLATION)
    assert v and v[-1]["ids"]["code"] == "SESSION_VALIDATION_FAILED" and v[-1]["severity"] == "ERROR"
    assert ("close_session", "OK", "") not in r1.close.steps and any(n == "reconcile_cash_and_equity" and st == "FAILED" for n, st, _ in r1.close.steps)
    from apex.ops.evidence import evidence_dir, verify_package
    verify_package(evidence_dir(ops, r1.session_id))  # the failure itself is preserved as evidence
    nxt = new_system(ops, market).run_session(plan(market, 2))
    assert nxt.status in ("RECOVERY_REFUSED", "STARTUP_BLOCKED") or not nxt.ok  # the next day does not start over an unresolved session


@pytest.mark.parametrize("delta,ok", [(0.0, True), (0.04, True), (0.049, True), (0.06, False), (5.0, False)])
def test_the_reconciliation_tolerance_is_cent_scale(tmp_path, delta, ok):
    ops, market = make_env(tmp_path, 2)
    system = new_system(ops, market, fault_hook=lambda p: setattr(system.rt.engine.ledger, "cash", system.rt.engine.ledger.cash + delta) if p == "during_performance" and delta else None)
    r = system.run_session(plan(market, 0))
    assert (r.status == "CLOSED") is ok and DC.TOL == 0.05


def test_a_corrupted_persisted_row_fails_the_structural_reconciliation(tmp_path):
    ops, market = make_env(tmp_path, 3)
    n = {"commits": 0}

    def corrupt(point):
        if point == "after_commit":
            n["commits"] += 1
            f = ops.paper_dir / "stores" / "paper_fills.csv"
            if n["commits"] == market.bars_per_session() and f.exists() and len(pd.read_csv(f)):  # just before the daily close: a duplicated fill row appears
                f.write_text(f.read_text() + f.read_text().splitlines()[1] + "\n")
    system = new_system(ops, market, fault_hook=corrupt)
    r = system.run_session(plan(market, 0))
    assert r.status == "FAILED" and system.rt.state == S.HALTED
    assert any(n_ == "reconcile_orders_fills_positions" and st == "FAILED" for n_, st, _ in r.close.steps)


def test_the_statement_fields_are_all_present_and_consistent(tmp_path):
    ops, market = make_env(tmp_path, 4)
    reports = run_sessions(new_system(ops, market), market, 4)
    a = reports[-1].close.accounting
    for f in ("starting_equity", "gross_trading_pnl_mid", "fees", "slippage", "adjustments", "ending_equity_ledger", "ending_equity_expected", "unexplained_equity", "realized_pnl",
              "unrealized_pnl", "portfolio_pnl", "cash_ledger", "cash_rebuilt", "unexplained_cash", "tolerance"):
        assert hasattr(a, f), f
    assert a.starting_equity == 100_000.0 and a.ending_equity_expected == pytest.approx(a.starting_equity + a.gross_trading_pnl_mid - a.fees - a.slippage)
    assert [n for n, _, _ in a.checks] == ["equity_waterfall", "realized_plus_unrealized", "cash_rebuild", "snapshot_cash_matches_ledger", "equity_composition", "trade_pnl_vs_portfolio",
                                           "performance_integrity"]


_ = (Bar, BarInterval, md, obs, drive)


# ================================================================== defects found by the multi-asset run (regression tests)
def test_a_buy_reserves_its_slippage_and_fees_so_cash_can_never_go_negative():
    """Reserving only the notional let a nearly-fully-invested portfolio overspend by the slippage + fees (cash -7.01 -> reconciliation halt)."""
    ledger = PaperPortfolioLedger(initial_cash=100_000.0)
    ent = EntryEngine(ledger, position_registry=PositionRegistry())
    r = ent.evaluate(_candidate(candidate_id="probe"), _signal_state(), NOW, bar=_bar(), quote=_quote())
    o = r.order
    spent = 100_000.0 - ledger.cash
    notional_only = o.quantity * 500.1  # what the old code reserved (quantity x ask): LESS than what the fill really cost
    assert o.fees > 0 and spent > notional_only + 1e-9
    (res,) = ledger._reservations.values()
    assert res.amount >= spent - 1e-9 and res.amount == pytest.approx(spent, abs=1e-6)  # the reservation now covers the real, deterministic cost exactly
    assert ledger.available_cash() == pytest.approx(ledger.cash, abs=1e-9)  # and once finalized nothing is left dangling


def test_a_fully_invested_multi_asset_portfolio_never_overspends_its_cash(tmp_path):
    from apex.ops.simulation import scenario_market
    ops, _ = make_env(tmp_path, 12)
    market = scenario_market(12)
    reports = run_sessions(new_system(ops, market), market, 12)
    assert all(r.status == "CLOSED" for r in reports), [(r.date, r.status, r.detail) for r in reports if not r.ok]
    ps = stores(ops, "portfolio_states.csv")
    assert (ps["available_cash"] >= -0.05).all() and (ps["cash"] >= -0.05).all()
    assert not ops.audit.read(A.INVARIANT_VIOLATION)


def test_the_daily_loss_reference_is_the_previous_close_not_the_start_of_time(tmp_path):
    ops, market = make_env(tmp_path, 4)
    reports = run_sessions(new_system(ops, market), market, 4)
    ps = stores(ops, "portfolio_states.csv")
    ps["ts"] = pd.to_datetime(ps["timestamp"], utc=True)
    ps["sid"] = ps["prov_session_id"]
    for prev, cur in zip(reports, reports[1:]):
        prev_close = float(ps[ps["sid"] == prev.session_id]["equity"].iloc[-1])
        first = ps[ps["sid"] == cur.session_id].iloc[0]
        assert abs(float(first["daily_pnl"]) - (float(first["equity"]) - prev_close)) <= 0.05  # 'daily' P&L restarts from yesterday's close every session
    assert abs(float(ps[ps["sid"] == reports[1].session_id].iloc[0]["daily_pnl"])) < abs(float(ps["equity"].iloc[-1] - 100_000.0)) + 1e6


class _ForceHalt:
    """Fires ONE risk-limit halt (MAX_DAILY_LOSS) at the Nth evaluation of the halt condition, then behaves normally."""

    def __init__(self, at):
        from apex.intraday.risk_engine import RiskEngine
        self.cls, self.orig, self.n, self.at = RiskEngine, RiskEngine.check_halt_conditions, 0, at
        outer = self

        def patched(engine, state):
            outer.n += 1
            if outer.n == outer.at:
                return ("MAX_DAILY_LOSS", 0.06, 0.05)
            return outer.orig(engine, state)
        RiskEngine.check_halt_conditions = patched  # type: ignore[method-assign]

    def restore(self):
        self.cls.check_halt_conditions = self.orig  # type: ignore[method-assign]


def test_a_risk_limit_halt_keeps_the_session_in_exits_only_mode_and_it_still_closes(tmp_path):
    ops, market = make_env(tmp_path, 8)
    system = new_system(ops, market)
    run_sessions(system, market, 2)
    entries_before = len(stores(ops, "trade_ledger.csv"))
    f = _ForceHalt(at=3)  # early in session 2
    try:
        r = system.run_session(plan(market, 2))
    finally:
        f.restore()
    assert r.status == "CLOSED" and r.cycles_run == len(plan(market, 2).cycle_times)  # the halt did NOT abort the day: exits stay available, the day closes and reconciles
    assert system.rt.engine.risk_engine.is_halted and system.rt.engine.risk_engine.active_halt.halt_reason == "MAX_DAILY_LOSS"
    assert len(stores(ops, "trade_ledger.csv")) == entries_before  # ...and no new entry was opened once the halt fired
    ev = stores(ops, "portfolio_events.csv")
    assert "PORTFOLIO_RISK_HALT" in set(ev["event_type"])
    from apex.ops.evidence import evidence_dir
    ed = __import__("json").loads((evidence_dir(ops, r.session_id) / "risk_events.json").read_text())
    assert any(e["event_type"] == "PORTFOLIO_RISK_HALT" for e in ed["portfolio_events"])
    nxt = system.run_session(plan(market, 3))
    assert nxt.status == "CLOSED" and system.rt.engine.risk_engine.is_halted  # the halt persists across sessions: clearing it is an explicit human act


def test_a_persisted_risk_halt_is_cleared_only_by_an_explicit_audited_resume(tmp_path):
    ops, market = make_env(tmp_path, 8)
    system = new_system(ops, market)
    run_sessions(system, market, 1)
    f = _ForceHalt(at=2)
    try:
        system.run_session(plan(market, 1))
    finally:
        f.restore()
    assert system.rt.engine.risk_engine.is_halted
    resumed = new_system(ops, market)
    r = resumed.run_session(plan(market, 2), resume_halt=("nehemiah", "reviewed the drawdown; conditions normalised"))
    assert r.status == "CLOSED" and not resumed.rt.engine.risk_engine.is_halted
    ev = [e for e in ops.audit.read(A.RISK_HALT) if e["ids"].get("action") == "RESUMED"]
    assert len(ev) == 1 and "nehemiah" in ev[0]["detail"] and ev[0]["severity"] == "WARNING" and ev[0]["ids"]["halt"] == "MAX_DAILY_LOSS"


def test_an_integrity_halt_is_never_treated_as_a_tolerated_risk_halt(tmp_path):
    from apex.ops.system import risk_limit_halt
    ops, market = make_env(tmp_path, 3)
    system = new_system(ops, market)
    run_sessions(system, market, 1)
    rt = system.rt
    rt.engine.risk_engine.halt(pd.Timestamp("2024-03-01 20:00", tz="UTC"), "RECONCILIATION_FAILURE")
    rt.state = S.HALTED
    assert not risk_limit_halt(rt)
    rt.engine.risk_engine.halt(pd.Timestamp("2024-03-01 20:00", tz="UTC"), "MAX_PORTFOLIO_DRAWDOWN")
    assert risk_limit_halt(rt)
