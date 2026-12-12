"""Phase 12 -- quant architecture unification: typed events, target weights, the pipeline protocols, the event bus and
deterministic replay (section 12.8). Everything here is additive; none of it is on the live entry/exit/order path."""

from pathlib import Path

import pandas as pd
import pytest

from apex.intraday.risk_engine import RiskLimits
from apex.ops import static_audit as SA
from apex.quant import pipeline as PL
from apex.quant.event_bus import EventBus
from apex.quant.events import Event, EventValidationError, from_fill, from_paper_order, from_signal_observation
from apex.quant.provenance import VersionStamp, from_repo_state
from apex.quant.replay import project_and_store, project_session, replay_session, session_version, verify_against_stores
from apex.quant.target_weights import (ANALYSIS_LABEL, PortfolioAdjustment, TargetPortfolio, TargetWeightError, TargetWeightTranslator, naive_vol_target_weights)
from tests.p10_fixtures import make_env, new_system, run_sessions

ROOT = Path(__file__).resolve().parents[1]


class _Obs:
    def __init__(self, ticker, signal, confidence, forecast_vol):
        self.ticker, self.signal, self.confidence, self.forecast_vol = ticker, signal, confidence, forecast_vol


def _sig(ticker="SPY", signal=0.01, confidence=0.8, forecast_vol=0.02, market_ts="2026-01-05T14:35:00+00:00"):
    class S:
        pass
    s = S()
    s.ticker, s.signal, s.confidence, s.forecast_vol, s.regime = ticker, signal, confidence, forecast_vol, "Bull / Low Vol"
    s.market_timestamp, s.evaluation_timestamp = pd.Timestamp(market_ts), pd.Timestamp(market_ts) + pd.Timedelta(seconds=1)
    s.model_version, s.strategy_version, s.signal_kind = "apex-v1-ensemble", "APEX-V1", "INTRADAY_SIGNAL"
    return s


# ================================================================== events
def test_an_event_carries_the_common_envelope_and_a_deterministic_id():
    e1 = from_signal_observation(_sig(), now=pd.Timestamp("2026-01-05T14:35:01+00:00"), session_id="SES-1", version=VersionStamp("c1", "SYS"))
    e2 = from_signal_observation(_sig(), now=pd.Timestamp("2026-01-05T14:35:01+00:00"), session_id="SES-1", version=VersionStamp("c1", "SYS"))
    for e in (e1, e2):
        for f in ("event_id", "event_type", "timestamp", "market_timestamp", "source", "version", "payload"):
            assert hasattr(e, f), f
    assert e1.event_id == e2.event_id  # re-projecting the same source record twice yields the same id
    e3 = from_signal_observation(_sig(signal=0.02), now=pd.Timestamp("2026-01-05T14:35:01+00:00"), session_id="SES-1")
    assert e3.event_id != e1.event_id  # different content, different id


def test_an_unknown_event_type_and_a_naive_or_future_timestamp_are_rejected():
    with pytest.raises(EventValidationError, match="unknown event_type"):
        Event("NOT_A_TYPE", "2026-01-05T14:35:00+00:00", "x", {}, {})
    with pytest.raises(Exception):
        Event("SIGNAL", "2026-01-05 14:35:00", "x", {}, {})  # naive -- require_aware rejects it
    with pytest.raises(Exception):
        Event("SIGNAL", "2026-01-05T14:35:00+00:00", "x", {}, {}, market_timestamp="2026-01-05 09:00:00")


def test_the_signal_order_and_fill_adapters_carry_the_expected_payload_fields():
    e = from_signal_observation(_sig(ticker="XLF", signal=-0.02), now=pd.Timestamp("2026-01-05T14:35:01+00:00"), session_id="SES-1")
    assert e.event_type == "SIGNAL" and e.payload["ticker"] == "XLF" and e.payload["signal"] == -0.02 and e.payload["regime"] == "Bull / Low Vol"

    class O:
        pass
    o = O()
    o.order_id, o.ticker, o.direction, o.quantity, o.remaining_quantity = "ORD-1", "SPY", "buy", 10.0, 10.0
    o.status, o.expected_price, o.execution_price, o.fees = "CREATED", 500.0, None, 0.0
    o.strategy_id, o.asset_class, o.candidate_id, o.submitted_timestamp = "APEX-V1", "ETF", "CAND-1", pd.Timestamp("2026-01-05T14:35:00+00:00")
    eo = from_paper_order(o, now=pd.Timestamp("2026-01-05T14:35:01+00:00"), session_id="SES-1")
    assert eo.event_type == "ORDER" and eo.payload["order_id"] == "ORD-1" and eo.payload["status"] == "CREATED"

    class F:
        pass
    f = F()
    f.fill_id, f.order_id, f.quantity, f.price, f.timestamp = "FILL-1", "ORD-1", 10.0, 501.0, pd.Timestamp("2026-01-05T14:35:02+00:00")
    ef = from_fill(f, "SPY", session_id="SES-1")
    assert ef.event_type == "FILL" and ef.payload["fill_id"] == "FILL-1" and ef.payload["ticker"] == "SPY"


def test_version_stamp_from_repo_state_marks_a_dirty_tree():
    class RS:
        git_commit, working_tree_clean = "abc123", True
    assert from_repo_state(RS(), "SYS").code_version == "abc123"
    RS.working_tree_clean = False
    assert from_repo_state(RS(), "SYS").code_version == "dirty:abc123"


# ================================================================== event bus
def test_append_is_idempotent_and_seq_is_ordered(tmp_path):
    bus = EventBus(tmp_path / "events.jsonl")
    e = from_signal_observation(_sig(), now=pd.Timestamp("2026-01-05T14:35:01+00:00"), session_id="SES-1")
    assert bus.append(e) is True and bus.append(e) is False  # second append of the SAME event is a no-op
    assert len(bus.read_all()) == 1
    e2 = from_signal_observation(_sig(ticker="XLF"), now=pd.Timestamp("2026-01-05T14:36:01+00:00"), session_id="SES-1")
    assert bus.append_all([e, e2]) == 1  # e was already there; only e2 is new
    rows = bus.read_ordered()
    assert [r["seq"] for r in rows] == [1, 2] and bus.verify_order() == []


def test_verify_order_catches_a_backwards_timestamp_within_one_stream(tmp_path):
    bus = EventBus(tmp_path / "events.jsonl")
    bus.append(from_signal_observation(_sig(ticker="SPY", market_ts="2026-01-05T14:40:00+00:00"), now=pd.Timestamp("2026-01-05T14:40:01+00:00"), session_id="SES-1"))
    bus.append(from_signal_observation(_sig(ticker="SPY", market_ts="2026-01-05T14:35:00+00:00"), now=pd.Timestamp("2026-01-05T14:40:02+00:00"), session_id="SES-1"))
    problems = bus.verify_order()
    assert problems and "backwards" in problems[0].detail


def test_independent_streams_do_not_interfere(tmp_path):
    bus = EventBus(tmp_path / "events.jsonl")
    bus.append(from_signal_observation(_sig(ticker="SPY", market_ts="2026-01-05T14:40:00+00:00"), now=pd.Timestamp("2026-01-05T14:40:01+00:00"), session_id="SES-1"))
    bus.append(from_signal_observation(_sig(ticker="XLF", market_ts="2026-01-05T14:30:00+00:00"), now=pd.Timestamp("2026-01-05T14:40:02+00:00"), session_id="SES-1"))
    assert bus.verify_order() == []  # XLF's earlier timestamp does not conflict with SPY's stream


def test_by_type_filters_correctly(tmp_path):
    bus = EventBus(tmp_path / "events.jsonl")
    bus.append(from_signal_observation(_sig(), now=pd.Timestamp("2026-01-05T14:35:01+00:00"), session_id="SES-1"))
    assert len(bus.by_type("SIGNAL")) == 1 and bus.by_type("ORDER") == []


# ================================================================== replay: deterministic reconstruction from a real session
def _one_session(tmp_path, sessions=3):
    ops, market = make_env(tmp_path, sessions)
    system = new_system(ops, market)
    reps = run_sessions(system, market, 1)
    return ops, market, reps[0]


def test_project_and_replay_reconstructs_signals_orders_fills_and_portfolio(tmp_path):
    ops, market, rep = _one_session(tmp_path)
    events = project_session(ops, rep.session_id)
    assert events and {e.event_type for e in events} >= {"SIGNAL"}
    result = replay_session([e.as_dict() for e in events])
    assert result.event_count == len(events)
    assert set(result.signals) <= set(market.tickers)
    problems = verify_against_stores(ops, rep.session_id, result)
    assert problems == [], problems  # the deterministic-replay proof: reconstruction matches the authoritative stores


def test_reprojecting_an_unchanged_session_is_idempotent(tmp_path):
    ops, market, rep = _one_session(tmp_path)
    bus_path = tmp_path / "session_events.jsonl"
    first = project_and_store(ops, rep.session_id, bus_path)
    second = project_and_store(ops, rep.session_id, bus_path)
    assert first > 0 and second == 0  # nothing new is appended on the second, identical projection
    assert EventBus(bus_path).verify_order() == []


def test_every_event_is_stamped_with_the_sessions_own_version_provenance_not_a_guess(tmp_path):
    ops, market, rep = _one_session(tmp_path)
    v = session_version(ops, rep.session_id)
    assert v is not None and v.strategy_version == "APEX-V1" and v.model_version and v.system_version and v.code_version
    events = project_session(ops, rep.session_id)  # no `version=` passed -- it must be derived, not defaulted to empty
    assert events and all(e.version == v.as_dict() for e in events)
    # an event explicitly given a different stamp keeps it (the derived default is a default, not forced)
    other = VersionStamp("other-commit", "OTHER-SYS")
    overridden = project_session(ops, rep.session_id, version=other)
    assert all(e.version == other.as_dict() for e in overridden)


def test_a_multi_asset_session_projects_every_traded_asset_independently(tmp_path):
    ops, market, rep = _one_session(tmp_path, sessions=1)
    events = project_session(ops, rep.session_id)
    sig_tickers = {e.payload["ticker"] for e in events if e.event_type == "SIGNAL"}
    assert sig_tickers  # at least one asset produced signal events; each is present independently of the others
    result = replay_session([e.as_dict() for e in events])
    for tk in sig_tickers:
        assert tk in result.signals and result.signals[tk]  # no asset's signal history is empty because another asset had trouble


def test_replay_reconstructs_orders_and_fills_from_a_multi_session_run(tmp_path):
    ops, market, _ = _one_session(tmp_path, sessions=4)
    ops2, market2 = make_env(tmp_path.parent / (tmp_path.name + "_b"), 4)
    system = new_system(ops2, market2)
    reps = run_sessions(system, market2, 4)
    traded = next((r for r in reps if r.status == "CLOSED"), reps[0])
    events = project_session(ops2, traded.session_id)
    result = replay_session([e.as_dict() for e in events])
    problems = verify_against_stores(ops2, traded.session_id, result)
    assert problems == [], problems


# ================================================================== target weights
def test_target_portfolio_validates_its_own_invariants():
    with pytest.raises(TargetWeightError, match="sum"):
        TargetPortfolio(weights={"SPY": 0.5}, cash_weight=0.0, as_of="2026-01-05")  # 0.5 + 0.0 != 1.0
    with pytest.raises(TargetWeightError, match="label"):
        TargetPortfolio(weights={}, cash_weight=1.0, as_of="2026-01-05", label="ACTIVE_PAPER")
    with pytest.raises(TargetWeightError, match="max_position_weight"):
        TargetPortfolio(weights={"SPY": 0.9}, cash_weight=0.1, as_of="2026-01-05", max_position_weight=0.25)
    ok = TargetPortfolio(weights={"SPY": 0.2, "XLF": -0.1}, cash_weight=0.7, as_of="2026-01-05")
    assert ok.label == ANALYSIS_LABEL


def test_naive_vol_target_weights_is_sign_and_confidence_and_vol_aware_and_never_invents_zero_confidence_positions():
    obs = [_Obs("SPY", 0.02, 0.8, 0.02), _Obs("XLF", -0.01, 0.5, 0.01), _Obs("TLT", 0.03, 0.0, 0.02), _Obs("AGG", 0.0, 0.9, 0.02)]
    tp = naive_vol_target_weights(obs, vol_target=0.05, max_gross=0.5, max_position_weight=0.25)
    assert tp.weights["SPY"] > 0 and tp.weights["XLF"] < 0
    assert "TLT" not in tp.weights and "AGG" not in tp.weights  # zero confidence / zero signal never gets a position
    assert all(abs(w) <= 0.25 + 1e-9 for w in tp.weights.values())
    assert sum(abs(w) for w in tp.weights.values()) <= 0.5 + 1e-6


def test_gross_exposure_is_scaled_down_never_up():
    obs = [_Obs(f"T{i}", 0.02, 1.0, 0.005) for i in range(6)]  # would want far more than max_gross unclipped
    tp = naive_vol_target_weights(obs, vol_target=0.05, max_gross=0.3, max_position_weight=1.0)
    assert sum(abs(w) for w in tp.weights.values()) <= 0.3 + 1e-6
    tiny = naive_vol_target_weights([_Obs("SPY", 0.001, 0.1, 1.0)], vol_target=0.05, max_gross=0.9, max_position_weight=1.0)
    assert sum(abs(w) for w in tiny.weights.values()) < 0.9  # well under gross cap -- never scaled UP to use it


def test_translator_computes_adjustments_labeled_analysis_and_respects_the_frozen_risk_limits():
    tp = TargetPortfolio(weights={"SPY": 0.2, "XLF": -0.1}, cash_weight=0.7, as_of="2026-01-05")
    tr = TargetWeightTranslator(RiskLimits(max_position_weight_pct=0.25, max_single_position_value=1_000_000.0, max_gross_exposure_pct=1.0))
    adj = tr.translate(tp, current_prices={"SPY": 500.0, "XLF": 40.0}, current_quantities={"SPY": 0.0, "XLF": 0.0}, equity=100_000.0)
    by_sym = {a.symbol: a for a in adj}
    assert by_sym["SPY"].target_weight == pytest.approx(0.2) and by_sym["SPY"].requested_quantity == pytest.approx(0.2 * 100_000 / 500)
    assert all(a.label == ANALYSIS_LABEL for a in adj)
    with pytest.raises(TargetWeightError):
        PortfolioAdjustment("SPY", 0.0, 0.2, 0.2, 0.0, 0.0, "x", label="ACTIVE_PAPER")


def test_translator_clips_to_max_position_weight_and_max_single_position_value():
    tp = TargetPortfolio(weights={"SPY": 0.4}, cash_weight=0.6, as_of="2026-01-05", max_position_weight=0.5)
    tr = TargetWeightTranslator(RiskLimits(max_position_weight_pct=0.25, max_single_position_value=1_000_000.0, max_gross_exposure_pct=1.0))
    adj = tr.translate(tp, current_prices={"SPY": 500.0}, current_quantities={"SPY": 0.0}, equity=100_000.0)[0]
    assert adj.target_weight == pytest.approx(0.25) and "clipped" in adj.reason

    tr2 = TargetWeightTranslator(RiskLimits(max_position_weight_pct=1.0, max_single_position_value=10_000.0, max_gross_exposure_pct=1.0))
    adj2 = tr2.translate(TargetPortfolio(weights={"SPY": 0.4}, cash_weight=0.6, as_of="2026-01-05", max_position_weight=1.0),
                         current_prices={"SPY": 500.0}, current_quantities={"SPY": 0.0}, equity=100_000.0)[0]
    assert abs(adj2.target_weight * 100_000.0) == pytest.approx(10_000.0, abs=1.0)


def test_translator_scales_the_whole_book_down_when_gross_exceeds_the_limit():
    tp = TargetPortfolio(weights={"SPY": 0.3, "XLF": 0.3}, cash_weight=0.4, as_of="2026-01-05", max_position_weight=0.5)
    tr = TargetWeightTranslator(RiskLimits(max_position_weight_pct=0.5, max_single_position_value=1_000_000.0, max_gross_exposure_pct=0.4))
    adj = tr.translate(tp, current_prices={"SPY": 500.0, "XLF": 40.0}, current_quantities={"SPY": 0.0, "XLF": 0.0}, equity=100_000.0)
    assert sum(abs(a.target_weight) for a in adj) <= 0.4 + 1e-6


def test_translator_rejects_nonpositive_equity():
    tr = TargetWeightTranslator()
    with pytest.raises(TargetWeightError):
        tr.translate(TargetPortfolio(weights={}, cash_weight=1.0, as_of="x"), {}, {}, equity=0.0)


# ================================================================== pipeline protocols (structural fit, no rewrite)
def test_existing_apex_types_already_satisfy_the_protocols_structurally():
    """Real instances of the EXISTING spec classes, checked against the new Protocols with isinstance -- a genuine
    structural-typing proof, not a hand-wave: none of these classes was touched to make this pass."""
    from tests.lab_fixtures import arm, dataset_definition, make_spec
    from apex.research_lab.features import V1_FEATURE_SET
    from apex.research_lab.spec import LabelSpec

    assert isinstance(dataset_definition(), PL.Dataset)
    assert isinstance(V1_FEATURE_SET, PL.FeatureSet)
    assert isinstance(LabelSpec(), PL.LabelSet)
    assert isinstance(arm("baseline"), PL.Strategy)
    assert isinstance(make_spec(), PL.Experiment)

    from apex.ops.signals import FrozenV1SignalSource
    assert hasattr(FrozenV1SignalSource, "observations")  # SignalModel shape (constructing one needs a frozen artifact; see test_p10/p11 for that)
    from apex.research_lab.models import ModelAdapter
    assert hasattr(ModelAdapter, "fit") and hasattr(ModelAdapter, "predict")  # Model shape (fit/predict, via the ABC's public wrappers)

    from apex.quant.target_weights import TargetWeightTranslator
    assert isinstance(TargetWeightTranslator(), PL.PortfolioConstructor)


def test_risk_model_and_execution_model_and_evaluator_adapters_delegate_without_reimplementing():
    from apex.intraday.risk_engine import RiskEngine
    from apex.intraday.portfolio_state import PortfolioState, RiskState, TradingState
    eng = RiskEngine(RiskLimits())
    adapter = PL.RiskModelAdapter(eng)
    now = pd.Timestamp("2026-01-05T14:35:00+00:00")
    ps = PortfolioState(portfolio_id="p1", timestamp=now, cash=100_000.0, reserved_cash=0.0, available_cash=100_000.0, gross_exposure=0.0, net_exposure=0.0,
                        equity=100_000.0, unrealized_pnl=0.0, realized_pnl=0.0, total_pnl=0.0, daily_pnl=0.0, peak_equity=100_000.0, drawdown=0.0,
                        open_position_count=0, long_exposure=0.0, short_exposure=0.0, options_exposure=0.0, etf_exposure=0.0,
                        risk_state=RiskState.NORMAL, trading_state=TradingState.ACTIVE)
    d1 = eng.evaluate_entry("SPY", "ETF", "buy", 1_000.0, ps, [], 10.0)
    d2 = adapter.evaluate("SPY", "ETF", "buy", 1_000.0, ps, [], 10.0)
    assert d1.approved == d2.approved and d1.reason_codes == d2.reason_codes  # same call, same engine, same answer

    from apex.intraday.execution_model import ExecutionConfig, simulate_fill
    cfg = ExecutionConfig()
    now = pd.Timestamp("2026-01-05T14:35:00+00:00")
    direct = simulate_fill(direction="buy", quantity=10.0, quote_timestamp=now, bid=99.9, ask=100.1, last=100.0, config=cfg)
    via = PL.ExecutionModelAdapter(cfg).simulate(direction="buy", quantity=10.0, quote_timestamp=now, bid=99.9, ask=100.1, last=100.0)
    assert direct.execution_price == via.execution_price

    from apex.performance.metrics import MetricConfig, return_metrics
    rets = pd.Series([0.001, -0.002, 0.003, 0.0005], index=pd.bdate_range("2026-01-05", periods=4))
    cfg2 = MetricConfig()
    assert PL.Phase7Evaluator(cfg2).evaluate(rets) == return_metrics(rets, cfg2)


# ================================================================== static isolation audit
def test_the_target_weight_layer_cannot_reach_order_submission_code():
    assert SA.quant_analysis_cannot_submit_orders(ROOT) == []
    assert "quant_analysis_cannot_submit_orders" in SA.full_audit(ROOT)


def test_full_audit_still_reports_no_live_brokerage_path_with_phase_12_added():
    assert SA.live_order_submission_possible(ROOT) is False
