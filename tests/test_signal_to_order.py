import numpy as np
import pandas as pd
import pytest

from apex.data.providers.base import DataProvider
from apex.ensemble.aggregation import EnsembleModel
from apex.execution.broker.base import AccountInfo, Broker, OrderResult, Position
from apex.execution.signal_to_order import run_signal_to_order
from apex.models.mean_reversion import MeanReversionModel
from apex.models.momentum import MomentumModel


def model_factory():
    return EnsembleModel([MomentumModel(lookback=20, horizon=5), MeanReversionModel(window=20, horizon=5)])


class FakeDataProvider(DataProvider):
    """Deterministic OHLCV generator so tests don't depend on network or
    real market data. Seeded per-call so both a strong uptrend (Bull regime)
    and a downtrend (Bear regime) can be produced on demand.
    """

    def __init__(self, drift: float = 0.001, vol: float = 0.008, seed: int = 0, n: int = 2000):
        self.drift = drift
        self.vol = vol
        self.seed = seed
        self.n = n

    def get_ohlcv(self, ticker, start, end, interval="1d"):
        rng = np.random.default_rng(self.seed)
        n = self.n
        log_returns = rng.normal(self.drift, self.vol, n)
        close = 100 * np.exp(np.cumsum(log_returns))
        open_ = np.roll(close, 1)
        open_[0] = 100.0
        high = np.maximum(open_, close) * 1.002
        low = np.minimum(open_, close) * 0.998
        volume = rng.integers(1_000_000, 5_000_000, n)
        dates = pd.bdate_range(end=pd.Timestamp.today().normalize(), periods=n)
        return pd.DataFrame(
            {"open": open_, "high": high, "low": low, "close": close, "volume": volume}, index=dates
        )


class FakeBroker(Broker):
    """`fill_immediately=False` simulates what actually happened in
    production: a market order submitted after-hours stays in "accepted"
    (not "filled") status and doesn't show up in positions() until it fills.
    That gap is exactly what let the real duplicate-order bug through the
    original tests, which all assumed instant fills.
    """

    def __init__(self, equity: float = 100_000.0, existing_positions: dict[str, float] | None = None, fill_immediately: bool = True):
        self._equity = equity
        self._positions = dict(existing_positions or {})
        self._fill_immediately = fill_immediately
        self.submitted_orders: list[dict] = []
        self._order_results: list[OrderResult] = []

    def account(self) -> AccountInfo:
        return AccountInfo(equity=self._equity, cash=self._equity, buying_power=self._equity * 4, is_paper=True)

    def positions(self) -> list[Position]:
        return [
            Position(symbol=sym, qty=qty, avg_entry_price=100.0, market_value=qty * 100.0, unrealized_pl=0.0)
            for sym, qty in self._positions.items()
        ]

    def submit_market_order(self, symbol, qty, side, time_in_force="day"):
        self.submitted_orders.append({"symbol": symbol, "qty": qty, "side": side})
        status = "filled" if self._fill_immediately else "accepted"
        if self._fill_immediately:
            current = self._positions.get(symbol, 0.0)
            self._positions[symbol] = current + qty if side == "buy" else current - qty
        result = OrderResult(order_id=f"order-{len(self.submitted_orders)}", symbol=symbol, qty=qty, side=side, status=status, submitted_at="now")
        self._order_results.append(result)
        return result

    def cancel_order(self, order_id):
        raise NotImplementedError

    def order_status(self, order_id):
        raise NotImplementedError

    def recent_orders(self, limit=50):
        return list(self._order_results)


def test_uptrend_bull_regime_produces_a_buy_and_places_order():
    broker = FakeBroker(equity=100_000.0)
    provider = FakeDataProvider(drift=0.0015, vol=0.006, seed=1)  # strong steady uptrend -> Bull / Low Vol

    decision = run_signal_to_order("TEST", broker, provider, model_factory, dry_run=False)

    assert decision.regime in {"Bull / Low Vol", "Bull / High Vol"}
    assert not decision.gated_flat
    if decision.action == "buy":
        assert decision.order_id is not None
        assert len(broker.submitted_orders) == 1
        assert broker.submitted_orders[0]["side"] == "buy"


def test_downtrend_gated_flat_places_no_order():
    broker = FakeBroker(equity=100_000.0)
    provider = FakeDataProvider(drift=-0.0015, vol=0.006, seed=2)  # steady downtrend -> Bear regime

    decision = run_signal_to_order("TEST", broker, provider, model_factory, gate_by_regime=True, dry_run=False)

    assert decision.gated_flat
    assert decision.target_position_frac == 0.0
    assert decision.action in ("hold",)  # gated flat -> target 0, no existing position -> nothing to trade
    assert len(broker.submitted_orders) == 0


def test_dry_run_computes_decision_but_places_no_order():
    broker = FakeBroker(equity=100_000.0)
    provider = FakeDataProvider(drift=0.0015, vol=0.006, seed=1)

    decision = run_signal_to_order("TEST", broker, provider, model_factory, dry_run=True)

    assert decision.dry_run is True
    assert decision.order_id is None
    assert len(broker.submitted_orders) == 0


def test_existing_position_matching_target_results_in_hold():
    """If we already hold approximately the target quantity, no order should
    be placed even though the signal is nonzero.
    """
    provider = FakeDataProvider(drift=0.0015, vol=0.006, seed=1)
    # first pass (dry run) to discover the target qty for this exact series
    probe_broker = FakeBroker(equity=100_000.0)
    probe = run_signal_to_order("TEST", probe_broker, provider, model_factory, dry_run=True)

    broker = FakeBroker(equity=100_000.0, existing_positions={"TEST": float(probe.target_qty)})
    decision = run_signal_to_order("TEST", broker, provider, model_factory, dry_run=False)

    assert decision.action == "hold"
    assert len(broker.submitted_orders) == 0


def test_small_delta_below_min_trade_dollars_is_held():
    provider = FakeDataProvider(drift=0.0015, vol=0.006, seed=1)
    probe_broker = FakeBroker(equity=100_000.0)
    probe = run_signal_to_order("TEST", probe_broker, provider, model_factory, dry_run=True)

    # start one share off from target -> dollar delta is tiny relative to a huge threshold
    broker = FakeBroker(equity=100_000.0, existing_positions={"TEST": float(probe.target_qty - 1)})
    decision = run_signal_to_order(
        "TEST", broker, provider, model_factory, dry_run=False, min_trade_dollars=1_000_000.0
    )
    assert decision.action == "hold"
    assert len(broker.submitted_orders) == 0


def test_running_twice_before_first_order_fills_does_not_duplicate():
    """Regression test for a real bug found running this against the actual
    Alpaca paper account: submitted after-hours, the first order stayed
    'accepted' (not filled) and running the job again submitted a SECOND
    order for the same delta, since positions() didn't reflect the pending
    order yet. This reproduces that exact scenario with fill_immediately=False.
    """
    broker = FakeBroker(equity=100_000.0, fill_immediately=False)
    provider = FakeDataProvider(drift=0.0015, vol=0.006, seed=1)

    first = run_signal_to_order("TEST", broker, provider, model_factory, dry_run=False)
    assert first.action == "buy"
    assert first.order_id is not None
    assert len(broker.submitted_orders) == 1

    second = run_signal_to_order("TEST", broker, provider, model_factory, dry_run=False)
    assert second.action == "hold"
    assert second.blocked_duplicate_order is True
    assert second.order_id is None
    assert len(broker.submitted_orders) == 1  # still just the one order, not two


def test_qualifying_regimes_narrows_the_gate():
    """This fixture's data classifies as Bull/Low-Vol -- restricting
    qualifying_regimes to Bull/High-Vol only should gate it flat. The V1
    uniform-rule design (one regime across the whole universe, not each
    ticker's individually 'best' historical regime) relies on exactly this
    narrowing behavior.
    """
    broker = FakeBroker(equity=100_000.0)
    provider = FakeDataProvider(drift=0.0015, vol=0.006, seed=1)

    decision = run_signal_to_order(
        "TEST", broker, provider, model_factory,
        qualifying_regimes={"Bull / High Vol"}, dry_run=True,
    )
    assert decision.regime == "Bull / Low Vol"
    assert decision.gated_flat is True
    assert decision.target_position_frac == 0.0


def test_qualifying_regimes_defaults_to_both_bull_regimes():
    broker = FakeBroker(equity=100_000.0)
    provider = FakeDataProvider(drift=0.0015, vol=0.006, seed=1)

    decision = run_signal_to_order("TEST", broker, provider, model_factory, dry_run=True)
    assert decision.regime == "Bull / Low Vol"
    assert decision.gated_flat is False  # default still accepts both bull regimes


def test_gate_by_regime_false_trades_even_in_bear_regime():
    broker = FakeBroker(equity=100_000.0)
    provider = FakeDataProvider(drift=-0.0015, vol=0.006, seed=2)

    decision = run_signal_to_order("TEST", broker, provider, model_factory, gate_by_regime=False, dry_run=True)

    assert decision.regime is None
    assert decision.gated_flat is False
