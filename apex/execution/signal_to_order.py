"""The actual signal -> order loop (Volume IX, "Execution Decision Layer").

One call = one day's decision: pull the latest data, run the ensemble, size
the position, compare to what's currently held at the broker, and submit the
delta as a single market order (or do nothing if it's not worth trading).
Meant to be run once per trading day (the underlying signal has a 5-day
horizon; there's no reason to run this more often than daily).

Regime gating is on by default and deliberately not an afterthought: research
so far (see apex/research/regime_analysis.py and the SPY backtest results)
found NO validated timing edge for this ensemble except within Bull regimes
(Low or High Vol) -- pooled and market-neutral versions both failed
validation. Defaulting `gate_by_regime=True` means this loop only trades when
the *validated* condition holds; anyone turning it off is knowingly trading
an unvalidated signal, not doing so by accident.
"""

from dataclasses import dataclass
from typing import Callable

import pandas as pd

from apex.data.loader import load_ohlcv
from apex.data.providers.base import DataProvider
from apex.ensemble.aggregation import EnsembleModel
from apex.execution.broker.base import Broker
from apex.portfolio.sizing import SizingContext, volatility_target_sizing
from apex.regime.labeling import threshold_regime

BULL_REGIMES = {"Bull / Low Vol", "Bull / High Vol"}

# Orders in any status NOT in this set are treated as still open/pending for
# the duplicate-order check below -- erring toward blocking a legitimate new
# order rather than risking a real duplicate (Volume IX's execution
# checklist explicitly calls for this check; found the hard way when running
# the job twice in a row submitted two live paper orders for the same delta).
TERMINAL_ORDER_STATUSES = {"filled", "canceled", "expired", "rejected", "replaced", "done_for_day"}


@dataclass
class ExecutionDecision:
    timestamp: str
    ticker: str
    close_price: float
    regime: str | None
    gated_flat: bool
    expected_return: float
    confidence: float
    forecast_vol: float
    target_position_frac: float
    account_equity: float
    target_qty: int
    current_qty: int
    delta_qty: int
    action: str  # "buy", "sell", or "hold"
    dry_run: bool
    order_id: str | None = None
    blocked_duplicate_order: bool = False


def run_signal_to_order(
    ticker: str,
    broker: Broker,
    data_provider: DataProvider,
    model_factory: Callable[[], EnsembleModel],
    sizing_fn: Callable[[SizingContext], float] = volatility_target_sizing,
    lookback_years: int = 10,
    gate_by_regime: bool = True,
    qualifying_regimes: set[str] | None = None,
    min_trade_dollars: float = 100.0,
    dry_run: bool = False,
) -> ExecutionDecision:
    if qualifying_regimes is None:
        qualifying_regimes = BULL_REGIMES
    end = pd.Timestamp.today().strftime("%Y-%m-%d")
    start = (pd.Timestamp.today() - pd.DateOffset(years=lookback_years)).strftime("%Y-%m-%d")
    df, _ = load_ohlcv(data_provider, ticker, start, end)
    close = df["close"]
    features = df[[]]

    model = model_factory()
    model.fit(features, close)
    output = model.predict(features, close)

    expected_return = float(output.expected_return.iloc[-1])
    confidence = float(output.confidence.iloc[-1])
    forecast_vol = float(output.expected_volatility.iloc[-1])
    close_price = float(close.iloc[-1])
    timestamp = str(close.index[-1])

    regime = None
    gated_flat = False
    if gate_by_regime:
        regimes = threshold_regime(close)
        regime = str(regimes.iloc[-1]) if len(regimes) else None
        gated_flat = regime not in qualifying_regimes

    if gated_flat or pd.isna(expected_return) or pd.isna(confidence) or pd.isna(forecast_vol):
        target_frac = 0.0
    else:
        ctx = SizingContext(expected_return=expected_return, confidence=confidence, forecast_vol=forecast_vol)
        computed = sizing_fn(ctx)
        target_frac = 0.0 if pd.isna(computed) else computed

    account = broker.account()
    target_qty = int(round(target_frac * account.equity / close_price)) if close_price > 0 else 0

    current_qty = 0
    for p in broker.positions():
        if p.symbol == ticker:
            current_qty = int(round(p.qty))
            break

    delta_qty = target_qty - current_qty
    delta_dollars = abs(delta_qty) * close_price

    order_id = None
    blocked_duplicate_order = False
    if delta_qty == 0 or delta_dollars < min_trade_dollars:
        action = "hold"
    else:
        action = "buy" if delta_qty > 0 else "sell"
        open_orders_for_ticker = [
            o for o in broker.recent_orders() if o.symbol == ticker and o.status not in TERMINAL_ORDER_STATUSES
        ]
        if open_orders_for_ticker:
            blocked_duplicate_order = True
            action = "hold"
        elif not dry_run:
            result = broker.submit_market_order(ticker, abs(delta_qty), side=action)
            order_id = result.order_id

    return ExecutionDecision(
        timestamp=timestamp,
        ticker=ticker,
        close_price=close_price,
        regime=regime,
        gated_flat=gated_flat,
        expected_return=expected_return,
        confidence=confidence,
        forecast_vol=forecast_vol,
        target_position_frac=target_frac,
        account_equity=account.equity,
        target_qty=target_qty,
        current_qty=current_qty,
        delta_qty=delta_qty,
        action=action,
        dry_run=dry_run,
        order_id=order_id,
        blocked_duplicate_order=blocked_duplicate_order,
    )
