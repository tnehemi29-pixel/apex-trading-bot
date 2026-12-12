"""Run the actual signal -> order loop once, against the real Alpaca paper
account. Defaults to dry_run=True (prints the decision, places nothing) --
pass --live to actually submit the order.

Usage:
  python scripts/run_signal_to_order.py SPY            # preview only
  python scripts/run_signal_to_order.py SPY --live      # actually submit
"""

import sys
from functools import partial
from pathlib import Path

from dotenv import load_dotenv

from apex.data.providers.yfinance_provider import YFinanceProvider
from apex.ensemble.aggregation import EnsembleModel
from apex.execution.broker.alpaca_paper import AlpacaPaperBroker
from apex.execution.signal_to_order import run_signal_to_order
from apex.models.mean_reversion import MeanReversionModel
from apex.models.momentum import MomentumModel
from apex.portfolio.sizing import volatility_target_sizing

load_dotenv(Path(__file__).resolve().parent.parent / ".env")

# Smaller size on the SAME validated signal (5-day horizon, Bull-regime
# gated) -- not a different, unvalidated strategy. Sharpe is invariant to
# uniform position scaling, so this doesn't change whether the edge is real,
# only how much risk/capital is behind it.
TARGET_ANNUAL_VOL = 0.05  # half of the originally tested 0.10
MAX_LEVERAGE = 0.5        # half of the originally tested 1.0
SIZING_FN = partial(volatility_target_sizing, target_annual_vol=TARGET_ANNUAL_VOL, max_leverage=MAX_LEVERAGE, min_confidence=0.05)


def model_factory():
    return EnsembleModel([MomentumModel(lookback=20, horizon=5), MeanReversionModel(window=20, horizon=5)])


def main():
    args = sys.argv[1:]
    live = "--live" in args
    ticker = next((a for a in args if not a.startswith("--")), "SPY")

    broker = AlpacaPaperBroker()
    decision = run_signal_to_order(
        ticker, broker, YFinanceProvider(), model_factory,
        sizing_fn=SIZING_FN, gate_by_regime=True, min_trade_dollars=100.0, dry_run=not live,
    )

    print(f"Ticker              : {decision.ticker}")
    print(f"As of               : {decision.timestamp}")
    print(f"Close price         : ${decision.close_price:,.2f}")
    print(f"Regime              : {decision.regime}  (gated flat: {decision.gated_flat})")
    print(f"Expected return     : {decision.expected_return:.4%}")
    print(f"Confidence          : {decision.confidence:.3f}")
    print(f"Forecast vol (ann.) : {decision.forecast_vol:.2%}")
    print(f"Target position     : {decision.target_position_frac:.2%} of equity")
    print(f"Account equity      : ${decision.account_equity:,.2f}")
    print(f"Target qty          : {decision.target_qty}")
    print(f"Current qty         : {decision.current_qty}")
    print(f"Delta               : {decision.delta_qty}")
    print(f"Action              : {decision.action.upper()}")
    print(f"Dry run             : {decision.dry_run}")
    if decision.order_id:
        print(f"Order submitted     : {decision.order_id}")
    elif decision.action != "hold" and decision.dry_run:
        print("(dry run -- no order submitted; rerun with --live to actually place it)")


if __name__ == "__main__":
    main()
