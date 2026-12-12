import math

import numpy as np
import pandas as pd

from apex.portfolio.sizing import (
    SizingContext,
    confidence_scaled_sizing,
    demean_positions_causal,
    volatility_target_sizing,
)


def test_confidence_scaled_sign_and_magnitude():
    ctx = SizingContext(expected_return=0.02, confidence=0.3, forecast_vol=0.15)
    assert confidence_scaled_sizing(ctx) == 0.3

    ctx_neg = SizingContext(expected_return=-0.02, confidence=0.3, forecast_vol=0.15)
    assert confidence_scaled_sizing(ctx_neg) == -0.3


def test_confidence_scaled_nan_propagates():
    ctx = SizingContext(expected_return=float("nan"), confidence=0.3, forecast_vol=0.15)
    assert math.isnan(confidence_scaled_sizing(ctx))


def test_vol_target_scales_to_target_over_forecast():
    ctx = SizingContext(expected_return=0.01, confidence=0.5, forecast_vol=0.20)
    position = volatility_target_sizing(ctx, target_annual_vol=0.10, max_leverage=2.0, min_confidence=0.05)
    assert position == 0.5  # 0.10 / 0.20


def test_vol_target_below_min_confidence_is_flat():
    ctx = SizingContext(expected_return=0.01, confidence=0.01, forecast_vol=0.20)
    position = volatility_target_sizing(ctx, min_confidence=0.05)
    assert position == 0.0


def test_vol_target_respects_leverage_cap():
    ctx = SizingContext(expected_return=0.01, confidence=0.5, forecast_vol=0.02)  # would imply 5x
    position = volatility_target_sizing(ctx, target_annual_vol=0.10, max_leverage=1.0, min_confidence=0.05)
    assert position == 1.0


def test_vol_target_negative_direction():
    ctx = SizingContext(expected_return=-0.01, confidence=0.5, forecast_vol=0.20)
    position = volatility_target_sizing(ctx, target_annual_vol=0.10, min_confidence=0.05)
    assert position == -0.5


def test_vol_target_nan_on_zero_forecast_vol():
    ctx = SizingContext(expected_return=0.01, confidence=0.5, forecast_vol=0.0)
    assert math.isnan(volatility_target_sizing(ctx))


def test_demean_positions_flat_before_min_periods():
    positions = pd.Series([0.5] * 30)
    out = demean_positions_causal(positions, min_periods=60)
    assert (out == 0.0).all()


def test_demean_positions_constant_bias_becomes_zero():
    """A strategy that's always long 0.5 has zero genuine timing information
    -- after demeaning, every value past the warm-up should be ~0.
    """
    positions = pd.Series([0.5] * 100)
    out = demean_positions_causal(positions, min_periods=10)
    assert np.allclose(out.iloc[10:], 0.0, atol=1e-9)


def test_demean_positions_preserves_deviation_from_expanding_mean():
    positions = pd.Series([1.0] * 60 + [1.0, -1.0])  # long bias, then one sharp reversal
    out = demean_positions_causal(positions, min_periods=10)
    # the reversal day should show up as strongly negative relative to the expanding average (~1.0)
    assert out.iloc[-1] < -1.5


def test_demean_positions_is_causal_not_using_future_mean():
    """Changing a value at the END of the series must not change the
    demeaned output for rows well before it.
    """
    base = pd.Series([0.3, 0.6, -0.2] * 40)
    baseline = demean_positions_causal(base, min_periods=20)

    shocked = base.copy()
    shocked.iloc[-1] = 50.0  # huge shock to the very last value only
    shocked_out = demean_positions_causal(shocked, min_periods=20)

    pd.testing.assert_series_equal(baseline.iloc[:-5], shocked_out.iloc[:-5])
