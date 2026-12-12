"""Tests for apex.intraday.strategy_gate -- confirms it reproduces
APEX-V1's own production gating/sizing decision (same functions, same
parameters as scripts/prospective_daily_job.py's QUALIFYING_REGIMES /
SIZING_FN), not a new rule.
"""

from apex.intraday.strategy_gate import APEX_V1_QUALIFYING_REGIMES, evaluate_strategy_eligibility


def test_qualifying_regime_matches_v1_production_value():
    # V1's production QUALIFYING_REGIMES is {"Bull / Low Vol"} only -- NOT
    # the broader BULL_REGIMES set signal_to_order.py defaults to.
    assert APEX_V1_QUALIFYING_REGIMES == {"Bull / Low Vol"}


def test_eligible_in_bull_low_vol_with_sufficient_confidence():
    assert evaluate_strategy_eligibility(
        regime="Bull / Low Vol", expected_return=0.02, confidence=0.5, forecast_vol=0.10,
    )


def test_not_eligible_outside_qualifying_regime():
    assert not evaluate_strategy_eligibility(
        regime="Bull / High Vol", expected_return=0.02, confidence=0.5, forecast_vol=0.10,
    )
    assert not evaluate_strategy_eligibility(
        regime="Bear / Low Vol", expected_return=0.02, confidence=0.5, forecast_vol=0.10,
    )


def test_not_eligible_when_regime_is_none():
    assert not evaluate_strategy_eligibility(regime=None, expected_return=0.02, confidence=0.5, forecast_vol=0.10)


def test_not_eligible_below_min_confidence():
    # V1's SIZING_FN uses min_confidence=0.05.
    assert not evaluate_strategy_eligibility(
        regime="Bull / Low Vol", expected_return=0.02, confidence=0.01, forecast_vol=0.10,
    )


def test_not_eligible_on_nan_inputs():
    assert not evaluate_strategy_eligibility(
        regime="Bull / Low Vol", expected_return=float("nan"), confidence=0.5, forecast_vol=0.10,
    )


def test_negative_expected_return_is_still_eligible_short_side():
    # volatility_target_sizing sizes in the direction of expected_return's
    # sign -- a negative signal in a qualifying regime still produces a
    # nonzero (negative) target position, hence still "eligible."
    assert evaluate_strategy_eligibility(
        regime="Bull / Low Vol", expected_return=-0.02, confidence=0.5, forecast_vol=0.10,
    )
