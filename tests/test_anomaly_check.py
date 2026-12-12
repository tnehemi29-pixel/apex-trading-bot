from apex.execution.anomaly_check import DAILY_PNL_PCT_THRESHOLD, detect_equity_anomaly


def _payload(total_value, daily_pnl):
    return {"portfolio": {"total_value": total_value, "daily_pnl": daily_pnl}}


def test_normal_day_is_not_flagged():
    # ~0.5% move -- well within plausible vol-targeted daily range
    assert detect_equity_anomaly(_payload(100_500.0, 500.0)) is None


def test_large_loss_is_flagged():
    warning = detect_equity_anomaly(_payload(55_236.09, 55_236.09 - 100_755.49))
    assert warning is not None
    assert "loss" in warning
    assert "ANOMALY" in warning


def test_large_gain_is_also_flagged():
    warning = detect_equity_anomaly(_payload(150_000.0, 50_000.0))
    assert warning is not None
    assert "gain" in warning


def test_just_under_threshold_is_not_flagged():
    prior = 100_000.0
    daily_pnl = prior * (DAILY_PNL_PCT_THRESHOLD - 0.01)
    assert detect_equity_anomaly(_payload(prior + daily_pnl, daily_pnl)) is None


def test_just_over_threshold_is_flagged():
    prior = 100_000.0
    daily_pnl = prior * (DAILY_PNL_PCT_THRESHOLD + 0.001)
    assert detect_equity_anomaly(_payload(prior + daily_pnl, daily_pnl)) is not None


def test_missing_daily_pnl_does_not_crash():
    assert detect_equity_anomaly({"portfolio": {"total_value": 100_000.0}}) is None


def test_missing_total_value_does_not_crash():
    assert detect_equity_anomaly({"portfolio": {"daily_pnl": 500.0}}) is None


def test_zero_prior_equity_does_not_crash():
    # total_value == daily_pnl implies prior_equity == 0 -- day-1 edge case
    assert detect_equity_anomaly(_payload(1000.0, 1000.0)) is None


def test_custom_threshold_is_respected():
    warning = detect_equity_anomaly(_payload(102_000.0, 2_000.0), threshold=0.01)
    assert warning is not None
