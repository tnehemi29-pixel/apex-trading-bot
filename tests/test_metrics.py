import numpy as np
import pandas as pd
import pytest

from apex.research import metrics as m


def test_cagr_constant_daily_return():
    r = 0.001
    returns = pd.Series([r] * 252)
    expected = (1 + r) ** 252 - 1
    assert m.cagr(returns) == pytest.approx(expected, rel=1e-6)


def test_cagr_zero_returns_is_zero():
    returns = pd.Series([0.0] * 100)
    assert m.cagr(returns) == pytest.approx(0.0)


def test_sharpe_zero_vol_is_nan():
    returns = pd.Series([0.001] * 50)  # zero std -> undefined Sharpe
    assert np.isnan(m.sharpe_ratio(returns))


def test_sharpe_positive_for_positive_drift():
    rng = np.random.default_rng(0)
    returns = pd.Series(rng.normal(0.001, 0.01, 500))
    assert m.sharpe_ratio(returns) > 0


def test_max_drawdown_known_path():
    # equity path: 1 -> 1.2 -> 0.6 -> 0.9  => max drawdown = 0.6/1.2 - 1 = -0.5
    returns = pd.Series([0.2, -0.5, 0.5])
    assert m.max_drawdown(returns) == pytest.approx(-0.5, rel=1e-6)


def test_win_rate_known_sequence():
    returns = pd.Series([0.01, -0.01, 0.02, 0.0, -0.03])
    # nonzero: [0.01, -0.01, 0.02, -0.03] -> 2 wins / 4 = 0.5
    assert m.win_rate(returns) == pytest.approx(0.5)


def test_profit_factor_known_sequence():
    returns = pd.Series([0.02, 0.03, -0.01])
    # gains=0.05, losses=0.01 -> profit factor = 5.0
    assert m.profit_factor(returns) == pytest.approx(5.0)


def test_profit_factor_no_losses_is_inf():
    returns = pd.Series([0.01, 0.02])
    assert m.profit_factor(returns) == float("inf")


def test_summarize_returns_all_expected_keys():
    rng = np.random.default_rng(1)
    returns = pd.Series(rng.normal(0.0005, 0.01, 300))
    summary = m.summarize(returns)
    expected_keys = {
        "n_periods", "cagr", "annualized_volatility", "sharpe", "sortino",
        "max_drawdown", "calmar", "win_rate", "profit_factor",
    }
    assert expected_keys.issubset(summary.keys())
