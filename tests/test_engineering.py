import numpy as np

from apex.features.engineering import build_features, build_normalized_features, normalize


def test_build_features_produces_expected_columns(good_ohlcv):
    out = build_features(good_ohlcv)
    expected_some = {"rsi_14", "atr_14", "hist_vol_20", "obv", "return_5d", "macd_hist", "adx_14"}
    assert expected_some.issubset(set(out.columns))
    assert len(out) == len(good_ohlcv)


def test_normalize_has_no_lookahead(good_ohlcv):
    """Changing a value near the END of the series must not change normalized
    output for rows well before it — normalization must be causal.
    """
    features = build_features(good_ohlcv)
    normed_before = normalize(features)

    mutated = good_ohlcv.copy()
    mutated.iloc[-1, mutated.columns.get_loc("close")] *= 1.5  # shock the last day
    features_after = build_features(mutated)
    normed_after = normalize(features_after)

    early_cutoff = 100  # well before the mutated tail and before any rolling window reaches it
    early_before = normed_before["rsi_14"].iloc[:early_cutoff]
    early_after = normed_after["rsi_14"].iloc[:early_cutoff]
    assert np.allclose(early_before.dropna(), early_after.dropna(), equal_nan=True)


def test_build_normalized_features_runs_end_to_end(good_ohlcv):
    out = build_normalized_features(good_ohlcv)
    assert len(out) == len(good_ohlcv)
    # far enough in, normalized features should be roughly standardized
    tail = out.iloc[150:]
    assert tail["rsi_14"].abs().median() < 5
