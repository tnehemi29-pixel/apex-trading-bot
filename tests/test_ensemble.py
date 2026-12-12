import pandas as pd
import pytest

from apex.ensemble.aggregation import EnsembleModel
from apex.models.base import AlphaModel, AlphaOutput


class FakeModel(AlphaModel):
    """Deterministic stand-in for testing the ensemble's weighting/combination
    logic in isolation from any real indicator math.
    """

    def __init__(self, name: str, precision: float, return_value: float):
        self.name = name
        self.horizon = 5
        self._precision = precision
        self._return_value = return_value
        self._fitted = False

    def fit(self, features, close):
        self._fitted = True
        return self

    def predict(self, features, close):
        idx = close.index
        return AlphaOutput(
            expected_return=pd.Series(self._return_value, index=idx),
            probability_positive=pd.Series(0.6, index=idx),
            confidence=pd.Series(0.5, index=idx),
            expected_volatility=pd.Series(0.2, index=idx),
        )

    def training_precision(self):
        return self._precision if self._fitted else None


@pytest.fixture
def dummy_close():
    return pd.Series([100.0, 101.0, 102.0], index=pd.bdate_range("2020-01-01", periods=3))


def test_weights_sum_to_one(dummy_close):
    ensemble = EnsembleModel([FakeModel("a", precision=1.0, return_value=0.01), FakeModel("b", precision=3.0, return_value=-0.01)])
    ensemble.fit(pd.DataFrame(), dummy_close)
    assert sum(ensemble.weights.values()) == pytest.approx(1.0)


def test_higher_precision_model_gets_more_weight(dummy_close):
    ensemble = EnsembleModel([FakeModel("a", precision=1.0, return_value=0.01), FakeModel("b", precision=3.0, return_value=-0.01)])
    ensemble.fit(pd.DataFrame(), dummy_close)
    assert ensemble.weights["b"] > ensemble.weights["a"]


def test_predict_combines_weighted_expected_return(dummy_close):
    ensemble = EnsembleModel([FakeModel("a", precision=1.0, return_value=0.02), FakeModel("b", precision=1.0, return_value=-0.02)])
    ensemble.fit(pd.DataFrame(), dummy_close)
    out = ensemble.predict(pd.DataFrame(), dummy_close)
    # equal precision -> equal weight -> combined signal should net to ~0
    assert out.expected_return.iloc[0] == pytest.approx(0.0, abs=1e-9)


def test_predict_exposes_per_model_contributions(dummy_close):
    ensemble = EnsembleModel([FakeModel("a", precision=1.0, return_value=0.02), FakeModel("b", precision=1.0, return_value=-0.02)])
    ensemble.fit(pd.DataFrame(), dummy_close)
    out = ensemble.predict(pd.DataFrame(), dummy_close)
    assert set(out.contributions.keys()) == {"a", "b"}
    assert out.contributions["a"].iloc[0] == pytest.approx(0.02)


def test_predict_before_fit_raises(dummy_close):
    ensemble = EnsembleModel([FakeModel("a", precision=1.0, return_value=0.01)])
    with pytest.raises(RuntimeError):
        ensemble.predict(pd.DataFrame(), dummy_close)


def test_weights_frozen_across_multiple_predicts(dummy_close):
    ensemble = EnsembleModel([FakeModel("a", precision=1.0, return_value=0.01), FakeModel("b", precision=2.0, return_value=-0.01)])
    ensemble.fit(pd.DataFrame(), dummy_close)
    w1 = dict(ensemble.weights)
    ensemble.predict(pd.DataFrame(), dummy_close)
    ensemble.predict(pd.DataFrame(), dummy_close)
    assert ensemble.weights == w1


def test_empty_model_list_rejected():
    with pytest.raises(ValueError):
        EnsembleModel([])
