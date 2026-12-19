# tests/test_models.py
import numpy as np
import pytest

from streamcast.data import split_by_time
from streamcast.evaluate import explain, metrics
from streamcast.features import build_features
from streamcast.models import SIMPLEST_FIRST, make_model


@pytest.fixture(scope="module")
def parts(streams):
    df = streams
    X, y = build_features(df), np.log(df["target"])
    old, new = split_by_time(df, test_days=30)
    return X.loc[old.index], y[old.index], X.loc[new.index], y[new.index]


@pytest.mark.parametrize("name", SIMPLEST_FIRST)
def test_every_model_fits_and_predicts(name, parts):
    X_old, y_old, X_new, _ = parts
    prediction = make_model(name).fit(X_old, y_old).predict(X_new)
    assert prediction.shape == (len(X_new),)
    assert np.isfinite(prediction).all()


def test_predictions_are_in_a_sane_range(parts):
    X_old, y_old, X_new, y_new = parts
    for name in SIMPLEST_FIRST:
        miss = np.abs(make_model(name).fit(X_old, y_old).predict(X_new) - y_new)
        assert miss.median() < np.log(5)  # the typical forecast is within 5 times the result


def test_unknown_talent_and_topic_do_not_crash(parts):
    X_old, y_old, X_new, _ = parts
    strange = X_new.head(3).assign(channel_name="nobody", topic_id="never seen")
    for name in SIMPLEST_FIRST:
        assert np.isfinite(make_model(name).fit(X_old, y_old).predict(strange)).all()


@pytest.mark.parametrize("name", ["ridge", "lightgbm"])
def test_explanations_add_up_to_the_prediction(name, parts):
    X_old, y_old, X_new, _ = parts
    model = make_model(name).fit(X_old, y_old)
    why = explain(model, X_new, background=X_old)
    total = why.base_values + why.values.sum(axis=1)
    assert np.allclose(total, model.predict(X_new), atol=1e-4)


def test_settings_reach_the_model():
    assert make_model("ridge", alpha=7).named_steps["model"].alpha == 7


def test_metrics_on_an_easy_case():
    m = metrics(np.array([100, 200]), np.array([110, 180]))
    assert m["typical_error"] == pytest.approx(0.10)
    assert m["mae"] == pytest.approx(15)
    assert m["total_bias"] == pytest.approx(290 / 300 - 1)
