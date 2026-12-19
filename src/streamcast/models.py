# src/streamcast/models.py
"""The candidate models, from simplest to most complex. All predict log(views)."""

import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import (
    OneHotEncoder,
    OrdinalEncoder,
    SplineTransformer,
    StandardScaler,
)
from sklearn.tree import DecisionTreeRegressor

from streamcast.features import CATEGORICAL, FLAGS, HOUR, NUMERIC


class RecentAverage(RegressorMixin, BaseEstimator):
    """The baseline: this talent's average over the last 10 streams."""

    def fit(self, X: pd.DataFrame, y: pd.Series) -> RecentAverage:
        self.fallback_ = float(np.mean(y))  # for talents with no history yet
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return X["recent_log"].fillna(self.fallback_).to_numpy()


def _linear_inputs() -> ColumnTransformer:
    """Fill, scale and bend the numbers; one column per category."""
    scale = make_pipeline(SimpleImputer(strategy="median"), StandardScaler())
    one_hot = OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=20)
    return ColumnTransformer([
        ("numbers", scale, NUMERIC),
        ("hours", SplineTransformer(n_knots=6), HOUR),
        ("flags", "passthrough", FLAGS),
        ("categories", one_hot, CATEGORICAL),
    ])  # fmt: skip


def _tree_inputs() -> ColumnTransformer:
    """Trees need no scaling and can handle gaps, so just number the categories."""
    number = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)
    return ColumnTransformer([
        ("numbers", "passthrough", NUMERIC + HOUR + FLAGS),
        ("categories", number, CATEGORICAL),
    ])  # fmt: skip


MODELS = {  # in order: simplest first
    "recent_average": lambda: (None, RecentAverage()),
    "tree": lambda: (_tree_inputs(), DecisionTreeRegressor(max_depth=5, min_samples_leaf=30)),
    "ridge": lambda: (_linear_inputs(), Ridge(alpha=1.0)),
    "forest": lambda: (
        _tree_inputs(),
        RandomForestRegressor(300, min_samples_leaf=3, max_features=0.5, n_jobs=-1),
    ),
    "lightgbm": lambda: (
        _tree_inputs(),
        LGBMRegressor(
            n_estimators=400, learning_rate=0.03, num_leaves=15, min_child_samples=30,
            subsample=0.8, subsample_freq=1, colsample_bytree=0.7, verbose=-1,
        ),
    ),
}  # fmt: skip
SIMPLEST_FIRST = list(MODELS)


def make_model(name: str, **settings) -> Pipeline:
    """A fresh, unfitted pipeline. `settings` change the last step, e.g. alpha=10."""
    prepare, model = MODELS[name]()
    if "random_state" in model.get_params():
        model.set_params(random_state=0)
    model.set_params(**settings)
    steps = [("model", model)] if prepare is None else [("prepare", prepare), ("model", model)]
    return Pipeline(steps)
