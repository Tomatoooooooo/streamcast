# src/streamcast/forecast.py
"""Predict planned streams, with a range that says how sure we are."""

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.model_selection import TimeSeriesSplit
from sklearn.pipeline import Pipeline

from streamcast.features import build_features


def past_misses(
    model: Pipeline, X: pd.DataFrame, y: pd.Series, folds: TimeSeriesSplit
) -> np.ndarray:
    """Actual minus predicted (log scale) on rows each fold's model had not seen."""
    misses = []
    for train, test in folds.split(X):
        fitted = clone(model).fit(X.iloc[train], y.iloc[train])
        misses.append(y.iloc[test].to_numpy() - fitted.predict(X.iloc[test]))
    return np.concatenate(misses)


def with_range(log_prediction: np.ndarray, misses: np.ndarray, level: float = 0.8) -> pd.DataFrame:
    """Views: the forecast, and a range that held for `level` of past streams."""
    low, high = np.quantile(misses, [(1 - level) / 2, (1 + level) / 2])
    return pd.DataFrame({
        "low": np.exp(log_prediction + low),
        "forecast": np.exp(log_prediction),
        "high": np.exp(log_prediction + high),
    })  # fmt: skip


def forecast(
    model: Pipeline, misses: np.ndarray, history: pd.DataFrame, planned: pd.DataFrame
) -> pd.DataFrame:
    """Forecast streams that haven't happened. `planned` needs title, channel_name,
    topic_id and start."""
    planned = planned.assign(duration=np.nan, target=np.nan)
    both = pd.concat([history, planned], ignore_index=True)
    both["start"] = pd.to_datetime(both["start"], utc=True)
    X = build_features(both).tail(len(planned))
    result = with_range(model.predict(X), misses).round(-2).astype(int)
    return pd.concat([planned[["channel_name", "title"]].reset_index(drop=True), result], axis=1)
