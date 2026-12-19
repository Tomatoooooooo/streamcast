# src/streamcast/choose.py
"""Compare the candidates on several past periods, and pick one by a rule set in advance."""

from collections.abc import Iterable

import numpy as np
import pandas as pd
from sklearn.model_selection import TimeSeriesSplit, cross_val_score

from streamcast.models import SIMPLEST_FIRST, make_model

# Decided BEFORE seeing any scores: a more complex model must cut the error by at
# least this share, and by more than the noise. Otherwise the simpler one stays.
MIN_GAIN = 0.03


def time_folds(n_splits: int = 5, test_size: int | None = None) -> TimeSeriesSplit:
    """Always learn from older streams and score the next block of them.
    Unless told otherwise, a block is a sixth of all the rows."""
    return TimeSeriesSplit(n_splits=n_splits, test_size=test_size)


def compare(
    X: pd.DataFrame,
    y: pd.Series,
    folds: TimeSeriesSplit,
    names: Iterable[str] = SIMPLEST_FIRST,
    settings: dict[str, dict] | None = None,
) -> pd.DataFrame:
    """Error of each model (columns) in each fold (rows). X and y must be in time order."""
    settings = settings or {}
    return pd.DataFrame({
        name: -cross_val_score(
            make_model(name, **settings.get(name, {})), X, y,
            cv=folds, scoring="neg_mean_absolute_error",
        )
        for name in names
    })  # fmt: skip


def pick(scores: pd.DataFrame, min_gain: float = MIN_GAIN) -> str:
    """Start with the simplest model. Step up only for a gain that is real and worthwhile.

    Real: on average over the folds, larger than its own standard error.
    Worthwhile: at least `min_gain` of the error.
    The columns of `scores` must be ordered from simplest to most complex.
    """
    chosen = scores.columns[0]
    for name in scores.columns[1:]:
        gain = scores[chosen] - scores[name]  # one number per fold
        real = gain.mean() > gain.std(ddof=1) / np.sqrt(len(gain))
        worthwhile = gain.mean() >= min_gain * scores[chosen].mean()
        if real and worthwhile:
            chosen = name
    return chosen


def summarize(scores: pd.DataFrame) -> pd.DataFrame:
    """Average error, its gap to the best model, and how many folds each model won."""
    mean = scores.mean()
    gap = scores.sub(scores[mean.idxmin()], axis=0)
    return pd.DataFrame({
        "error": mean,
        "vs_best": mean / mean.min() - 1,
        "gap_se": gap.std(ddof=1) / np.sqrt(len(scores)),
        "folds_won": scores.idxmin(axis=1).value_counts().reindex(scores.columns, fill_value=0),
    })  # fmt: skip
