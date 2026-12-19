# src/streamcast/tune.py
"""Search for good settings with Optuna, scored on the same time folds as everything else."""

import optuna
import pandas as pd
from sklearn.model_selection import TimeSeriesSplit, cross_val_score

from streamcast.models import make_model


def suggest(trial: optuna.Trial, name: str) -> dict:
    """The settings worth searching for each model, and where to look."""
    if name == "ridge":
        return {"alpha": trial.suggest_float("alpha", 0.1, 100, log=True)}
    if name == "tree":
        return {
            "max_depth": trial.suggest_int("max_depth", 3, 6),  # still readable at 6
            "min_samples_leaf": trial.suggest_int("min_samples_leaf", 10, 100, log=True),
        }
    if name == "forest":
        return {
            "min_samples_leaf": trial.suggest_int("min_samples_leaf", 1, 10),
            "max_features": trial.suggest_float("max_features", 0.3, 1.0),
        }
    if name == "lightgbm":
        return {
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.1, log=True),
            "n_estimators": trial.suggest_int("n_estimators", 200, 1200, step=100),
            "num_leaves": trial.suggest_int("num_leaves", 4, 63, log=True),
            "min_child_samples": trial.suggest_int("min_child_samples", 10, 100, log=True),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.4, 1.0),
            "reg_lambda": trial.suggest_float("reg_lambda", 0.01, 10, log=True),
        }
    return {}


def tune(
    name: str, X: pd.DataFrame, y: pd.Series, folds: TimeSeriesSplit, n_trials: int = 40
) -> dict:
    """The best settings found for one model. An empty dict means nothing to tune."""

    def objective(trial: optuna.Trial) -> float:
        model = make_model(name, **suggest(trial, name))
        scores = cross_val_score(model, X, y, cv=folds, scoring="neg_mean_absolute_error")
        return -scores.mean()

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    study = optuna.create_study(sampler=optuna.samplers.TPESampler(seed=0))
    study.optimize(objective, n_trials=n_trials)
    return study.best_params
