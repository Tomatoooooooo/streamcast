# src/streamcast/evaluate.py
"""Score predictions, find weak spots, and explain what a model does."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from sklearn.pipeline import Pipeline

from streamcast.features import FEATURES


def metrics(actual: pd.Series, predicted: np.ndarray) -> dict[str, float]:
    """Errors in views and in shares. Both inputs are view counts, not logs."""
    actual, predicted = np.asarray(actual, float), np.asarray(predicted, float)
    share = np.abs(predicted / actual - 1)
    return {
        "streams": len(actual),
        "log_error": float(np.mean(np.abs(np.log(predicted / actual)))),  # the contest's score
        "typical_error": float(np.median(share)),  # half of all misses are smaller
        "within_25pct": float(np.mean(share <= 0.25)),
        "mae": float(np.mean(np.abs(predicted - actual))),
        "total_bias": float(predicted.sum() / actual.sum() - 1),  # below 0: too low overall
    }


def by_group(actual: pd.Series, predicted: np.ndarray, group: pd.Series) -> pd.DataFrame:
    """The same metrics for each group, worst first."""
    table = pd.DataFrame({
        "actual": np.asarray(actual),
        "predicted": np.asarray(predicted),
        "group": np.asarray(group),
    })  # fmt: skip
    rows = {
        name: metrics(g["actual"], g["predicted"])
        for name, g in table.groupby("group")
    }  # fmt: skip
    return pd.DataFrame(rows).T.sort_values("typical_error", ascending=False)


def explain(model: Pipeline, X: pd.DataFrame, background: pd.DataFrame) -> shap.Explanation:
    """SHAP values on the log scale, one per original feature.

    One-hot and spline columns of the same feature are added back together, which is
    allowed because SHAP values are contributions to a sum.
    """
    prepare, last = model["prepare"], model["model"]
    columns = [name.split("__", 1)[1] for name in prepare.get_feature_names_out()]
    inner = np.asarray(_dense(prepare.transform(X)), dtype=float)
    if hasattr(last, "coef_"):
        usual = np.asarray(_dense(prepare.transform(background)), dtype=float)
        masker = shap.maskers.Independent(usual, max_samples=len(usual))
        explainer = shap.LinearExplainer(last, masker)
    else:
        explainer = shap.TreeExplainer(last)
    result = explainer(inner)
    owner = np.array([_original_name(c) for c in columns])
    values = np.column_stack([result.values[:, owner == f].sum(axis=1) for f in FEATURES])
    base = np.broadcast_to(np.ravel(result.base_values), len(X)).copy()
    return shap.Explanation(values, base, X[FEATURES].to_numpy(object), feature_names=FEATURES)


def _dense(table):
    return table.toarray() if hasattr(table, "toarray") else table


def _original_name(column: str) -> str:
    """'channel_name_Aoi' -> 'channel_name', 'weekend_hour_sp_3' -> 'weekend_hour'."""
    return max((f for f in FEATURES if column.startswith(f)), key=len)


def plot_importance(explanation: shap.Explanation, path: str | None = None) -> plt.Figure:
    """Average size of each feature's push, as a percentage change in views."""
    size = pd.Series(np.abs(explanation.values).mean(axis=0), explanation.feature_names)
    size = (np.expm1(size) * 100).sort_values()
    fig, ax = plt.subplots(figsize=(6.5, 3.8))
    ax.barh(size.index, size, color="#4477aa")
    ax.set(
        xlabel="Average push on the prediction, up or down (%)", title="What the model relies on"
    )
    fig.tight_layout()
    if path:
        fig.savefig(path, dpi=150)
    return fig


def plot_predictions(
    actual: pd.Series, predicted: np.ndarray, path: str | None = None
) -> plt.Figure:
    """Predicted against actual views. A perfect forecast lies on the line."""
    fig, ax = plt.subplots(figsize=(4.6, 4.4))
    ax.scatter(actual, predicted, s=8, alpha=0.4, color="#4477aa")
    ends = [min(actual.min(), predicted.min()), max(actual.max(), predicted.max())]
    ax.plot(ends, ends, color="#cc4444", linewidth=1)
    ax.set(
        xscale="log", yscale="log", xlabel="Actual", ylabel="Predicted", title="Forecast and result"
    )
    fig.tight_layout()
    if path:
        fig.savefig(path, dpi=150)
    return fig
