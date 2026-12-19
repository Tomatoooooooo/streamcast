# tests/test_choose.py
import numpy as np
import pandas as pd

from streamcast.choose import pick, summarize, time_folds


def table(**means):
    """Fold scores around the given averages."""
    wiggle = np.array([-0.01, 0.0, 0.01])
    return pd.DataFrame({name: mean + wiggle for name, mean in means.items()})


def test_a_tiny_gain_does_not_justify_complexity():
    assert pick(table(simple=0.200, complex=0.198), min_gain=0.03) == "simple"


def test_a_large_gain_does():
    assert pick(table(simple=0.200, complex=0.180), min_gain=0.03) == "complex"


def test_each_step_up_must_pay_for_itself():
    scores = table(average=0.30, ridge=0.20, boosting=0.199)
    assert pick(scores, min_gain=0.03) == "ridge"


def test_a_large_but_shaky_gain_is_not_enough():
    scores = pd.DataFrame({"simple": [0.30, 0.30, 0.30], "complex": [0.10, 0.33, 0.35]})
    assert pick(scores, min_gain=0.03) == "simple"  # one lucky fold made the average


def test_the_simplest_wins_when_nothing_beats_it():
    assert pick(table(average=0.20, ridge=0.25), min_gain=0.03) == "average"


def test_summary_marks_the_best_with_zero_gap():
    summary = summarize(table(a=0.30, b=0.20))
    assert summary.loc["b", "vs_best"] == 0
    assert summary["folds_won"].sum() == 3


def test_folds_never_train_on_the_future():
    for train, test in time_folds(3, 10).split(np.zeros(100)):
        assert train.max() < test.min()
