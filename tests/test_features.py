# tests/test_features.py
import numpy as np
import pandas as pd
import pytest

from streamcast.features import FEATURES, build_features


def test_columns_and_rows_match(streams):
    X = build_features(streams)
    assert list(X.columns) == FEATURES
    assert X.index.equals(streams.index)


def test_changing_the_future_changes_nothing_before_it(streams):
    cutoff = streams["start"].iloc[len(streams) // 2]
    later = streams["start"] >= cutoff
    changed = streams.copy()
    changed.loc[later, "target"] = changed.loc[later, "target"] * 100
    before = build_features(streams)[~later]
    after = build_features(changed)[~later]
    pd.testing.assert_frame_equal(before, after)


def test_a_stream_never_sees_its_own_result(streams):
    for row in (len(streams) // 4, len(streams) // 2, len(streams) - 1):
        changed = streams.copy()
        changed.loc[row, "target"] *= 100
        same = build_features(streams).loc[row].equals(build_features(changed).loc[row])
        assert same


def test_a_result_less_than_a_day_old_is_not_used():
    df = pd.DataFrame({
        "id": ["a", "b", "c"],
        "title": ["#3 rpg", "talk", "[COLLAB] birthday"],
        "channel_name": "Aoi",
        "topic_id": ["rpg", "talk", None],
        "start": pd.to_datetime(
            ["2026-01-01 12:00", "2026-01-03 12:00", "2026-01-04 08:00"], utc=True
        ),
        "duration": 3600,
        "target": [100.0, 200.0, 300.0],
    })  # fmt: skip
    X = build_features(df)
    assert np.isnan(X["last_log"].iloc[0])  # nothing came before
    assert X["last_log"].iloc[1] == pytest.approx(np.log(100))
    # b ended 19 hours before c starts, too late for a forecast made 24 hours ahead
    assert X["last_log"].iloc[2] == pytest.approx(np.log(100))
    assert X["episode"].tolist() == [3, 1, 1]
    assert X["is_collab"].tolist() == [0, 0, 1]
    assert X["is_event"].tolist() == [0, 0, 1]
    assert X["hour"].iloc[0] == 21  # 12:00 UTC is 21:00 in Japan
