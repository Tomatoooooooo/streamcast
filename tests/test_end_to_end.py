# tests/test_end_to_end.py
import duckdb
import joblib
import numpy as np
import pandas as pd

from streamcast.data import load_warehouse
from streamcast.forecast import forecast, with_range
from streamcast.report import run


def test_report_then_forecast(streams, tmp_path, capsys):
    chosen = run(streams, tmp_path)
    printed = capsys.readouterr().out
    assert f"chosen: {chosen}" in printed
    assert "verdict" in printed
    assert (tmp_path / "predictions.png").exists()

    saved = joblib.load(tmp_path / "model.joblib")
    planned = pd.DataFrame({
        "title": ["talk"],
        "channel_name": [streams["channel_name"].iloc[0]],
        "topic_id": ["talk"],
        "start": [pd.Timestamp("2026-12-05 21:00", tz="Asia/Tokyo")],
    })  # fmt: skip
    assert set(saved) == {"model", "misses"}  # no stream data is saved with the model
    result = forecast(saved["model"], saved["misses"], streams, planned)
    assert (result["low"] < result["forecast"]).all()
    assert (result["forecast"] < result["high"]).all()


def test_range_covers_the_level_it_promises():
    misses = np.random.default_rng(0).normal(0, 0.2, 5000)
    r = with_range(np.zeros(1), misses, level=0.8)
    inside = (np.exp(misses) >= r["low"].iloc[0]) & (np.exp(misses) <= r["high"].iloc[0])
    assert abs(inside.mean() - 0.8) < 0.01


def test_warehouse_skips_shorts_and_young_streams(tmp_path):
    db = str(tmp_path / "w.duckdb")
    with duckdb.connect(db) as con:
        con.execute("""
            CREATE TABLE streams (
                id VARCHAR, title VARCHAR, channel_name VARCHAR, status VARCHAR, topic_id VARCHAR,
                duration INTEGER, available_at TIMESTAMPTZ, start_actual TIMESTAMPTZ
            );
            CREATE TABLE video_stats (video_id VARCHAR, view_count BIGINT, fetched_at TIMESTAMPTZ);
            INSERT INTO streams
            SELECT id, 't', 'A', 'past', topic, seconds, start, CASE WHEN live THEN start END
            FROM (VALUES
                ('ok', 'talk', 3600, TIMESTAMPTZ '2026-01-01 12:00+00', true),
                ('short', 'shorts', 50, TIMESTAMPTZ '2026-01-01 12:00+00', false),
                ('young', 'talk', 3600, TIMESTAMPTZ '2026-01-30 12:00+00', true)
            ) AS v(id, topic, seconds, start, live);
            INSERT INTO video_stats SELECT id, 1000, '2026-02-01 00:00+00' FROM streams;
        """)
    assert load_warehouse(db)["id"].tolist() == ["ok"]
