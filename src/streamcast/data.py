# src/streamcast/data.py
"""Load real streams from the warehouse into one shape, and split them by time."""

import duckdb
import pandas as pd

COLUMNS = ["id", "title", "channel_name", "topic_id", "start", "duration", "target"]


def tidy(df: pd.DataFrame, target: str) -> pd.DataFrame:
    """Rename the target, drop unusable rows, sort by time."""
    df = df.rename(columns={target: "target"})[COLUMNS]
    df["start"] = pd.to_datetime(df["start"], utc=True)
    df = df.dropna(subset=["start", "target"])
    df = df[df["target"] > 0].drop_duplicates("id")
    return df.sort_values("start", ignore_index=True)


def load_warehouse(
    db_path: str = "../holoclient/holo.duckdb", min_age_days: int = 14
) -> pd.DataFrame:
    """Real streams from the Week 2 warehouse. Target: total views, once a stream is old enough."""
    query = """
        SELECT s.id, s.title, s.channel_name, s.topic_id, s.duration,
               s.available_at AS start, v.view_count
        FROM streams s
        JOIN video_stats v ON v.video_id = s.id
        WHERE s.status = 'past'
          AND s.start_actual IS NOT NULL                       -- really went live
          AND coalesce(s.topic_id, '') NOT IN ('shorts', 'membersonly')
          AND s.available_at < v.fetched_at - to_days(CAST(? AS INTEGER))
    """
    with duckdb.connect(db_path, read_only=True) as con:
        return tidy(con.execute(query, [min_age_days]).df(), "view_count")


def split_by_time(
    df: pd.DataFrame, test_days: int | None = None
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Older rows to learn and choose with, the newest rows for one final test.
    By default the newest 60 days, or a fifth of the time covered if that is shorter."""
    if test_days is None:
        span = (df["start"].max() - df["start"].min()).days
        test_days = min(60, max(1, span // 5))
    cutoff = df["start"].max() - pd.Timedelta(days=test_days)
    return df[df["start"] <= cutoff], df[df["start"] > cutoff]
