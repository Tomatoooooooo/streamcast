# src/streamcast/features.py
"""Turn announced streams into model inputs, using only what is known a day ahead."""

import numpy as np
import pandas as pd

NUMERIC = [
    "episode",
    "days_since_last",
    "streams_7d",
    "last_log",
    "recent_log",
    "topic_log",
]
HOUR = ["hour", "weekend_hour"]
FLAGS = ["is_weekend", "is_collab", "is_event"]
CATEGORICAL = ["channel_name", "topic_id"]
FEATURES = NUMERIC + HOUR + FLAGS + CATEGORICAL

EVENT_WORDS = r"birthday|anniversary|3d live|new outfit|生誕|誕生日|周年|3Dライブ|新衣装"
COLLAB_WORDS = r"collab|コラボ"


def build_features(df: pd.DataFrame, lead: str = "1D") -> pd.DataFrame:
    """One row of features per stream. `lead` is how far ahead we predict."""
    local = df["start"].dt.tz_convert("Asia/Tokyo")
    hour = local.dt.hour + local.dt.minute / 60
    weekend = local.dt.day_of_week >= 5
    title = df["title"]
    X = pd.DataFrame({
        "hour": hour,
        "weekend_hour": hour.where(weekend, 21.0),  # lets weekends have their own curve
        "is_weekend": weekend.astype(int),
        "is_collab": title.str.contains(COLLAB_WORDS, case=False).astype(int),
        "is_event": title.str.contains(EVENT_WORDS, case=False).astype(int),
        "episode": title.str.extract(r"#(\d+)")[0].astype(float).fillna(1).clip(upper=50),
        "channel_name": df["channel_name"],
        "topic_id": df["topic_id"].fillna("unknown"),
    }, index=df.index)  # fmt: skip
    return X.join(_history(df, pd.Timedelta(lead)))[FEATURES]


def _history(df: pd.DataFrame, lead: pd.Timedelta) -> pd.DataFrame:
    """What each channel's past looked like at the moment of prediction."""
    past = df[["channel_name", "topic_id", "start", "duration", "target"]].copy()
    past["topic_id"] = past["topic_id"].fillna("unknown")
    past["start"] = past["start"].dt.tz_localize(None)  # everything here is UTC already
    ask = past[["channel_name", "topic_id", "start"]]
    past = past.dropna(subset=["target"])  # planned streams have no result yet
    past["log"] = np.log(past["target"])
    # a result exists only once the stream has ended
    past["known_at"] = past["start"] + pd.to_timedelta(past["duration"].fillna(0), unit="s")
    past = past.sort_values("known_at")
    by_channel = past.groupby("channel_name")["log"]
    past["recent_log"] = by_channel.transform(lambda s: s.rolling(10, min_periods=1).mean())
    by_topic = past.groupby(["channel_name", "topic_id"])["log"]
    past["topic_log"] = by_topic.transform(lambda s: s.rolling(10, min_periods=1).mean())

    ask = ask.assign(asked_at=ask["start"] - lead)
    ask = ask.reset_index(names="row").sort_values("asked_at")
    # for each question, the latest result that was already known at that moment
    channel = past[["known_at", "channel_name", "start", "log", "recent_log"]]
    channel = channel.rename(columns={"start": "last_start", "log": "last_log"})
    when = {"left_on": "asked_at", "right_on": "known_at"}
    out = pd.merge_asof(ask, channel, by="channel_name", **when)
    topic = past[["known_at", "channel_name", "topic_id", "topic_log"]]
    out = pd.merge_asof(out, topic, by=["channel_name", "topic_id"], **when)
    out["days_since_last"] = (out["start"] - out["last_start"]).dt.total_seconds() / 86400
    out["streams_7d"] = _count_recent(past, out)
    columns = ["days_since_last", "streams_7d", "last_log", "recent_log", "topic_log"]
    return out.set_index("row")[columns]


def _count_recent(past: pd.DataFrame, ask: pd.DataFrame) -> np.ndarray:
    """Streams by the same channel that ended in the 7 days before the question."""
    counts = np.zeros(len(ask))
    times = {name: g["known_at"].to_numpy() for name, g in past.groupby("channel_name")}
    for name, g in ask.groupby("channel_name"):
        if name not in times:
            continue  # a talent with no past streams
        asked = g["asked_at"].to_numpy()
        known = times[name]
        hi = np.searchsorted(known, asked, side="right")
        lo = np.searchsorted(known, asked - np.timedelta64(7, "D"), side="right")
        counts[ask.index.get_indexer(g.index)] = hi - lo
    return counts
