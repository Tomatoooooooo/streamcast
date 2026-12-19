# tests/conftest.py
import numpy as np
import pandas as pd
import pytest

from streamcast.data import tidy

TALENTS = ["Aoi", "Ren", "Mio", "Sora", "Kai", "Yuna", "Hana", "Riku"]
TOPICS = ["rpg", "talk", "singing", "ark", "horror", "puzzle", "cooking", "art"]


def make_streams(n: int = 400, days: int = 90, seed: int = 0) -> pd.DataFrame:
    """Made-up streams in the warehouse's shape. Same seed, same table, every time."""
    rng = np.random.default_rng(seed)
    talent = rng.choice(TALENTS, n)
    topic = rng.choice(TOPICS, n)
    day = rng.integers(0, days, n)
    hour = np.clip(rng.normal(20, 2.5, n), 0, 23.9)
    start = pd.Timestamp("2026-01-01", tz="UTC") + pd.to_timedelta(day * 24 + hour, unit="h")
    base = dict(zip(TALENTS, rng.normal(11.5, 0.6, len(TALENTS)), strict=True))
    liked = dict(zip(TOPICS, rng.normal(0, 0.3, len(TOPICS)), strict=True))
    collab = rng.random(n) < 0.08
    event = rng.random(n) < 0.03
    log_views = (
        np.array([base[t] for t in talent])
        + np.array([liked[t] for t in topic])
        + 0.4 * collab
        + 0.6 * event
        + rng.normal(0, 0.3, n)
    )
    title = [
        f"#{i % 20 + 1} {t}{' collab' if c else ''}{' birthday' if e else ''}"
        for i, (t, c, e) in enumerate(zip(topic, collab, event, strict=True))
    ]
    return pd.DataFrame({
        "id": [f"s{i:04d}" for i in range(n)],
        "title": title,
        "channel_name": talent,
        "topic_id": topic,
        "start": start,
        "duration": rng.integers(3600, 14400, n),
        "target": np.exp(log_views).round(),
    })  # fmt: skip


@pytest.fixture(scope="session")
def streams() -> pd.DataFrame:
    """Made-up streams, so the tests need neither the warehouse nor any real data."""
    return tidy(make_streams(), "target")
