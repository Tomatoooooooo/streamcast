# tests/conftest.py
from pathlib import Path

import pandas as pd
import pytest

from streamcast.data import tidy

SAMPLE = Path(__file__).parent / "data" / "sample_streams.csv"


@pytest.fixture(scope="session")
def streams() -> pd.DataFrame:
    """A saved copy of real streams, so the tests don't need the warehouse."""
    return tidy(pd.read_csv(SAMPLE), "target")
