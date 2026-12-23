import numpy as np
import pandas as pd
import pytest


def make_session(day="2026-03-03", seed=0, start_px=5000.0, n_hours=23):
    """Synthetic 1s bars for one Globex session (18:00 ET prev day ->)."""
    rng = np.random.default_rng(seed)
    start = pd.Timestamp(day, tz="America/New_York") - pd.Timedelta(hours=6)
    n = n_hours * 3600
    idx = pd.date_range(start, periods=n, freq="1s").tz_convert("UTC")
    steps = rng.choice([-0.25, 0.0, 0.25], size=n, p=[0.3, 0.4, 0.3])
    close = start_px + np.cumsum(steps)
    open_ = np.r_[start_px, close[:-1]]
    high = np.maximum(open_, close) + rng.choice([0, 0.25], size=n, p=[0.8, 0.2])
    low = np.minimum(open_, close) - rng.choice([0, 0.25], size=n, p=[0.8, 0.2])
    vol = rng.integers(1, 20, size=n)
    return pd.DataFrame({"open": open_, "high": high, "low": low, "close": close, "volume": vol}, index=idx)


@pytest.fixture
def session():
    return make_session()
