from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd

from extraction.market_data import calibrate_offset, root_symbol


def test_root_symbol():
    assert root_symbol("MESH7") == "MES"
    assert root_symbol("ES 03-27") == "ES"
    assert root_symbol("MNQZ6") == "MNQ"
    assert root_symbol("???") is None


def test_calibrate_recovers_known_offset():
    rng = np.random.default_rng(0)
    start = datetime(2026, 3, 2, 14, 30, tzinfo=timezone.utc)
    n = 3600
    idx = pd.date_range(start - timedelta(minutes=5), periods=n, freq="1s", tz="UTC")
    close = 5000 + np.cumsum(rng.choice([-0.25, 0, 0.25], size=n))
    bars = pd.DataFrame({"open": close, "high": close, "low": close, "close": close, "volume": 1}, index=idx)
    true_offset = 37.0
    obs = []
    for vt in range(60, 3000, 97):
        wall = start + timedelta(seconds=vt + true_offset)
        obs.append((float(vt), float(bars["close"].asof(wall))))
    off, cost = calibrate_offset(obs, start, bars, search_s=120)
    assert off == true_offset and cost == 0.0
