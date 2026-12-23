"""Historical 1-second futures bars from Databento, cached per day on disk
(data/bars/<ROOT>/<YYYY-MM-DD>.parquet) so each day is only paid for once."""

from __future__ import annotations

from datetime import date, datetime, time, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd

from extraction.market_data import fetch_bars

CACHE = Path("data/bars")
ET = ZoneInfo("America/New_York")


def session_bounds(d: date) -> tuple[datetime, datetime]:
    """Globex session for trade date d: 18:00 ET on d-1 -> 17:00 ET on d."""
    start = datetime.combine(d - timedelta(days=1), time(18, 0), ET)
    end = datetime.combine(d, time(17, 0), ET)
    return start, end


def load_session(root: str, d: date, client=None) -> pd.DataFrame:
    path = CACHE / root / f"{d.isoformat()}.parquet"
    if path.exists():
        return pd.read_parquet(path)
    start, end = session_bounds(d)
    df = fetch_bars(root, start, end, client=client)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(path)
    return df


def load_range(root: str, start: date, end: date, client=None) -> pd.DataFrame:
    """All weekday sessions from start to end inclusive (holidays come back empty)."""
    frames = []
    d = start
    while d <= end:
        if d.weekday() < 5:
            try:
                s = load_session(root, d, client)
                if not s.empty:
                    frames.append(s)
            except Exception as e:  # noqa: BLE001 -- holiday / no data
                print(f"  {d}: no data ({e})")
        d += timedelta(days=1)
    if not frames:
        return pd.DataFrame(columns=["open", "high", "low", "close", "volume"])
    return pd.concat(frames).sort_index()
