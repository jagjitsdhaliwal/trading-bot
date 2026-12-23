"""Databento market data + aligning stream time to exchange time.

Why alignment matters: everything in Phase 2 (features at entry, what price
did next, backtest replay) needs the *exchange* timestamp of each fill. The
stream's start time from YouTube is only approximate (encoder delay, the
trader starting the stream before going live, broadcast latency), so we fit
an offset: the shift that best lines up prices read off the screen with the
real CME tape.

    wall_clock(video_t) = stream_start + video_t + offset

Credentials: DATABENTO_API_KEY in .env / environment.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd

DATASET = "GLBX.MDP3"  # CME Globex

# Contract specs for the futures most streamers trade. point_value = $ per 1.0 index point.
CONTRACTS: dict[str, dict[str, float]] = {
    "ES": {"tick": 0.25, "point_value": 50.0},
    "MES": {"tick": 0.25, "point_value": 5.0},
    "NQ": {"tick": 0.25, "point_value": 20.0},
    "MNQ": {"tick": 0.25, "point_value": 2.0},
    "YM": {"tick": 1.0, "point_value": 5.0},
    "MYM": {"tick": 1.0, "point_value": 0.5},
    "RTY": {"tick": 0.1, "point_value": 50.0},
    "M2K": {"tick": 0.1, "point_value": 5.0},
    "CL": {"tick": 0.01, "point_value": 1000.0},
    "MCL": {"tick": 0.01, "point_value": 100.0},
    "GC": {"tick": 0.1, "point_value": 100.0},
    "MGC": {"tick": 0.1, "point_value": 10.0},
}


def root_symbol(instrument: str | None) -> str | None:
    """'MESH7' / 'MES 03-27' / 'MES' -> 'MES'. Longest matching root wins so
    'MES' isn't read as 'ES'."""
    if not instrument:
        return None
    s = instrument.upper().replace(" ", "")
    for root in sorted(CONTRACTS, key=len, reverse=True):
        if s.startswith(root):
            return root
    return None


def continuous_symbol(root: str) -> str:
    """Databento continuous front-month-by-volume symbol, e.g. 'MES.v.0'."""
    return f"{root}.v.0"


def fetch_bars(
    root: str, start: datetime, end: datetime, schema: str = "ohlcv-1s",
    client=None,
) -> pd.DataFrame:
    """1-second (default) OHLCV bars for the front-month contract, UTC index."""
    import databento as db  # imported lazily so tests don't need the package

    client = client or db.Historical()
    data = client.timeseries.get_range(
        dataset=DATASET,
        symbols=[continuous_symbol(root)],
        stype_in="continuous",
        schema=schema,
        start=start.astimezone(timezone.utc).isoformat(),
        end=end.astimezone(timezone.utc).isoformat(),
    )
    df = data.to_df()
    df.index = pd.to_datetime(df.index, utc=True)
    return df[["open", "high", "low", "close", "volume"]]


def calibrate_offset(
    observations: list[tuple[float, float]],
    stream_start: datetime,
    bars: pd.DataFrame,
    search_s: float = 180.0,
    step_s: float = 1.0,
    tick: float = 0.25,
) -> tuple[float, float]:
    """Find the offset (seconds) that best maps on-screen prices onto the tape.

    observations: (video_t, price_seen_on_screen) pairs.
    Cost per observation = distance from the price to the [low, high] range of
    the 1s bar at that wall-clock time, in ticks (0 if inside). Returns
    (best_offset_s, median_cost_ticks); a median cost above ~2 ticks means
    the fit is unreliable -- check the data before trusting timestamps.
    """
    if not observations or bars.empty:
        return 0.0, float("inf")
    idx = ((bars.index - pd.Timestamp(0, tz="UTC")) // pd.Timedelta(seconds=1)).to_numpy()  # epoch s, any resolution
    lows, highs = bars["low"].to_numpy(), bars["high"].to_numpy()
    base = stream_start.timestamp()
    vt = np.array([o[0] for o in observations])
    px = np.array([o[1] for o in observations])

    best = (0.0, float("inf"))
    for off in np.arange(-search_s, search_s + step_s, step_s):
        ts = base + vt + off
        pos = np.searchsorted(idx, ts, side="right") - 1
        valid = pos >= 0
        if valid.sum() < max(1, len(vt) // 2):
            continue
        p = pos[valid]
        lo, hi, x = lows[p], highs[p], px[valid]
        cost = np.where(x < lo, lo - x, np.where(x > hi, x - hi, 0.0)) / tick
        med = float(np.median(cost))
        # Prefer the offset closest to 0 among ties (YouTube start is roughly right).
        if med < best[1] - 1e-9 or (abs(med - best[1]) < 1e-9 and abs(off) < abs(best[0])):
            best = (float(off), med)
    return best


def to_wall_clock(stream_start: datetime, video_t: float, offset_s: float) -> datetime:
    return stream_start + timedelta(seconds=video_t + offset_s)
