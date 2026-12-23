"""Market features for futures scalping, computed from 1-second OHLCV bars.

This one module is used by:
  * Phase 2 research: features at each of the trader's entries vs. moments
    they did not trade
  * Phase 3 backtests: vectorised over a whole session
  * Phase 4 live: on a rolling buffer, then the last row is read
so a strategy sees identical numbers in research, backtest and live.

No lookahead: minute-level indicators (ATR, EMAs) use only *closed* 1-minute
bars, shifted so a value becomes visible at the second after the minute
closes. Price-relative features use the current 1s close, which is known
at the moment a decision is made (the order fills on the *next* bar).

All distances are in index points unless the name ends in _atr (ATR units)
or _ticks.

Sessions follow CME Globex: 18:00 ET (previous day) -> 17:00 ET. "RTH" is
09:30-16:00 ET, which is when prior-day levels, the opening range and RTH
VWAP are anchored.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, time, timedelta

import numpy as np
import pandas as pd

ET = "America/New_York"
RTH_OPEN, RTH_CLOSE = time(9, 30), time(16, 0)
OR_MINUTES = 15


@dataclass
class PriorDay:
    """Levels carried from the previous session's RTH."""

    high: float
    low: float
    close: float


def session_date(ts_et: pd.DatetimeIndex) -> np.ndarray:
    """Globex session date: bars at/after 18:00 ET belong to the next day."""
    shifted = ts_et + pd.Timedelta(hours=6)
    return shifted.date


def split_sessions(bars: pd.DataFrame) -> dict[date, pd.DataFrame]:
    idx_et = bars.index.tz_convert(ET)
    sd = session_date(idx_et)
    return {d: g for d, g in bars.groupby(sd)}


def rth_summary(session: pd.DataFrame) -> PriorDay | None:
    et = session.index.tz_convert(ET)
    m = (et.time >= RTH_OPEN) & (et.time < RTH_CLOSE)
    rth = session[m]
    if rth.empty:
        return None
    return PriorDay(high=float(rth["high"].max()), low=float(rth["low"].min()), close=float(rth["close"].iloc[-1]))


def _ema(s: pd.Series, n: int) -> pd.Series:
    return s.ewm(span=n, adjust=False, min_periods=n).mean()


def compute_features(session: pd.DataFrame, prior: PriorDay | None = None, tick: float = 0.25) -> pd.DataFrame:
    """Feature frame indexed like `session` (one Globex session of 1s bars,
    UTC tz-aware index, columns open/high/low/close/volume)."""
    df = session.sort_index()
    idx = df.index
    et = idx.tz_convert(ET)
    t_et = et.time
    px = df["close"]
    out = pd.DataFrame(index=idx)
    out["price"] = px
    out["high"] = df["high"]
    out["low"] = df["low"]

    # --- minute indicators on closed bars ------------------------------------
    m1 = df.resample("1min", label="right", closed="left").agg(
        {"open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum"}
    ).dropna(subset=["close"])
    prev_close = m1["close"].shift(1)
    tr = pd.concat([m1["high"] - m1["low"], (m1["high"] - prev_close).abs(), (m1["low"] - prev_close).abs()], axis=1).max(axis=1)
    m1_feat = pd.DataFrame(index=m1.index)
    m1_feat["atr"] = tr.rolling(14, min_periods=5).mean()
    m1_feat["ema9"] = _ema(m1["close"], 9)
    m1_feat["ema20"] = _ema(m1["close"], 20)
    m1_feat["ema9_slope"] = m1_feat["ema9"] - m1_feat["ema9"].shift(5)
    # label="right": a bar stamped 10:01 covers 10:00-10:01 and is known from 10:01:00 on.
    mf = m1_feat.reindex(idx, method="ffill")
    atr = mf["atr"].clip(lower=tick)
    out["atr_1m"] = mf["atr"]
    out["ema9"] = mf["ema9"]
    out["ema20"] = mf["ema20"]
    out["dist_ema9_atr"] = (px - mf["ema9"]) / atr
    out["dist_ema20_atr"] = (px - mf["ema20"]) / atr
    out["ema_trend"] = np.sign(mf["ema9"] - mf["ema20"])
    out["ema9_slope_atr"] = mf["ema9_slope"] / atr

    # --- momentum over time windows (time-based: 1s bars have gaps) ----------
    t_ns = idx.as_unit("ns").asi8
    pxv = px.to_numpy()
    for label, secs in (("30s", 30), ("1m", 60), ("5m", 300), ("15m", 900)):
        # price as of `secs` ago (last bar at or before t - secs)
        j = np.searchsorted(t_ns, t_ns - secs * 10**9, side="right") - 1
        past = np.where(j >= 0, pxv[np.clip(j, 0, None)], np.nan)
        out[f"ret_{label}_atr"] = (pxv - past) / atr.to_numpy()

    # --- volume ---------------------------------------------------------------
    vol = df["volume"].astype(float)
    v5 = vol.rolling("300s").sum()
    v60 = vol.rolling("3600s").sum()
    out["rvol_5m"] = v5 / (v60 / 12).replace(0, np.nan)
    v30 = vol.rolling("30s").sum()
    out["vol_burst_30s"] = v30 / (v5 / 10).replace(0, np.nan)

    # --- session structure ----------------------------------------------------
    in_rth = (t_et >= RTH_OPEN) & (t_et < RTH_CLOSE)
    out["in_rth"] = in_rth.astype(int)
    open_dt = pd.Timestamp.combine(et[-1].date(), RTH_OPEN).tz_localize(ET) if len(et) else None
    secs_since_open = (et - open_dt).total_seconds() if open_dt is not None else np.full(len(idx), np.nan)
    out["mins_since_open"] = np.asarray(secs_since_open) / 60.0

    # VWAP anchored at RTH open (NaN before), and at Globex open.
    typical = (df["high"] + df["low"] + df["close"]) / 3
    pv, v = typical * vol, vol
    out["vwap_globex"] = pv.cumsum() / v.cumsum().replace(0, np.nan)
    rth_pv = pv.where(in_rth, 0).cumsum()
    rth_v = v.where(in_rth, 0).cumsum()
    vwap_rth = (rth_pv / rth_v.replace(0, np.nan)).where(out["mins_since_open"] >= 0)
    out["vwap"] = vwap_rth
    out["dist_vwap_atr"] = (px - vwap_rth) / atr
    out["dist_vwap_globex_atr"] = (px - out["vwap_globex"]) / atr

    # Overnight high/low (Globex open -> RTH open), known from RTH open.
    pre = out["mins_since_open"] < 0
    onh = df["high"].where(pre).max()
    onl = df["low"].where(pre).min()
    out["onh"] = np.where(~pre, onh, np.nan)
    out["onl"] = np.where(~pre, onl, np.nan)

    # Opening range: first OR_MINUTES of RTH, known once complete.
    in_or = (out["mins_since_open"] >= 0) & (out["mins_since_open"] < OR_MINUTES)
    or_done = out["mins_since_open"] >= OR_MINUTES
    out["orh"] = np.where(or_done, df["high"].where(in_or).max(), np.nan)
    out["orl"] = np.where(or_done, df["low"].where(in_or).min(), np.nan)

    # High/low of day so far (RTH), excluding the current bar.
    hod = df["high"].where(in_rth).cummax().shift(1)
    lod = df["low"].where(in_rth).cummin().shift(1)
    out["hod"], out["lod"] = hod, lod
    rng = (hod - lod).replace(0, np.nan)
    out["day_range_pos"] = (px - lod) / rng

    if prior is not None:
        out["pdh"], out["pdl"], out["pdc"] = prior.high, prior.low, prior.close
    else:
        out["pdh"] = out["pdl"] = out["pdc"] = np.nan

    levels = ["vwap", "onh", "onl", "orh", "orl", "hod", "lod", "pdh", "pdl", "pdc"]
    for lv in levels:
        out[f"dist_{lv}_ticks"] = (px - out[lv]) / tick
    dist = out[[f"dist_{lv}_ticks" for lv in levels]].abs().to_numpy()
    has = ~np.isnan(dist).all(axis=1)
    filled = np.where(np.isnan(dist), np.inf, dist)
    out["nearest_level_ticks"] = np.where(has, filled.min(axis=1), np.nan)
    out["nearest_level"] = np.where(has, np.array(levels, dtype=object)[filled.argmin(axis=1)], None)

    # Bar-shape of the last closed minute (rejection wicks etc.).
    body = (m1["close"] - m1["open"])
    span = (m1["high"] - m1["low"]).replace(0, np.nan)
    m1_shape = pd.DataFrame({
        "last1m_body_frac": body / span,
        "last1m_upper_wick_frac": (m1["high"] - m1[["open", "close"]].max(axis=1)) / span,
        "last1m_lower_wick_frac": (m1[["open", "close"]].min(axis=1) - m1["low"]) / span,
    }).reindex(idx, method="ffill")
    out = pd.concat([out, m1_shape], axis=1)
    return out


# Columns a strategy spec may reference and the research tools model on.
NUMERIC_FEATURES = [
    "dist_ema9_atr", "dist_ema20_atr", "ema_trend", "ema9_slope_atr",
    "ret_30s_atr", "ret_1m_atr", "ret_5m_atr", "ret_15m_atr",
    "rvol_5m", "vol_burst_30s", "mins_since_open", "atr_1m",
    "dist_vwap_atr", "dist_vwap_globex_atr", "day_range_pos",
    "dist_vwap_ticks", "dist_onh_ticks", "dist_onl_ticks", "dist_orh_ticks", "dist_orl_ticks",
    "dist_hod_ticks", "dist_lod_ticks", "dist_pdh_ticks", "dist_pdl_ticks", "dist_pdc_ticks",
    "nearest_level_ticks", "last1m_body_frac", "last1m_upper_wick_frac", "last1m_lower_wick_frac",
]


def features_for_bars(bars: pd.DataFrame, tick: float = 0.25) -> dict[date, pd.DataFrame]:
    """Compute features session by session, carrying prior-day RTH levels."""
    out: dict[date, pd.DataFrame] = {}
    prior: PriorDay | None = None
    for d, sess in sorted(split_sessions(bars).items()):
        out[d] = compute_features(sess, prior, tick)
        prior = rth_summary(sess) or prior
    return out


def excursions(bars: pd.DataFrame, start: pd.Timestamp, end: pd.Timestamp, entry: float, side: int) -> tuple[float, float]:
    """(MFE, MAE) in points for a position held from start to end."""
    w = bars.loc[start:end]
    if w.empty:
        return 0.0, 0.0
    if side > 0:
        return float(w["high"].max() - entry), float(entry - w["low"].min())
    return float(entry - w["low"].min()), float(w["high"].max() - entry)


def window(bars: pd.DataFrame, ts: pd.Timestamp, seconds: int) -> pd.DataFrame:
    return bars.loc[ts: ts + timedelta(seconds=seconds)]


FEATURE_DOCS: dict[str, str] = {
    "price": "last 1s close",
    "dist_ema9_atr": "(price - EMA9 of 1m closes) / 1m ATR",
    "dist_ema20_atr": "(price - EMA20 of 1m closes) / 1m ATR",
    "ema_trend": "+1 if EMA9 > EMA20 on 1m, -1 if below",
    "ema9_slope_atr": "change in 1m EMA9 over last 5 minutes / ATR (trend strength)",
    "ret_30s_atr": "price change over last 30s / ATR", "ret_1m_atr": "price change over last 1m / ATR",
    "ret_5m_atr": "price change over last 5m / ATR", "ret_15m_atr": "price change over last 15m / ATR",
    "rvol_5m": "volume last 5m vs average 5m volume over the last hour (1 = normal)",
    "vol_burst_30s": "volume last 30s vs average 30s volume over last 5m",
    "mins_since_open": "minutes since 09:30 ET (negative = pre-market)",
    "atr_1m": "14-period ATR of 1m bars, in points",
    "dist_vwap_atr": "(price - RTH VWAP) / ATR", "dist_vwap_globex_atr": "(price - Globex-session VWAP) / ATR",
    "day_range_pos": "0 = at low of day, 1 = at high of day (RTH so far)",
    "dist_vwap_ticks": "price - RTH VWAP, in ticks",
    "dist_onh_ticks": "price - overnight high, ticks", "dist_onl_ticks": "price - overnight low, ticks",
    "dist_orh_ticks": "price - 15-min opening range high, ticks (after 09:45)",
    "dist_orl_ticks": "price - 15-min opening range low, ticks (after 09:45)",
    "dist_hod_ticks": "price - RTH high of day so far, ticks", "dist_lod_ticks": "price - RTH low of day so far, ticks",
    "dist_pdh_ticks": "price - prior day RTH high, ticks", "dist_pdl_ticks": "price - prior day RTH low, ticks",
    "dist_pdc_ticks": "price - prior day RTH close, ticks",
    "nearest_level_ticks": "absolute distance to the nearest of the levels above, ticks",
    "last1m_body_frac": "last closed 1m bar: (close-open)/(high-low); +1 strong up bar, -1 strong down bar",
    "last1m_upper_wick_frac": "last closed 1m bar upper wick as fraction of its range",
    "last1m_lower_wick_frac": "last closed 1m bar lower wick as fraction of its range",
    "in_rth": "1 during 09:30-16:00 ET",
}
