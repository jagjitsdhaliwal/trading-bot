"""Build the research dataset: one row per trader entry (label=1) plus
sampled 'stayed flat' moments from the same sessions (label=0)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from extraction.ingest import STREAMS_DIR
from extraction.market_data import CONTRACTS, root_symbol
from scalper import data as bardata
from scalper.features import ET, NUMERIC_FEATURES, compute_features, excursions, rth_summary, session_date

OUT = Path("data/research")


def load_trades(streams_dir: Path = STREAMS_DIR, min_confidence: float = 0.6) -> pd.DataFrame:
    rows = []
    for tf in sorted(streams_dir.glob("*/trades.json")):
        for t in json.loads(tf.read_text()):
            if t.get("entry_time") is None:
                continue  # not aligned to exchange time -> can't attach market features
            if t["confidence"] < min_confidence or t.get("exit_time") is None:
                continue
            rows.append(t)
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    df["entry_time"] = pd.to_datetime(df["entry_time"], utc=True)
    df["exit_time"] = pd.to_datetime(df["exit_time"], utc=True)
    return df.sort_values("entry_time").reset_index(drop=True)


def build(
    trades: pd.DataFrame, negatives_per_trade: int = 5, exclusion_s: int = 120,
    seed: int = 0, default_root: str = "MES",
) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows: list[dict] = []
    trades = trades.copy()
    trades["root"] = trades["instrument"].map(root_symbol).fillna(default_root)
    trades["sdate"] = session_date(pd.DatetimeIndex(trades["entry_time"]).tz_convert(ET))

    for (root, sdate), day_trades in trades.groupby(["root", "sdate"]):
        tick = CONTRACTS[root]["tick"]
        bars = bardata.load_session(root, sdate)
        prev = bardata.load_session(root, pd.Timestamp(sdate) - pd.offsets.BDay(1))
        f = compute_features(bars, rth_summary(prev) if not prev.empty else None, tick)
        idx = f.index

        busy = np.zeros(len(idx), dtype=bool)
        for _, t in day_trades.iterrows():
            side = 1 if t["side"] == "LONG" else -1
            # decision time = last bar strictly before the fill
            i = idx.searchsorted(t["entry_time"], side="left") - 1
            if i < 0:
                continue
            mfe, mae = excursions(bars, t["entry_time"], t["exit_time"], t["avg_entry"], side)
            row = {
                "label": 1, "side": t["side"], "time": idx[i], "session_id": t["session_id"], "trade_idx": t["trade_idx"],
                "root": root, "points": t["points"], "mfe_ticks": mfe / tick, "mae_ticks": mae / tick,
                "hold_s": (t["exit_time"] - t["entry_time"]).total_seconds(), "max_qty": t["max_qty"],
            }
            row.update(f.iloc[i][NUMERIC_FEATURES].to_dict())
            rows.append(row)
            lo = idx.searchsorted(t["entry_time"] - pd.Timedelta(seconds=exclusion_s))
            hi = idx.searchsorted(t["exit_time"] + pd.Timedelta(seconds=exclusion_s))
            busy[lo:hi] = True

        # negatives: RTH moments within the trader's active window, flat, away from entries
        first, last = day_trades["entry_time"].min(), day_trades["exit_time"].max()
        cand = np.flatnonzero((f["in_rth"].to_numpy() == 1) & ~busy & (idx >= first - pd.Timedelta(minutes=30)) & (idx <= last + pd.Timedelta(minutes=30)))
        n = min(len(cand), negatives_per_trade * len(day_trades))
        for i in rng.choice(cand, size=n, replace=False) if n else []:
            row = {"label": 0, "side": None, "time": idx[i], "session_id": day_trades["session_id"].iloc[0], "root": root}
            row.update(f.iloc[i][NUMERIC_FEATURES].to_dict())
            rows.append(row)

    ds = pd.DataFrame(rows).sort_values("time").reset_index(drop=True)
    OUT.mkdir(parents=True, exist_ok=True)
    ds.to_parquet(OUT / "dataset.parquet")
    return ds


def chronological_split(ds: pd.DataFrame, holdout_frac: float = 0.25) -> tuple[list[str], list[str]]:
    """Train/holdout by stream, in time order: the last ~25% of streams are
    never looked at while designing the strategy."""
    order = ds.groupby("session_id")["time"].min().sort_values().index.tolist()
    k = max(1, int(round(len(order) * (1 - holdout_frac)))) if len(order) > 1 else len(order)
    return order[:k], order[k:]
