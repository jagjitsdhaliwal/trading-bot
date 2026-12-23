"""Performance statistics for scalping trade lists."""

from __future__ import annotations

import numpy as np
import pandas as pd


def summary(trades: pd.DataFrame) -> dict:
    if trades.empty:
        return {"trades": 0}
    pnl = trades["pnl"].astype(float)
    wins, losses = pnl[pnl > 0], pnl[pnl <= 0]
    equity = pnl.cumsum()
    dd = (equity.cummax() - equity).max()
    days = pd.to_datetime(trades["entry_time"]).dt.tz_convert("America/New_York").dt.date
    daily = pnl.groupby(days.values).sum()
    return {
        "trades": int(len(pnl)),
        "days": int(daily.size),
        "net_pnl": round(float(pnl.sum()), 2),
        "win_rate": round(float((pnl > 0).mean()), 3),
        "avg_win": round(float(wins.mean()), 2) if len(wins) else 0.0,
        "avg_loss": round(float(losses.mean()), 2) if len(losses) else 0.0,
        "expectancy": round(float(pnl.mean()), 2),
        "expectancy_points": round(float(trades["points"].mean()), 3),
        "profit_factor": round(float(wins.sum() / -losses.sum()), 2) if losses.sum() < 0 else float("inf"),
        "max_drawdown": round(float(dd), 2),
        "green_days_pct": round(float((daily > 0).mean()), 3),
        "worst_day": round(float(daily.min()), 2),
        "best_day": round(float(daily.max()), 2),
        "daily_sharpe": round(float(daily.mean() / daily.std() * np.sqrt(252)), 2) if daily.std() > 0 else None,
        "avg_hold_s": round(float(trades["hold_s"].mean()), 1),
        "commission": round(float(trades["commission"].sum()), 2),
    }


def breakdown(trades: pd.DataFrame, by: str) -> pd.DataFrame:
    if trades.empty:
        return pd.DataFrame()
    t = trades.copy()
    if by == "hour":
        t["hour"] = pd.to_datetime(t["entry_time"]).dt.tz_convert("America/New_York").dt.hour
    g = t.groupby(by)["pnl"]
    return pd.DataFrame({
        "trades": g.size(), "net": g.sum().round(2), "win_rate": g.apply(lambda s: (s > 0).mean()).round(3),
        "expectancy": g.mean().round(2),
    })
