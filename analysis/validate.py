"""Does the spec actually behave like the trader?

Replays a spec on the exact days of a set of streams (normally the holdout
streams, never used to design it) and compares its trades with the trader's:

  recall    = share of trader entries the bot also took (same side, within ±window)
  precision = share of bot entries that match a trader entry
  P&L       = bot vs trader on those days (trader P&L at 1 contract, before fees)

High recall + decent precision -> the rules capture the strategy.
Low recall -> the trader uses information the rules don't have.
Low precision -> the rules are too loose (the bot trades when the trader wouldn't).
"""

from __future__ import annotations

import pandas as pd

from engine.risk.engine import RiskLimits
from extraction.market_data import CONTRACTS
from scalper import data as bardata
from scalper.engine import backtest, research_limits, trades_frame
from scalper.features import ET, session_date
from scalper.metrics import summary
from scalper.spec import StrategySpec


def match(trader: pd.DataFrame, bot: pd.DataFrame, window_s: int = 90) -> tuple[float, float, pd.DataFrame]:
    trader = trader.sort_values("time").reset_index(drop=True)
    bot = bot.sort_values("entry_time").reset_index(drop=True)
    used: set[int] = set()
    matches = []
    for i, t in trader.iterrows():
        cand = bot[(bot["side"] == t["side"]) & ((bot["entry_time"] - t["time"]).abs() <= pd.Timedelta(seconds=window_s))]
        cand = cand[~cand.index.isin(used)]
        if len(cand):
            j = (cand["entry_time"] - t["time"]).abs().idxmin()
            used.add(j)
            matches.append({"trader_time": t["time"], "bot_time": bot.loc[j, "entry_time"], "side": t["side"],
                            "lag_s": (bot.loc[j, "entry_time"] - t["time"]).total_seconds(),
                            "trader_points": t.get("points"), "bot_points": bot.loc[j, "points"]})
    recall = len(matches) / len(trader) if len(trader) else 0.0
    precision = len(used) / len(bot) if len(bot) else 0.0
    return recall, precision, pd.DataFrame(matches)


def validate(spec: StrategySpec, ds: pd.DataFrame, sessions: list[str], limits: RiskLimits | None = None, window_s: int = 90) -> dict:
    pos = ds[(ds["label"] == 1) & ds["session_id"].isin(sessions)].copy()
    if pos.empty:
        return {"error": "no trader entries in these sessions"}
    pos["time"] = pd.to_datetime(pos["time"], utc=True)
    days = sorted(set(session_date(pd.DatetimeIndex(pos["time"]).tz_convert(ET))))
    bars = pd.concat([bardata.load_session(spec.instrument, d) for d in days]).sort_index()
    bot = trades_frame(backtest(spec, bars, limits or research_limits()))
    if not bot.empty:
        bot["entry_time"] = pd.to_datetime(bot["entry_time"], utc=True)
    recall, precision, m = match(pos, bot, window_s) if not bot.empty else (0.0, 0.0, pd.DataFrame())
    pv = CONTRACTS[spec.instrument]["point_value"]
    return {
        "sessions": len(sessions), "days": len(days),
        "trader_entries": int(len(pos)), "bot_entries": int(len(bot)),
        "recall": round(recall, 3), "precision": round(precision, 3),
        "median_lag_s": float(m["lag_s"].median()) if not m.empty else None,
        "trader_pnl_1lot_gross": round(float(pos["points"].sum() * pv), 2),
        "bot": summary(bot),
        "matches": m,
        "bot_trades": bot,
    }
