"""End-of-day report for a live/paper run (or any trades list).

Reads data/live/<date>/{trades,fills,events}.jsonl, computes stats, draws an
equity curve and one small chart per trade from that day's 1s bars, and
writes data/reports/<date>/report.{md,html}. Optionally emails the HTML.
"""

from __future__ import annotations

import base64
import io
import json
from datetime import date
from pathlib import Path

import pandas as pd

from live.runner import LIVE_DIR
from scalper.metrics import breakdown, summary

REPORTS = Path("data/reports")


def _jsonl(p: Path) -> list[dict]:
    return [json.loads(x) for x in p.read_text().splitlines() if x.strip()] if p.exists() else []


def load_day(d: date, live_dir: Path = LIVE_DIR) -> tuple[pd.DataFrame, pd.DataFrame, list[dict]]:
    base = live_dir / d.isoformat()
    trades = pd.DataFrame(_jsonl(base / "trades.jsonl"))
    fills = pd.DataFrame(_jsonl(base / "fills.jsonl"))
    events = _jsonl(base / "events.jsonl")
    for c in ("entry_time", "exit_time"):
        if c in trades:
            trades[c] = pd.to_datetime(trades[c], utc=True)
    return trades, fills, events


def slippage_stats(fills: pd.DataFrame, tick: float = 0.25) -> dict:
    if fills.empty or "broker_price" not in fills or fills["broker_price"].isna().all():
        return {}
    d = (fills["broker_price"] - fills["model_price"]).abs() / tick
    return {"fills": int(len(d)), "avg_slip_vs_model_ticks": round(float(d.mean()), 2), "max_slip_ticks": round(float(d.max()), 2)}


def _png(fig) -> str:
    import matplotlib.pyplot as plt

    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=90, bbox_inches="tight")
    plt.close(fig)
    return base64.b64encode(buf.getvalue()).decode()


def charts(trades: pd.DataFrame, bars: pd.DataFrame | None) -> dict[str, str]:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out: dict[str, str] = {}
    if trades.empty:
        return out
    fig, ax = plt.subplots(figsize=(7, 2.4))
    t = trades.sort_values("exit_time")
    ax.step(t["exit_time"].dt.tz_convert("America/New_York"), t["pnl"].cumsum(), where="post")
    ax.axhline(0, color="grey", lw=0.5)
    ax.set_title("Cumulative P&L ($)")
    out["equity"] = _png(fig)
    if bars is None or bars.empty:
        return out
    for i, tr in trades.iterrows():
        w = bars.loc[tr["entry_time"] - pd.Timedelta(minutes=5): tr["exit_time"] + pd.Timedelta(minutes=2)]
        if w.empty:
            continue
        fig, ax = plt.subplots(figsize=(5, 2.2))
        ax.plot(w.index.tz_convert("America/New_York"), w["close"], lw=0.8, color="black")
        c = "green" if tr["side"] == "LONG" else "red"
        ax.scatter([tr["entry_time"].tz_convert("America/New_York")], [tr["entry_price"]], marker="^" if c == "green" else "v", color=c, zorder=3)
        ax.scatter([tr["exit_time"].tz_convert("America/New_York")], [tr["exit_price"]], marker="x", color="blue", zorder=3)
        ax.set_title(f"#{i} {tr['setup']} {tr['side']} {tr['exit_reason']} ${tr['pnl']:.0f}", fontsize=8)
        ax.tick_params(labelsize=6)
        out[f"trade_{i}"] = _png(fig)
    return out


def build(d: date, trades: pd.DataFrame, fills: pd.DataFrame, events: list[dict], bars: pd.DataFrame | None = None,
          review_md: str = "") -> tuple[str, str]:
    s = summary(trades) if not trades.empty else {"trades": 0}
    slip = slippage_stats(fills)
    halts = [e for e in events if e.get("type") in ("halt", "rejected")]
    md = [f"# Daily report {d.isoformat()}", "", "## Summary", ""]
    md += [f"- **{k}**: {v}" for k, v in s.items()]
    if slip:
        md += ["", "## Execution vs. model", ""] + [f"- **{k}**: {v}" for k, v in slip.items()]
    if halts:
        md += ["", "## Risk events", ""] + [f"- {e['time']}: {e['type']} -- {e.get('reason')}" for e in halts]
    if not trades.empty:
        md += ["", "## By setup", "", breakdown(trades, "setup").to_markdown(), "", "## By hour (ET)", "", breakdown(trades, "hour").to_markdown()]
        cols = ["setup", "side", "qty", "entry_time", "entry_price", "exit_price", "points", "pnl", "mfe", "mae", "exit_reason", "hold_s"]
        tt = trades[[c for c in cols if c in trades]].copy()
        tt["entry_time"] = tt["entry_time"].dt.tz_convert("America/New_York").dt.strftime("%H:%M:%S")
        md += ["", "## Trades", "", tt.round(2).to_markdown(index=False)]
    if review_md:
        md += ["", review_md]
    md_text = "\n".join(md) + "\n"

    imgs = charts(trades, bars)
    import html as _h
    body = "".join(f'<img src="data:image/png;base64,{b}"/>' for b in imgs.values())
    html = f"<html><body style='font-family:sans-serif'><pre>{_h.escape(md_text)}</pre>{body}</body></html>"
    out = REPORTS / d.isoformat()
    out.mkdir(parents=True, exist_ok=True)
    (out / "report.md").write_text(md_text)
    (out / "report.html").write_text(html)
    return md_text, html
