"""Phases 2-5 CLI: research -> spec -> backtest -> paper/live -> daily review.

Phase 2 -- learn the strategy from the extracted trades (after extract_streams.py):
  uv run python scalp.py dataset                      # features at entries + flat moments
  uv run python scalp.py annotate                     # Claude notes per trade (cached)
  uv run python scalp.py mine                         # setup stats + rule mining (training streams)
  uv run python scalp.py propose --name trader_v1     # Claude drafts a spec -> strategies/specs/drafts/
  uv run python scalp.py validate strategies/specs/drafts/trader_v1.json   # vs trader on HOLDOUT streams

Phase 3 -- backtest:
  uv run python scalp.py backtest SPEC --start 2026-06-01 --end 2026-11-30
  uv run python scalp.py backtest SPEC --start ... --end ... --prop    # with prop-firm risk limits
  uv run python scalp.py stability SPEC --start ... --end ...          # month-by-month consistency

Phase 4 -- paper/live (paper broker unless --broker is given):
  uv run python scalp.py live SPEC
  uv run python scalp.py live SPEC --replay 2026-11-20                  # dry run on a past day

Phase 5 -- daily report + AI review (proposals are backtested, never applied):
  uv run python scalp.py report --date 2026-11-20 --spec SPEC --review --email
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import date, timedelta
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv
from rich.console import Console

console = Console()
RESEARCH = Path("data/research")


def _d(s: str) -> date:
    return date.fromisoformat(s)


def _dataset() -> pd.DataFrame:
    p = RESEARCH / "dataset.parquet"
    if not p.exists():
        sys.exit("run `scalp.py dataset` first")
    ds = pd.read_parquet(p)
    ann = RESEARCH / "annotations"
    if ann.exists():
        from analysis.annotate import load_all
        a = load_all()
        ds["setup_name"] = [a[(s, int(i))].setup_name if (s, i) in a and i == i and a[(s, int(i))].is_valid_trade else None
                            for s, i in zip(ds["session_id"], ds.get("trade_idx", pd.Series([None] * len(ds))))]
    return ds


# ------------------------------------------------------------------ phase 2
def cmd_dataset(a):
    from analysis.dataset import build, chronological_split, load_trades

    trades = load_trades(min_confidence=a.min_confidence)
    if trades.empty:
        sys.exit("no aligned trades found -- run extract_streams.py run (with DATABENTO_API_KEY set) first")
    ds = build(trades, negatives_per_trade=a.negatives)
    train, hold = chronological_split(ds, a.holdout)
    (RESEARCH / "split.json").write_text(json.dumps({"train": train, "holdout": hold}, indent=1))
    console.print(f"{int(ds['label'].sum())} entries, {int((ds['label'] == 0).sum())} flat samples; "
                  f"{len(train)} training streams, {len(hold)} holdout streams -> {RESEARCH}")


def cmd_annotate(a):
    from analysis.annotate import annotate_trade, trade_lookup
    from extraction.ingest import STREAMS_DIR
    from scalper.features import NUMERIC_FEATURES

    ds = pd.read_parquet(RESEARCH / "dataset.parquet")
    split = json.loads((RESEARCH / "split.json").read_text())
    trades = trade_lookup(STREAMS_DIR)
    pos = ds[(ds["label"] == 1) & ds["session_id"].isin(split["train"] if not a.all else ds["session_id"].unique())]
    for n, (_, row) in enumerate(pos.iterrows()):
        if a.limit and n >= a.limit:
            break
        t = trades.get((row["session_id"], int(row["trade_idx"])))
        if t is None:
            continue
        ann = annotate_trade(t, row[NUMERIC_FEATURES].to_dict())
        console.print(f"{row['session_id']}#{int(row['trade_idx'])}: {ann.setup_name if ann else 'FAILED'}")


def cmd_mine(a):
    from analysis import mine

    ds = _dataset()
    split = json.loads((RESEARCH / "split.json").read_text())
    mine.run(ds, split["train"])
    console.print(f"-> {RESEARCH / 'mining.md'}")


def cmd_propose(a):
    from analysis.annotate import load_all
    from analysis.strategist import propose

    mining = json.loads((RESEARCH / "mining.json").read_text())
    split = set(json.loads((RESEARCH / "split.json").read_text())["train"])
    anns = [v.model_dump() for (sid, _), v in load_all().items() if sid in split]
    prop = propose(mining, anns, a.instrument, a.name)
    console.print(prop.spec.model_dump_json(indent=1, exclude_none=True))
    console.print(f"\n[bold]Draft saved to strategies/specs/drafts/{prop.spec.name}.json[/] -- read the rationale file next to it.")


def cmd_validate(a):
    from analysis.validate import validate
    from scalper.spec import StrategySpec

    spec = StrategySpec.load(a.spec)
    ds = _dataset()
    split = json.loads((RESEARCH / "split.json").read_text())
    res = validate(spec, ds, split[a.on])
    for k, v in res.items():
        if not isinstance(v, pd.DataFrame):
            console.print(f"{k}: {v}")


# ------------------------------------------------------------------ phase 3
def _bars(root: str, start: date, end: date) -> pd.DataFrame:
    from scalper.data import load_range
    console.print(f"loading {root} 1s bars {start}..{end} (cached per day under data/bars/) ...")
    return load_range(root, start, end)


def cmd_backtest(a):
    from engine.risk.engine import RiskLimits
    from scalper.engine import backtest, research_limits, trades_frame
    from scalper.metrics import breakdown, summary
    from scalper.spec import StrategySpec

    spec = StrategySpec.load(a.spec)
    bars = _bars(spec.instrument, _d(a.start), _d(a.end))
    limits = RiskLimits() if a.prop else research_limits()
    tf = trades_frame(backtest(spec, bars, limits, a.slippage))
    s = summary(tf)
    console.rule(f"{spec.name} v{spec.version}  {a.start}..{a.end}  slippage={a.slippage} ticks  limits={'prop' if a.prop else 'research'}")
    for k, v in s.items():
        console.print(f"{k:.<28}{v}")
    if not tf.empty:
        console.print(breakdown(tf, "setup").to_string())
        out = Path(a.out or f"data/backtests/{spec.name}_{a.start}_{a.end}.csv")
        out.parent.mkdir(parents=True, exist_ok=True)
        tf.to_csv(out, index=False)
        console.print(f"trades -> {out}")


def cmd_stability(a):
    from scalper.engine import backtest, research_limits, trades_frame
    from scalper.metrics import summary
    from scalper.spec import StrategySpec

    spec = StrategySpec.load(a.spec)
    bars = _bars(spec.instrument, _d(a.start), _d(a.end))
    tf = trades_frame(backtest(spec, bars, research_limits(), a.slippage))
    if tf.empty:
        sys.exit("no trades")
    tf["month"] = pd.to_datetime(tf["entry_time"]).dt.tz_convert("America/New_York").dt.strftime("%Y-%m")
    rows = [{"month": m, **{k: summary(g)[k] for k in ("trades", "net_pnl", "expectancy", "win_rate", "profit_factor", "max_drawdown")}}
            for m, g in tf.groupby("month")]
    df = pd.DataFrame(rows)
    console.print(df.to_string(index=False))
    console.print(f"\nprofitable months: {(df['net_pnl'] > 0).sum()}/{len(df)}")


# ------------------------------------------------------------------ phase 4
def cmd_live(a):
    from live.notify import from_env
    from live.runner import LiveRunner, databento_feed, prior_for, replay_feed
    from scalper.data import load_session, session_bounds
    from scalper.spec import StrategySpec

    spec = StrategySpec.load(a.spec)
    notifier = from_env()
    broker = None
    if a.broker == "tradovate":
        from engine.broker.tradovate import TradovateAdapter
        broker = TradovateAdapter()
        broker.connect()
    if a.replay:
        d = _d(a.replay)
        runner = LiveRunner(spec, broker, notifier, prior=prior_for(spec.instrument, d))
        trades = runner.run(replay_feed(load_session(spec.instrument, d)))
    else:
        today = (pd.Timestamp.now(tz="America/New_York") + pd.Timedelta(hours=6)).date()
        start, _ = session_bounds(today)
        now = pd.Timestamp.now(tz="UTC")
        runner = LiveRunner(spec, broker, notifier, prior=prior_for(spec.instrument, today), live_from=now)
        console.print(f"[bold]{spec.name}[/] live on {spec.instrument} (broker={a.broker}); catching up from {start} ...")
        trades = runner.run(databento_feed(spec.instrument, pd.Timestamp(start)))
    console.print(f"{len(trades)} trades")


# ------------------------------------------------------------------ phase 5
def cmd_report(a):
    from live.notify import from_env
    from reports import daily
    from scalper.data import load_session

    d = _d(a.date)
    trades, fills, events = daily.load_day(d)
    root = a.instrument
    spec = None
    if a.spec:
        from scalper.spec import StrategySpec
        spec = StrategySpec.load(a.spec)
        root = spec.instrument
    try:
        bars = load_session(root, d)
    except Exception:  # noqa: BLE001
        bars = None
    md, html = daily.build(d, trades, fills, events, bars)

    if a.review:
        if spec is None:
            sys.exit("--review needs --spec")
        from reports.reviewer import evaluate_proposals, lookback_start, review_day, review_markdown
        from scalper.data import load_range
        from scalper.metrics import summary

        history = []
        for p in sorted(Path("data/live").glob("*/trades.jsonl")):
            t = pd.DataFrame([json.loads(x) for x in p.read_text().splitlines() if x.strip()])
            if not t.empty and p.parent.name < d.isoformat():
                history.append({"date": p.parent.name, **summary(t)})
        rev = review_day(spec, md, history)
        if rev is None:
            console.print("[red]review failed[/]")
        else:
            hist_bars = load_range(root, lookback_start(d, a.lookback), d - timedelta(days=1))
            results = evaluate_proposals(spec, rev, hist_bars, d, daily.REPORTS / d.isoformat() / "proposals")
            md, html = daily.build(d, trades, fills, events, bars, review_markdown(rev, results, a.lookback))
    console.print(md)
    if a.email:
        n = from_env()
        n.send(f"Daily trading report {d.isoformat()}", md, html, only={"EmailNotifier", "ConsoleNotifier"})
        n.flush()


def main(argv=None):
    load_dotenv()
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("dataset"); s.add_argument("--negatives", type=int, default=5)  # noqa: E702
    s.add_argument("--holdout", type=float, default=0.25); s.add_argument("--min-confidence", type=float, default=0.6); s.set_defaults(fn=cmd_dataset)  # noqa: E702
    s = sub.add_parser("annotate"); s.add_argument("--limit", type=int); s.add_argument("--all", action="store_true", help="include holdout streams"); s.set_defaults(fn=cmd_annotate)  # noqa: E702
    s = sub.add_parser("mine"); s.set_defaults(fn=cmd_mine)  # noqa: E702
    s = sub.add_parser("propose"); s.add_argument("--name", required=True); s.add_argument("--instrument", default="MES"); s.set_defaults(fn=cmd_propose)  # noqa: E702
    s = sub.add_parser("validate"); s.add_argument("spec"); s.add_argument("--on", choices=["holdout", "train"], default="holdout"); s.set_defaults(fn=cmd_validate)  # noqa: E702

    for name, fn in (("backtest", cmd_backtest), ("stability", cmd_stability)):
        s = sub.add_parser(name); s.add_argument("spec"); s.add_argument("--start", required=True); s.add_argument("--end", required=True)  # noqa: E702
        s.add_argument("--slippage", type=float, default=1.0, help="ticks per market fill"); s.set_defaults(fn=fn)  # noqa: E702
        if name == "backtest":
            s.add_argument("--prop", action="store_true", help="use RiskLimits() prop-firm limits"); s.add_argument("--out")  # noqa: E702

    s = sub.add_parser("live"); s.add_argument("spec"); s.add_argument("--replay", help="YYYY-MM-DD dry run on a past day")  # noqa: E702
    s.add_argument("--broker", choices=["paper", "tradovate"], default="paper"); s.set_defaults(fn=cmd_live)  # noqa: E702

    s = sub.add_parser("report"); s.add_argument("--date", default=date.today().isoformat()); s.add_argument("--spec")  # noqa: E702
    s.add_argument("--instrument", default="MES"); s.add_argument("--review", action="store_true"); s.add_argument("--lookback", type=int, default=40)  # noqa: E702
    s.add_argument("--email", action="store_true"); s.set_defaults(fn=cmd_report)  # noqa: E702

    a = p.parse_args(argv)
    a.fn(a)


if __name__ == "__main__":
    main()
