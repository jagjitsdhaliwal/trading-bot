"""Run the whole pipeline unattended: streams.txt -> trades -> strategy ->
backtest, then notify you. Re-run any time; finished steps are cached.

  ./autopilot.sh            # recommended: updates deps, starts this in the background
  uv run python autopilot.py [--urls streams.txt] [--whisper-model medium]

Stages:
  1. download every URL in streams.txt
  2. auto-detect the screen layout per channel (Claude vision)
  3. extract trades from each stream (transcript, panel reads, alignment)
  4. if there is enough data: research (dataset, annotate, mine, propose,
     validate on holdout streams) and a 3-month backtest of the draft spec
  5. write data/autopilot/summary.md and notify (macOS notification,
     plus email/Telegram if configured in .env)

Nothing here places trades. Going live stays a deliberate, manual step.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import traceback
from datetime import date, timedelta
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv

OUT = Path("data/autopilot")
MIN_TRADES_FOR_RESEARCH = 40
MIN_STREAMS_FOR_RESEARCH = 3

lines: list[str] = []


def log(msg: str) -> None:
    stamp = pd.Timestamp.now().strftime("%H:%M:%S")
    print(f"[{stamp}] {msg}", flush=True)
    lines.append(msg)


def mac_notify(title: str, text: str) -> None:
    if sys.platform == "darwin" and shutil.which("osascript"):
        safe = lambda s: s.replace('"', "'")  # noqa: E731
        subprocess.run(["osascript", "-e", f'display notification "{safe(text)}" with title "{safe(title)}"'], check=False)


def preflight() -> list[str]:
    problems = []
    if not shutil.which("ffmpeg"):
        problems.append("ffmpeg not found -- install with: brew install ffmpeg")
    if not any(shutil.which(r) for r in ("deno", "node", "bun")):
        problems.append("no JavaScript runtime (YouTube downloads will be slow) -- brew install deno")
    has_claude = bool(os.environ.get("ANTHROPIC_API_KEY")) or Path.home().joinpath(".config/anthropic").exists()
    if not has_claude:
        problems.append("no Claude credentials -- set ANTHROPIC_API_KEY in .env (or run `ant auth login`)")
    if not os.environ.get("DATABENTO_API_KEY"):
        problems.append("DATABENTO_API_KEY not set in .env -- trades can't be aligned to market data, so research/backtests are skipped")
    return problems


def stage_extract(urls_file: str, whisper_model: str, max_vision_calls: int) -> list[Path]:
    from extraction import autolayout, ingest
    from extraction.pipeline import process_session

    sessions: list[Path] = []
    for line in ingest.read_url_list(urls_file):
        url, layout_name = ingest.parse_line(line)
        log(f"downloading {url}")
        meta = ingest.download(url, layout_name)
        sdir = ingest.STREAMS_DIR / meta.session_id
        sessions.append(sdir)

        if meta.layout == "default":
            name = autolayout.slug(meta.channel or meta.session_id)
            if not (autolayout.LAYOUT_DIR / f"{name}.json").exists():
                log(f"detecting screen layout for '{meta.channel}' ...")
                layout, boxes = autolayout.detect(meta.video_path, sdir, name)
                log(f"  platform: {boxes.platform}; position panel found: {boxes.panel_found}. Check image: {sdir / 'layout_check.png'}")
            meta.layout = name
            (sdir / "meta.json").write_text(meta.model_dump_json(indent=2))

        log(f"extracting trades from {meta.session_id} ({meta.title[:60]})")
        trades = process_session(sdir, whisper_model=whisper_model, max_vision_calls=max_vision_calls)
        aligned = sum(t.entry_time is not None for t in trades)
        log(f"  {len(trades)} trades found, {aligned} aligned to exchange time -> {sdir / 'report.md'}")
    return sessions


def stage_research(instrument: str) -> dict:
    import scalp

    from analysis.dataset import load_trades

    trades = load_trades()
    n_streams = trades["session_id"].nunique() if not trades.empty else 0
    if len(trades) < MIN_TRADES_FOR_RESEARCH or n_streams < MIN_STREAMS_FOR_RESEARCH:
        log(f"research skipped: {len(trades)} usable trades from {n_streams} streams "
            f"(need >= {MIN_TRADES_FOR_RESEARCH} trades from >= {MIN_STREAMS_FOR_RESEARCH} streams). Add more streams to streams.txt.")
        return {}
    log("research: building dataset"); scalp.main(["dataset"])  # noqa: E702
    log("research: annotating trades with Claude"); scalp.main(["annotate"])  # noqa: E702
    log("research: mining patterns"); scalp.main(["mine"])  # noqa: E702
    name = f"trader_v{date.today():%Y%m%d}"
    log(f"research: drafting strategy spec '{name}'"); scalp.main(["propose", "--name", name, "--instrument", instrument])  # noqa: E702
    spec = Path(f"strategies/specs/drafts/{name}.json")
    from analysis.validate import validate
    from scalper.spec import StrategySpec

    split = json.loads(Path("data/research/split.json").read_text())
    res = {}
    if split["holdout"]:
        v = validate(StrategySpec.load(spec), scalp._dataset(), split["holdout"])
        res = {k: v[k] for k in ("recall", "precision", "trader_entries", "bot_entries") if k in v}
        res["bot"] = v.get("bot")
        log(f"holdout validation: recall={res.get('recall')} precision={res.get('precision')}")
    end = date.today() - timedelta(days=1)
    start = end - timedelta(days=90)
    log(f"backtesting {name} {start}..{end}")
    scalp.main(["backtest", str(spec), "--start", start.isoformat(), "--end", end.isoformat()])
    scalp.main(["stability", str(spec), "--start", start.isoformat(), "--end", end.isoformat()])
    res["spec"] = str(spec)
    return res


def main(argv=None) -> None:
    load_dotenv()
    p = argparse.ArgumentParser()
    p.add_argument("--urls", default="streams.txt")
    p.add_argument("--whisper-model", default="medium", help="'medium' is a good CPU default on a Mac; 'large-v3' is more accurate but slower")
    p.add_argument("--max-vision-calls", type=int, default=1500)
    p.add_argument("--instrument", default="MES")
    p.add_argument("--no-research", action="store_true")
    a = p.parse_args(argv)

    OUT.mkdir(parents=True, exist_ok=True)
    log("autopilot started")
    problems = preflight()
    for pr in problems:
        log(f"WARNING: {pr}")
    if any("ffmpeg" in pr or "Claude" in pr for pr in problems):
        log("cannot continue without ffmpeg and Claude credentials")
        mac_notify("Trading bot autopilot", "Setup needed -- see data/autopilot/summary.md")
        (OUT / "summary.md").write_text("\n".join(f"- {x}" for x in lines) + "\n")
        sys.exit(1)

    ok = True
    try:
        if not Path(a.urls).exists():
            raise FileNotFoundError(f"{a.urls} not found -- add stream URLs, one per line")
        stage_extract(a.urls, a.whisper_model, a.max_vision_calls)
        subprocess.run([sys.executable, "extract_streams.py", "export"], check=False)
        if not a.no_research and os.environ.get("DATABENTO_API_KEY"):
            stage_research(a.instrument)
    except Exception as e:  # noqa: BLE001
        ok = False
        log(f"FAILED: {e}")
        log(traceback.format_exc())

    summary = "# Autopilot run\n\n" + "\n".join(f"- {x}" for x in lines) + "\n"
    (OUT / "summary.md").write_text(summary)
    title = "Trading bot autopilot " + ("finished" if ok else "FAILED")
    mac_notify(title, lines[-1][:200] if lines else "")
    try:
        from live.notify import from_env
        n = from_env()
        n.send(title, summary)
        n.flush()
    except Exception:  # noqa: BLE001
        pass
    log(f"summary -> {OUT / 'summary.md'}")


if __name__ == "__main__":
    main()
