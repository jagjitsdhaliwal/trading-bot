"""Orchestrates Phase 1 for one stream. Every step caches its output in the
session directory, so an interrupted run resumes where it stopped and you can
re-run a later step (e.g. after editing a layout) without redoing the
expensive ones -- delete the step's output file to force a redo.

data/streams/<id>/
  video.mp4, meta.json          ingest
  transcript.json / .txt        transcribe
  speech_events.json            speech_events
  changes.json                  pixel-change times in the position cell
  panel_crops/, readings.jsonl  vision reads (append-only cache)
  frames/                       chart screenshots around each fill
  trades.json, report.md        output
"""

from __future__ import annotations

import json
import os
from datetime import timedelta
from pathlib import Path

from rich.console import Console

from extraction import fuse, market_data, speech_events, transcribe, video
from extraction.ingest import load_meta
from extraction.models import PanelReading, SessionMeta, SpeechEvent, Trade

LAYOUT_DIR = Path(__file__).parent / "layouts"
console = Console()


def load_layout(name: str) -> dict:
    path = LAYOUT_DIR / f"{name}.json"
    if not path.exists():
        raise FileNotFoundError(f"No layout '{name}' at {path}. Copy layouts/default.json and edit it.")
    return json.loads(path.read_text())


def _read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(ln) for ln in path.read_text().splitlines() if ln.strip()]


def candidate_times(
    changes: list[float], speech: list[SpeechEvent], duration: float,
    periodic_s: float, max_calls: int,
) -> list[float]:
    """Times at which to read the position panel, highest-value first:
    either side of each pixel change, around each spoken action, then a
    periodic sweep to catch anything both signals missed."""
    tiers: list[list[float]] = [
        [t for c in changes for t in (c - 1.0, c + 2.0)],
        [t for s in speech for t in (s.video_t - 3.0, s.video_t + 6.0)],
        [i * periodic_s for i in range(int(duration // periodic_s) + 1)] if periodic_s > 0 else [],
    ]
    chosen: set[float] = set()
    for tier in tiers:
        for t in tier:
            if len(chosen) >= max_calls:
                break
            if 0 <= t <= duration:
                chosen.add(round(t * 2) / 2)  # 0.5s grid dedupes near-identical reads
    return sorted(chosen)


def process_session(
    session_dir: Path,
    whisper_model: str = "large-v3",
    max_vision_calls: int = 1500,
    skip_vision: bool = False,
) -> list[Trade]:
    meta = load_meta(session_dir)
    layout = load_layout(meta.layout)
    vpath = Path(meta.video_path or session_dir / "video.mp4")
    info = video.probe(vpath)
    console.rule(f"[bold]{meta.session_id}[/] {meta.title[:70]}")

    # 1. Transcript
    console.print("transcribing ...")
    segs = transcribe.transcribe(vpath, session_dir / "transcript.json", whisper_model)
    (session_dir / "transcript.txt").write_text(transcribe.to_text(segs))

    # 2. Speech events
    speech = speech_events.detect_speech_events(segs)
    (session_dir / "speech_events.json").write_text(json.dumps([s.model_dump(mode="json") for s in speech], indent=1))
    console.print(f"speech events: {len(speech)}")

    # 3. Pixel change detection on the position cell
    changes_path = session_dir / "changes.json"
    if changes_path.exists():
        changes = json.loads(changes_path.read_text())
    else:
        console.print("scanning position cell for changes ...")
        roi = tuple(layout.get("position_cell") or layout["position_panel"])
        changes = video.detect_changes(
            video.iter_roi_frames(vpath, roi, fps=layout.get("sample_fps", 2.0)),  # type: ignore[arg-type]
            threshold=layout.get("change_threshold", 3.0),
            min_gap_s=layout.get("min_change_gap_s", 1.0),
        )
        changes_path.write_text(json.dumps(changes))
    console.print(f"position-cell changes: {len(changes)}")

    # 4. Vision reads of the panel
    readings_path = session_dir / "readings.jsonl"
    readings = [PanelReading.model_validate(r) for r in _read_jsonl(readings_path)]
    if not skip_vision:
        from extraction.vision import VisionReader

        reader = VisionReader()
        done = {r.video_t for r in readings}
        todo = [t for t in candidate_times(changes, speech, info.duration, layout.get("periodic_read_s", 30), max_vision_calls) if t not in done]
        console.print(f"vision reads: {len(done)} cached, {len(todo)} to do (model {reader.model})")
        crops = session_dir / "panel_crops"
        with readings_path.open("a") as fh:
            for i, t in enumerate(todo):
                img = video.grab_frame(vpath, t, crops / f"{t:09.1f}.png", tuple(layout["position_panel"]), info)  # type: ignore[arg-type]
                r = reader.read_panel(img, t)
                readings.append(r)
                fh.write(r.model_dump_json() + "\n")
                fh.flush()
                if i % 50 == 0:
                    console.print(f"  {i}/{len(todo)}")

    # 5. Fuse
    readable = [r for r in readings if r.readable and r.position_qty is not None]
    if len(readable) >= 3:
        fills = fuse.readings_to_fills(readings, changes, speech)
    else:
        console.print("[yellow]panel unreadable in this stream -> speech-only fills (low confidence)[/]")
        fills = fuse.speech_to_fills(speech)

    # 6. Chart frames around every fill (context for Phase 2)
    frames_dir = session_dir / "frames"
    chart_roi = tuple(layout["chart"]) if layout.get("chart") else None
    for f in fills:
        for dt in (-30, -10, 0, 10):
            p = frames_dir / f"{f.video_t:08.1f}_{dt:+d}.png"
            if not p.exists():
                video.grab_frame(vpath, f.video_t + dt, p, chart_roi, info)  # type: ignore[arg-type]
            f.frame_paths.append(str(p))

    trades = fuse.fills_to_trades(fills, meta.session_id)

    # 7. Exchange-time alignment
    _align(meta, readings, trades, session_dir)

    (session_dir / "trades.json").write_text(json.dumps([t.model_dump(mode="json") for t in trades], indent=1))
    (session_dir / "report.md").write_text(render_report(meta, trades, len(readings), len(readable), len(changes), len(speech)))
    console.print(f"[green]trades: {len(trades)}[/] -> {session_dir / 'trades.json'}")
    return trades


def _align(meta: SessionMeta, readings: list[PanelReading], trades: list[Trade], session_dir: Path) -> None:
    if not (os.environ.get("DATABENTO_API_KEY") and meta.start_time and trades):
        console.print("[yellow]skipping exchange-time alignment (needs DATABENTO_API_KEY and stream start time)[/]")
        return
    root = next((market_data.root_symbol(t.instrument) for t in trades if t.instrument), None)
    if root is None:
        console.print("[yellow]instrument not identified; skipping alignment[/]")
        return
    obs = [(r.video_t, r.last_price) for r in readings if r.readable and r.last_price]
    obs += [(f.video_t, f.price) for t in trades for f in t.fills if f.price and f.source == "panel"]
    start = meta.start_time - timedelta(minutes=5)
    end = meta.start_time + timedelta(seconds=(meta.duration or 4 * 3600) + 300)
    bars_path = session_dir / f"bars_{root}_1s.csv.gz"
    if bars_path.exists():
        import pandas as pd
        bars = pd.read_csv(bars_path, index_col=0, parse_dates=True)
    else:
        bars = market_data.fetch_bars(root, start, end)
        bars.to_csv(bars_path)
    offset, cost = market_data.calibrate_offset(obs, meta.start_time, bars, tick=market_data.CONTRACTS[root]["tick"])  # type: ignore[arg-type]
    console.print(f"time offset {offset:+.0f}s, median miss {cost:.1f} ticks over {len(obs)} price observations")
    (session_dir / "alignment.json").write_text(json.dumps({"root": root, "offset_s": offset, "median_miss_ticks": cost, "n_obs": len(obs)}))
    if cost > 2.0:
        console.print("[red]alignment is poor -- wall-clock times not set; check readings[/]")
        return
    for t in trades:
        t.entry_time = market_data.to_wall_clock(meta.start_time, t.entry_video_t, offset)
        if t.exit_video_t is not None:
            t.exit_time = market_data.to_wall_clock(meta.start_time, t.exit_video_t, offset)


def render_report(meta: SessionMeta, trades: list[Trade], n_reads: int, n_readable: int, n_changes: int, n_speech: int) -> str:
    def hms(t: float | None) -> str:
        if t is None:
            return "open"
        t = int(t)
        return f"{t // 3600}:{t % 3600 // 60:02d}:{t % 60:02d}"

    lines = [
        f"# {meta.title}", "",
        f"- URL: {meta.url}",
        f"- Stream start (YouTube): {meta.start_time}",
        f"- Panel reads: {n_reads} ({n_readable} readable) | pixel changes: {n_changes} | speech events: {n_speech}",
        f"- Trades: {len(trades)} | low confidence (<0.6): {sum(t.confidence < 0.6 for t in trades)}", "",
        "Check every trade below against the video (click the timestamp link) before using it in Phase 2.", "",
        "| # | side | qty | entry @ | exit @ | avg in | avg out | pts | conf | link |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for t in trades:
        fmt = lambda x: "" if x is None else f"{x:.2f}"  # noqa: E731
        link = f"{meta.url}{'&' if '?' in meta.url else '?'}t={int(max(t.entry_video_t - 20, 0))}"
        lines.append(
            f"| {t.trade_idx} | {t.side} | {t.max_qty} | {hms(t.entry_video_t)} | {hms(t.exit_video_t)} | "
            f"{fmt(t.avg_entry)} | {fmt(t.avg_exit)} | {fmt(t.points)} | {t.confidence} | [watch]({link}) |"
        )
    return "\n".join(lines) + "\n"
