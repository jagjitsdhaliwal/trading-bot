"""Phase 1 CLI: recorded live-trading streams -> structured trade log.

  # 1. list stream URLs (one per line, optional layout name after the URL)
  #    in streams.txt, then download them
  uv run python extract_streams.py download streams.txt

  # 2. check the screen layout once per trader: writes a PNG with the
  #    position panel / position cell / chart boxes drawn on a frame
  uv run python extract_streams.py calibrate <video_id> --at 1800

  # 3. run the pipeline (transcribe, detect, read, fuse, align)
  uv run python extract_streams.py run              # all downloaded streams
  uv run python extract_streams.py run <video_id>   # one stream

  # 4. combine every stream's trades into data/extraction/all_trades.csv
  uv run python extract_streams.py export
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from dotenv import load_dotenv

from extraction import ingest
from extraction.pipeline import console, load_layout, process_session

STREAMS = ingest.STREAMS_DIR


def cmd_download(args: argparse.Namespace) -> None:
    if not Path(args.urls).exists():
        console.print(f"[red]{args.urls} not found.[/] Create it with one YouTube URL per line "
                      "(see streams.example.txt), e.g.:  cp streams.example.txt streams.txt")
        sys.exit(1)
    for line in ingest.read_url_list(args.urls):
        url, layout = ingest.parse_line(line)
        try:
            meta = ingest.download(url, layout)
            console.print(f"[green]ok[/] {meta.session_id}  {meta.title[:70]}  start={meta.start_time}")
        except Exception as e:  # noqa: BLE001
            console.print(f"[red]failed[/] {url}: {e}")


def cmd_calibrate(args: argparse.Namespace) -> None:
    from extraction import video

    meta = ingest.load_meta(STREAMS / args.session)
    layout_name = args.layout or meta.layout
    out = video.draw_layout(meta.video_path, args.at, load_layout(layout_name), STREAMS / args.session / f"layout_check_{int(args.at)}.png")
    console.print(f"Layout '{layout_name}' drawn on frame at {args.at}s -> {out}")
    console.print("red=position_panel, green=position_cell, yellow=chart. Edit extraction/layouts/<name>.json until the boxes fit.")
    if args.layout and args.layout != meta.layout:
        meta.layout = args.layout
        (STREAMS / args.session / "meta.json").write_text(meta.model_dump_json(indent=2))
        console.print(f"Session now uses layout '{args.layout}'.")


def cmd_run(args: argparse.Namespace) -> None:
    sessions = [STREAMS / s for s in args.sessions] if args.sessions else sorted(p for p in STREAMS.iterdir() if (p / "meta.json").exists())
    for s in sessions:
        try:
            process_session(s, whisper_model=args.whisper_model, max_vision_calls=args.max_vision_calls, skip_vision=args.skip_vision)
        except Exception as e:  # noqa: BLE001
            console.print_exception()
            console.print(f"[red]session {s.name} failed: {e}[/]")


def cmd_export(args: argparse.Namespace) -> None:
    import pandas as pd

    rows = []
    for tf in sorted(STREAMS.glob("*/trades.json")):
        for t in json.loads(tf.read_text()):
            t.pop("fills", None)
            rows.append(t)
    out = Path("data/extraction/all_trades.csv")
    out.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out, index=False)
    console.print(f"{len(rows)} trades from {len({r['session_id'] for r in rows})} streams -> {out}")


def main(argv: list[str] | None = None) -> None:
    load_dotenv()
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)

    d = sub.add_parser("download", help="download streams listed in a file")
    d.add_argument("urls")
    d.set_defaults(fn=cmd_download)

    c = sub.add_parser("calibrate", help="draw layout boxes on a frame to check them")
    c.add_argument("session")
    c.add_argument("--at", type=float, default=600.0, help="video time in seconds")
    c.add_argument("--layout", help="layout name to use (and assign to this session)")
    c.set_defaults(fn=cmd_calibrate)

    r = sub.add_parser("run", help="run the extraction pipeline")
    r.add_argument("sessions", nargs="*")
    r.add_argument("--whisper-model", default="large-v3", help="use 'medium' or 'small' on CPU")
    r.add_argument("--max-vision-calls", type=int, default=1500, help="cap on panel reads per stream")
    r.add_argument("--skip-vision", action="store_true", help="transcript + speech + pixel changes only")
    r.set_defaults(fn=cmd_run)

    e = sub.add_parser("export", help="combine all trades into one CSV")
    e.set_defaults(fn=cmd_export)

    args = p.parse_args(argv)
    args.fn(args)


if __name__ == "__main__":
    sys.exit(main())
