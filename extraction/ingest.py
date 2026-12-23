"""Download recorded live streams (YouTube VODs) with yt-dlp.

Each stream lands in data/streams/<video_id>/ with video.mp4 + meta.json.
Re-running skips anything already downloaded. Keep these files private:
downloading is for personal research only, per YouTube's terms.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

from extraction.models import SessionMeta

STREAMS_DIR = Path("data/streams")


def read_url_list(path: str | Path) -> list[str]:
    """One URL per line; blank lines and # comments ignored. An optional
    second column sets the layout: `https://youtu.be/abc  mytrader`."""
    return [
        ln.strip() for ln in Path(path).read_text().splitlines()
        if ln.strip() and not ln.strip().startswith("#")
    ]


def parse_line(line: str) -> tuple[str, str]:
    parts = line.split()
    return parts[0], (parts[1] if len(parts) > 1 else "default")


def _check_js_runtime() -> None:
    """YouTube requires solving a JS challenge; without a runtime yt-dlp gets
    throttled/limited formats. deno is yt-dlp's recommended runtime."""
    import shutil

    if not any(shutil.which(r) for r in ("deno", "node", "bun", "qjs")):
        print(
            "WARNING: no JavaScript runtime found -- YouTube downloads will be slow or "
            "low-quality. Install deno:  brew install deno   (macOS)"
        )


def download(url: str, layout: str = "default", root: Path = STREAMS_DIR, max_height: int = 1080) -> SessionMeta:
    import yt_dlp

    _check_js_runtime()
    with yt_dlp.YoutubeDL({"quiet": True, "skip_download": True}) as ydl:
        info = ydl.extract_info(url, download=False)
    vid = info["id"]
    out_dir = root / vid
    out_dir.mkdir(parents=True, exist_ok=True)
    video_path = out_dir / "video.mp4"
    meta_path = out_dir / "meta.json"

    if not video_path.exists():
        opts = {
            # Screen text must stay legible for OCR/vision -> prefer 1080p.
            "format": f"bv*[height<={max_height}][ext=mp4]+ba[ext=m4a]/b[height<={max_height}]/b",
            "merge_output_format": "mp4",
            "outtmpl": str(out_dir / "video.%(ext)s"),
            # Show the progress bar: multi-hour 1080p streams are 1-4 GB each.
            "quiet": False,
            "noprogress": False,
        }
        with yt_dlp.YoutubeDL(opts) as ydl:
            ydl.download([url])

    # release_timestamp = when a live stream actually started; timestamp = upload.
    ts = info.get("release_timestamp") or info.get("timestamp")
    meta = SessionMeta(
        session_id=vid,
        url=url,
        title=info.get("title", ""),
        channel=info.get("channel") or info.get("uploader", ""),
        start_time=datetime.fromtimestamp(ts, tz=timezone.utc) if ts else None,
        duration=info.get("duration"),
        video_path=str(video_path),
        layout=layout,
    )
    meta_path.write_text(meta.model_dump_json(indent=2))
    return meta


def load_meta(session_dir: Path) -> SessionMeta:
    return SessionMeta.model_validate(json.loads((session_dir / "meta.json").read_text()))
