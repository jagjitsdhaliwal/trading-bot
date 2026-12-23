"""ffmpeg-based video helpers: probing, frame grabs, and cheap pixel-change
detection on a screen region (e.g. the broker's position cell).

Change detection is the cheap first pass that tells us *when* to spend a
vision-model call. It's pure numpy on downscaled grayscale crops streamed out
of ffmpeg, so a 3-hour stream scans in a few minutes on a laptop.
"""

from __future__ import annotations

import json
import subprocess
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from pathlib import Path

import numpy as np

Roi = tuple[float, float, float, float]  # x, y, w, h as fractions of the frame


@dataclass
class VideoInfo:
    width: int
    height: int
    duration: float
    fps: float


def probe(path: str | Path) -> VideoInfo:
    out = subprocess.run(
        [
            "ffprobe", "-v", "error", "-select_streams", "v:0",
            "-show_entries", "stream=width,height,r_frame_rate:format=duration",
            "-of", "json", str(path),
        ],
        check=True, capture_output=True, text=True,
    ).stdout
    data = json.loads(out)
    s = data["streams"][0]
    num, den = s["r_frame_rate"].split("/")
    return VideoInfo(
        width=int(s["width"]),
        height=int(s["height"]),
        duration=float(data.get("format", {}).get("duration", 0.0)),
        fps=float(num) / float(den or 1),
    )


def roi_pixels(info: VideoInfo, roi: Roi) -> tuple[int, int, int, int]:
    x, y, w, h = roi
    px, py = int(x * info.width), int(y * info.height)
    pw = max(2, int(w * info.width)) // 2 * 2
    ph = max(2, int(h * info.height)) // 2 * 2
    return px, py, min(pw, info.width - px), min(ph, info.height - py)


def grab_frame(
    video: str | Path, t: float, out_path: str | Path, roi: Roi | None = None,
    info: VideoInfo | None = None,
) -> Path:
    """Save one frame at time t (optionally cropped to roi) as PNG."""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    vf = []
    if roi is not None:
        info = info or probe(video)
        x, y, w, h = roi_pixels(info, roi)
        vf = ["-vf", f"crop={w}:{h}:{x}:{y}"]
    subprocess.run(
        ["ffmpeg", "-y", "-v", "error", "-ss", f"{max(t, 0):.3f}", "-i", str(video),
         "-frames:v", "1", *vf, str(out_path)],
        check=True,
    )
    return out_path


def draw_layout(video: str | Path, t: float, layout: dict, out_path: str | Path) -> Path:
    """Save a full frame with every ROI in the layout outlined, so you can
    check/adjust the layout file by eye."""
    info = probe(video)
    colors = ["red", "lime", "yellow", "cyan", "magenta"]
    boxes = []
    for i, (name, roi) in enumerate((k, v) for k, v in layout.items() if isinstance(v, list)):
        x, y, w, h = roi_pixels(info, tuple(roi))
        boxes.append(f"drawbox=x={x}:y={y}:w={w}:h={h}:color={colors[i % len(colors)]}:t=4")
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        ["ffmpeg", "-y", "-v", "error", "-ss", f"{t:.3f}", "-i", str(video),
         "-frames:v", "1", "-vf", ",".join(boxes) or "null", str(out_path)],
        check=True,
    )
    return out_path


def iter_roi_frames(
    video: str | Path, roi: Roi, fps: float = 1.0, max_width: int = 320
) -> Iterator[tuple[float, np.ndarray]]:
    """Stream (t, gray_crop) at `fps` samples/second from the region."""
    info = probe(video)
    x, y, w, h = roi_pixels(info, roi)
    scale = min(1.0, max_width / w)
    ow, oh = max(2, int(w * scale)) // 2 * 2, max(2, int(h * scale)) // 2 * 2
    proc = subprocess.Popen(
        ["ffmpeg", "-v", "error", "-i", str(video), "-vf",
         f"fps={fps},crop={w}:{h}:{x}:{y},scale={ow}:{oh}",
         "-f", "rawvideo", "-pix_fmt", "gray", "-"],
        stdout=subprocess.PIPE,
    )
    assert proc.stdout is not None
    frame_bytes = ow * oh
    i = 0
    try:
        while True:
            buf = proc.stdout.read(frame_bytes)
            if len(buf) < frame_bytes:
                break
            yield i / fps, np.frombuffer(buf, dtype=np.uint8).reshape(oh, ow)
            i += 1
    finally:
        proc.stdout.close()
        proc.wait()


def _blur3(img: np.ndarray) -> np.ndarray:
    """3x3 box blur -- knocks down per-pixel compression noise before diffing."""
    p = np.pad(img.astype(np.int16), 1, mode="edge")
    h, w = img.shape
    return sum(p[dy:dy + h, dx:dx + w] for dy in range(3) for dx in range(3)) // 9


def detect_changes(
    frames: Iterable[tuple[float, np.ndarray]],
    threshold: float = 3.0,
    min_gap_s: float = 1.0,
    pixel_delta: int = 40,
) -> list[float]:
    """Return times where the region's content changed meaningfully.

    Metric: percentage of pixels whose brightness moved by more than
    `pixel_delta` (0-255). A digit flipping changes a few percent of pixels
    a lot; video-compression noise changes many pixels a little, so this is
    far more robust than mean difference. `threshold` is that percentage.

    Each frame is compared to the last *settled* reference frame (not just
    the previous one) so a change is reported once, not once per frame.
    """
    changes: list[float] = []
    ref: np.ndarray | None = None
    for t, frame in frames:
        f = _blur3(frame)
        if ref is None:
            ref = f
            continue
        pct = float((np.abs(f - ref) > pixel_delta).mean() * 100)
        if pct >= threshold:
            if not changes or t - changes[-1] >= min_gap_s:
                changes.append(t)
            ref = f
    return changes
