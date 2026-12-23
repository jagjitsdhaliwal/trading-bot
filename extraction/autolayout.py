"""Find the broker position panel, the position-quantity cell and the main
chart on screen automatically, instead of hand-editing a layout file.

Claude looks at three frames from different points in the stream (so a
popup in one frame doesn't mislead it) and returns pixel boxes. These are
converted to fractions, written to extraction/layouts/<name>.json, and a
check image with the boxes drawn is saved so you can look at it if results
seem off.
"""

from __future__ import annotations

import base64
import json
import math
import re
from pathlib import Path

import anthropic
from pydantic import BaseModel, Field

from extraction import video
from extraction.vision import DEFAULT_MODEL

LAYOUT_DIR = Path(__file__).parent / "layouts"

# Claude 4.7+ vision limits (high-resolution tier).
MAX_EDGE, MAX_TOKENS = 2576, 4784

PROMPT = """These are {n} full-screen frames ({w}x{h} pixels) from a recorded live \
futures day-trading stream, taken at different times.

Locate, as pixel boxes in these images (origin top-left; x0,y0 = top-left corner, \
x1,y1 = bottom-right corner):
1. position_panel: the broker/platform widget that shows the trader's CURRENT open \
position for the traded contract -- net quantity / position, average price, and usually \
open/unrealized P&L (e.g. a positions grid, account panel, or the position readout on a \
DOM/ladder). Include the whole row/area with those values, but not unrelated widgets.
2. position_cell: just the net position quantity number inside that panel (tight box). \
If the quantity has no fixed cell, give the smallest box that contains it.
3. chart: the main price chart the trader executes from (the largest candlestick/bar chart).

Use the same layout across frames (it is the same screen setup). If no position panel \
is visible in any frame, set panel_found=false and still return the chart."""


class Box(BaseModel):
    x0: int
    y0: int
    x1: int
    y1: int


class LayoutBoxes(BaseModel):
    panel_found: bool
    platform: str = Field(description="trading platform if recognisable, e.g. 'NinjaTrader', 'Tradovate', 'Sierra Chart', or 'unknown'")
    position_panel: Box | None = None
    position_cell: Box | None = None
    chart: Box
    notes: str = ""


def resized_size(width: int, height: int, max_edge: int = MAX_EDGE, max_tokens: int = MAX_TOKENS) -> tuple[int, int]:
    """Size Claude processes an image at (see Anthropic vision-coordinates docs)."""
    def fits(w: int, h: int) -> bool:
        return (math.ceil(w / 28) * 28 <= max_edge and math.ceil(h / 28) * 28 <= max_edge
                and math.ceil(w / 28) * math.ceil(h / 28) <= max_tokens)
    if fits(width, height):
        return width, height
    if height > width:
        h, w = resized_size(height, width, max_edge, max_tokens)
        return w, h
    aspect = width / height
    lo, hi = 1, width
    while lo + 1 < hi:
        mid = (lo + hi) // 2
        if fits(mid, max(round(mid / aspect), 1)):
            lo = mid
        else:
            hi = mid
    return lo, max(round(lo / aspect), 1)


def _to_frac(b: Box, w: int, h: int, pad: float = 0.0) -> list[float]:
    x0, x1 = sorted((max(0, min(b.x0, w)), max(0, min(b.x1, w))))
    y0, y1 = sorted((max(0, min(b.y0, h)), max(0, min(b.y1, h))))
    px, py = (x1 - x0) * pad, (y1 - y0) * pad
    x0, y0 = max(0.0, x0 - px), max(0.0, y0 - py)
    x1, y1 = min(float(w), x1 + px), min(float(h), y1 + py)
    return [round(x0 / w, 4), round(y0 / h, 4), round(max(x1 - x0, 2) / w, 4), round(max(y1 - y0, 2) / h, 4)]


def slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_")[:40] or "auto"


def detect(video_path: str | Path, work_dir: Path, name: str, client: anthropic.Anthropic | None = None) -> tuple[dict, LayoutBoxes]:
    info = video.probe(video_path)
    rw, rh = resized_size(info.width, info.height)
    work_dir.mkdir(parents=True, exist_ok=True)
    times = [info.duration * f for f in (0.2, 0.5, 0.8)]
    blocks = []
    for t in times:
        p = work_dir / f"autolayout_{int(t)}.png"
        video.grab_frame(video_path, t, p)
        if (rw, rh) != (info.width, info.height):
            import subprocess
            subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", str(p), "-vf", f"scale={rw}:{rh}", str(p)], check=True)
        blocks.append({"type": "image", "source": {"type": "base64", "media_type": "image/png",
                                                   "data": base64.standard_b64encode(p.read_bytes()).decode()}})
    client = client or anthropic.Anthropic()
    resp = client.messages.parse(
        model=DEFAULT_MODEL, max_tokens=4000, output_config={"effort": "medium"},
        messages=[{"role": "user", "content": [*blocks, {"type": "text", "text": PROMPT.format(n=len(times), w=rw, h=rh)}]}],
        output_format=LayoutBoxes,
    )
    if resp.stop_reason != "end_turn" or resp.parsed_output is None:
        raise RuntimeError(f"layout detection failed ({resp.stop_reason})")
    boxes = resp.parsed_output

    base = json.loads((LAYOUT_DIR / "default.json").read_text())
    layout = {k: v for k, v in base.items() if not isinstance(v, list)}
    layout["_comment"] = f"Auto-detected ({boxes.platform}). {boxes.notes}".strip()
    layout["chart"] = _to_frac(boxes.chart, rw, rh)
    if boxes.panel_found and boxes.position_panel:
        layout["position_panel"] = _to_frac(boxes.position_panel, rw, rh, pad=0.05)
        cell = boxes.position_cell or boxes.position_panel
        layout["position_cell"] = _to_frac(cell, rw, rh, pad=0.15)
    else:
        layout["position_panel"] = base["position_panel"]
        layout["position_cell"] = base["position_cell"]
        layout["panel_found"] = False
    (LAYOUT_DIR / f"{name}.json").write_text(json.dumps(layout, indent=2))
    video.draw_layout(video_path, times[1], layout, work_dir / "layout_check.png")
    return layout, boxes
