"""Read trading-platform screenshots with Claude vision -> structured data.

Two uses:
  * read_panel(): turn a crop of the broker position/P&L widget into a
    PanelReading (net position, avg price, ...). This is the backbone of fill
    detection, so it runs many times per stream -- keep the crop tight.
  * describe_chart(): richer read of the full chart at a fill, used later by
    the Phase-2 annotation agent (visible indicators, levels, timeframe).

Credentials: `ant auth login` (or set ANTHROPIC_API_KEY).
Model is configurable via EXTRACTION_MODEL; default is Claude Opus 5.6.
"""

from __future__ import annotations

import base64
import os
from pathlib import Path

import anthropic
from pydantic import BaseModel, Field

from extraction.models import PanelReading

DEFAULT_MODEL = os.environ.get("EXTRACTION_MODEL", "claude-opus-5-6")

PANEL_PROMPT = """This is a cropped screenshot of a futures trading platform's \
position / account panel, taken from a recorded live-trading stream.

Report exactly what the panel shows right now:
- instrument: the contract symbol as displayed (e.g. "MESH7", "NQ 03-27"), or null.
- position_qty: SIGNED net position. Long = positive, short = negative, flat = 0. \
Platforms show shorts as "-2", "2 S", "Short 2", or red quantities -- normalise to a signed int. \
If the panel clearly shows no open position, use 0.
- avg_price: average entry price of the open position, or null.
- realized_pnl / unrealized_pnl: as numbers (dollars), or null.
- last_price: last traded price if visible, else null.
- readable: false if the panel is hidden, covered, blurred, or not a position panel at all; \
in that case leave the other fields null.

Do not guess values you cannot read. Put any ambiguity in notes."""


class _PanelOut(BaseModel):
    readable: bool
    instrument: str | None = None
    position_qty: int | None = None
    avg_price: float | None = None
    realized_pnl: float | None = None
    unrealized_pnl: float | None = None
    last_price: float | None = None
    notes: str = ""


class ChartRead(BaseModel):
    readable: bool
    instrument: str | None = None
    timeframe: str | None = Field(default=None, description="Chart bar interval, e.g. '1m', '2000 tick'")
    last_price: float | None = None
    indicators_visible: list[str] = Field(default_factory=list, description="e.g. 'VWAP', '9 EMA', 'volume profile'")
    marked_levels: list[float] = Field(default_factory=list, description="Horizontal lines/levels drawn on chart")
    price_action: str = Field(default="", description="1-3 sentences: what price just did into this moment")
    notes: str = ""


CHART_PROMPT = """This is a screenshot of a futures day-trader's chart at the moment \
they executed a trade during a live stream. Describe only what is visible: instrument, \
chart timeframe, last price, which indicators are plotted, any horizontal levels the trader \
has drawn (as prices, read from the price axis), and in 1-3 sentences what price action \
led into this moment (e.g. 'pulled back to VWAP after a push to new highs, two small \
rejection wicks'). Do not speculate about the trader's reasons."""


def _image_block(path: str | Path) -> dict:
    data = base64.standard_b64encode(Path(path).read_bytes()).decode()
    return {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": data}}


class VisionReader:
    def __init__(self, client: anthropic.Anthropic | None = None, model: str = DEFAULT_MODEL):
        self.client = client or anthropic.Anthropic()
        self.model = model
        self.calls = 0

    def _parse(self, prompt: str, image: str | Path, schema: type[BaseModel]) -> BaseModel | None:
        self.calls += 1
        resp = self.client.messages.parse(
            model=self.model,
            max_tokens=2000,
            output_config={"effort": "low"},
            messages=[{"role": "user", "content": [_image_block(image), {"type": "text", "text": prompt}]}],
            output_format=schema,
        )
        if resp.stop_reason != "end_turn" or resp.parsed_output is None:
            return None
        return resp.parsed_output

    def read_panel(self, image: str | Path, video_t: float) -> PanelReading:
        try:
            out = self._parse(PANEL_PROMPT, image, _PanelOut)
        except Exception as e:  # noqa: BLE001 -- one bad frame must not kill a stream
            return PanelReading(video_t=video_t, readable=False, notes=f"error: {e}")
        if out is None:
            return PanelReading(video_t=video_t, readable=False, notes="no parse")
        return PanelReading(video_t=video_t, **out.model_dump())

    def describe_chart(self, image: str | Path) -> ChartRead | None:
        try:
            return self._parse(CHART_PROMPT, image, ChartRead)  # type: ignore[return-value]
        except Exception:  # noqa: BLE001
            return None
