"""Data models for the stream -> trade extraction pipeline.

Times inside a stream are always `video_t` = seconds from the start of the
video file. Converting to wall-clock time needs the stream's start time
(from YouTube metadata) plus a calibrated offset (see market_data.py), so we
keep the two separate rather than guessing a wall-clock time early.
"""

from __future__ import annotations

from datetime import datetime
from enum import Enum

from pydantic import BaseModel, Field


class Word(BaseModel):
    text: str
    start: float
    end: float


class TranscriptSegment(BaseModel):
    start: float
    end: float
    text: str
    words: list[Word] = Field(default_factory=list)


class SpeechAction(str, Enum):
    ENTER_LONG = "ENTER_LONG"
    ENTER_SHORT = "ENTER_SHORT"
    ADD = "ADD"
    TRIM = "TRIM"
    EXIT = "EXIT"
    STOPPED = "STOPPED"
    ENTER = "ENTER"  # entry, direction not stated


class SpeechEvent(BaseModel):
    video_t: float
    action: SpeechAction
    phrase: str          # the exact phrase that matched
    context: str         # surrounding transcript text, for annotation later
    price: float | None = None  # a spoken price, if any ("long at 5012")


class PanelReading(BaseModel):
    """What the broker's position/P&L panel showed at one instant, read by
    the vision model from a cropped screenshot."""

    video_t: float
    readable: bool = Field(description="False if the panel is hidden/blurred/off-screen")
    instrument: str | None = Field(default=None, description="e.g. 'MESH7', 'NQ 03-27'")
    position_qty: int | None = Field(
        default=None, description="Signed net position: +long, -short, 0 flat"
    )
    avg_price: float | None = None
    realized_pnl: float | None = None
    unrealized_pnl: float | None = None
    last_price: float | None = Field(default=None, description="Last traded price if visible")
    notes: str = ""


class Fill(BaseModel):
    """One change in net position, i.e. one execution as seen on screen."""

    video_t: float
    instrument: str | None
    qty_delta: int          # +buy / -sell
    position_after: int
    price: float | None     # best estimate of the fill price
    source: str             # 'panel' or 'speech'
    confidence: float       # 0..1
    speech: list[SpeechEvent] = Field(default_factory=list)
    frame_paths: list[str] = Field(default_factory=list)


class Trade(BaseModel):
    """Round trip: flat -> position -> flat. Scaling in/out stays inside one
    Trade as multiple fills."""

    session_id: str
    trade_idx: int
    instrument: str | None
    side: str               # 'LONG' / 'SHORT'
    entry_video_t: float
    exit_video_t: float | None
    entry_time: datetime | None = None   # wall-clock, after calibration
    exit_time: datetime | None = None
    max_qty: int
    avg_entry: float | None
    avg_exit: float | None
    points: float | None    # per-contract P&L in index points
    fills: list[Fill]
    confidence: float
    transcript_excerpt: str = ""


class SessionMeta(BaseModel):
    session_id: str          # youtube video id
    url: str
    title: str = ""
    channel: str = ""
    start_time: datetime | None = None   # stream start (UTC) per YouTube metadata
    duration: float | None = None
    video_path: str | None = None
    layout: str = "default"
