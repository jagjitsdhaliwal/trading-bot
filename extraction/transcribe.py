"""Speech-to-text with word timestamps using faster-whisper (runs locally;
a GPU makes it ~10x faster but CPU works -- use model 'small' or 'medium'
on CPU, 'large-v3' on GPU)."""

from __future__ import annotations

import json
from pathlib import Path

from extraction.models import TranscriptSegment, Word

# Biases the recogniser toward futures jargon it otherwise mangles
# ("MNQ" -> "M and Q", "VWAP" -> "the WAP").
TRADING_VOCAB = (
    "Futures day trading live stream. ES, MES, NQ, MNQ, RTY, CL, VWAP, EMA, "
    "point of control, POC, value area, ticks, handles, runner, scalp, long, short, "
    "flat, stopped out, filled, bid, offer, DOM, tape, liquidity, premarket high, "
    "overnight low, opening range."
)


def transcribe(video_path: str | Path, out_path: str | Path, model_size: str = "large-v3") -> list[TranscriptSegment]:
    out_path = Path(out_path)
    if out_path.exists():
        return load(out_path)

    from faster_whisper import WhisperModel

    model = WhisperModel(model_size, device="auto", compute_type="auto")
    segments, _ = model.transcribe(
        str(video_path),
        language="en",
        word_timestamps=True,
        vad_filter=True,
        initial_prompt=TRADING_VOCAB,
    )
    result = [
        TranscriptSegment(
            start=s.start, end=s.end, text=s.text.strip(),
            words=[Word(text=w.word.strip(), start=w.start, end=w.end) for w in (s.words or [])],
        )
        for s in segments
    ]
    out_path.write_text(json.dumps([s.model_dump() for s in result]))
    return result


def load(path: str | Path) -> list[TranscriptSegment]:
    return [TranscriptSegment.model_validate(s) for s in json.loads(Path(path).read_text())]


def to_text(segments: list[TranscriptSegment]) -> str:
    """Human-readable transcript with [hh:mm:ss] stamps."""
    def ts(t: float) -> str:
        t = int(t)
        return f"{t // 3600:02d}:{t % 3600 // 60:02d}:{t % 60:02d}"
    return "\n".join(f"[{ts(s.start)}] {s.text}" for s in segments)
