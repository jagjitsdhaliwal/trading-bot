"""Annotation agent: Claude reads each extracted trade -- chart screenshots
around the entry, what the trader said, the measured market features and the
outcome -- and writes structured notes on *why* the trade was taken.

These notes are evidence for a human and for the strategist step; they are
never executed. One call per trade, cached in data/research/annotations/.
"""

from __future__ import annotations

import base64
import json
import os
from pathlib import Path
from typing import Literal

import anthropic
from pydantic import BaseModel, Field

from scalper.features import FEATURE_DOCS

MODEL = os.environ.get("RESEARCH_MODEL", "claude-opus-5-6")
OUT = Path("data/research/annotations")

SYSTEM = """You are an experienced futures scalping coach reviewing a trader's \
recorded live trades in order to reverse-engineer their strategy into explicit, \
testable rules. Be concrete and evidence-based: cite what is visible on the chart, \
what the trader actually said, and the measured features. Distinguish clearly \
between what the trader SAID their reason was and what the data shows. If the \
evidence suggests this is not a real trade (a recap of an old trade, a \
misdetection, a sim/demo replay), say so via is_valid_trade=false."""


class TradeAnnotation(BaseModel):
    is_valid_trade: bool
    setup_name: str = Field(description="short snake_case label for the pattern, reused across trades, e.g. 'vwap_pullback_long', 'orb_failure_short'")
    setup_description: str = Field(description="1-2 sentences describing the pattern generally")
    entry_trigger: str = Field(description="the specific event that triggered entry (e.g. 'reclaim of VWAP on a 1m close', 'second test of overnight high rejected')")
    key_levels: list[str] = Field(description="levels that mattered, e.g. 'VWAP', 'overnight high', 'prior day close', 'round number 5000'")
    trend_context: Literal["with_trend", "counter_trend", "range", "unclear"]
    stop_logic: str = Field(description="where the stop was / would logically be, in ticks or relative to a level")
    target_logic: str = Field(description="how profit was taken: fixed ticks, level, trailing, scale-out")
    management: str = Field(description="adds, trims, moves to breakeven, time-based exit")
    stated_reasons: list[str] = Field(description="short verbatim quotes from the trader explaining the trade")
    rule_candidates: list[str] = Field(description="2-5 candidate rules written against the provided feature names where possible, e.g. 'dist_vwap_ticks between -2 and 4', 'ema_trend == 1'")
    mistakes_or_discretion: str = Field(description="anything that looks discretionary or like a deviation from their usual pattern")
    confidence: float = Field(description="0-1: how confident you are in this read")


def _img(path: str) -> dict:
    data = base64.standard_b64encode(Path(path).read_bytes()).decode()
    return {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": data}}


def annotate_trade(trade: dict, features: dict | None, client: anthropic.Anthropic | None = None) -> TradeAnnotation | None:
    out = OUT / f"{trade['session_id']}_{trade['trade_idx']}.json"
    if out.exists():
        return TradeAnnotation.model_validate_json(out.read_text())
    client = client or anthropic.Anthropic()

    frames = [p for f in trade["fills"][:1] for p in f.get("frame_paths", []) if Path(p).exists()]
    feat_lines = "\n".join(
        f"- {k} = {v:.3f}  ({FEATURE_DOCS.get(k, '')})" for k, v in (features or {}).items()
        if isinstance(v, (int, float)) and v == v
    )
    fills = "\n".join(f"- t={f['video_t']:.0f}s qty {f['qty_delta']:+d} @ {f['price']}" for f in trade["fills"])
    text = f"""Trade {trade['trade_idx']} from stream {trade['session_id']}
Instrument: {trade.get('instrument')}  Side: {trade['side']}  Max contracts: {trade['max_qty']}
Avg entry {trade.get('avg_entry')}  Avg exit {trade.get('avg_exit')}  Result: {trade.get('points')} points
Fills:
{fills}

Market features at the moment of entry (computed from exchange data):
{feat_lines or '(not available)'}

What the trader said around this trade:
\"\"\"{trade.get('transcript_excerpt', '')[:6000]}\"\"\"

The images are the trader's chart 30s before entry, 10s before, at entry, and 10s after (in that order, where available).
Annotate this trade."""

    content = [_img(p) for p in frames[:4]] + [{"type": "text", "text": text}]
    resp = client.messages.parse(
        model=MODEL,
        max_tokens=8000,
        system=SYSTEM,
        output_config={"effort": "medium"},
        messages=[{"role": "user", "content": content}],
        output_format=TradeAnnotation,
    )
    if resp.stop_reason != "end_turn" or resp.parsed_output is None:
        return None
    ann = resp.parsed_output
    OUT.mkdir(parents=True, exist_ok=True)
    out.write_text(ann.model_dump_json(indent=1))
    return ann


def load_all() -> dict[tuple[str, int], TradeAnnotation]:
    res = {}
    for p in OUT.glob("*.json"):
        sid, idx = p.stem.rsplit("_", 1)
        res[(sid, int(idx))] = TradeAnnotation.model_validate_json(p.read_text())
    return res


def trade_lookup(streams_dir: Path) -> dict[tuple[str, int], dict]:
    res = {}
    for tf in streams_dir.glob("*/trades.json"):
        for t in json.loads(tf.read_text()):
            res[(t["session_id"], t["trade_idx"])] = t
    return res
