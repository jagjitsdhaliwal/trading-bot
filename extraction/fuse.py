"""Fuse panel readings + pixel-change times + speech into fills, then pair
fills into round-trip trades.

Signal hierarchy (most to least trusted):
  1. Panel readings: net position actually changed on the broker widget.
  2. Pixel change in the position cell: pins down *when* between two readings.
  3. Speech: corroborates and adds the trader's stated reasoning; used alone
     only when the panel is never readable (low confidence, flagged).
"""

from __future__ import annotations

from extraction.models import Fill, PanelReading, SpeechAction, SpeechEvent, Trade

ENTRY_ACTIONS = {SpeechAction.ENTER_LONG, SpeechAction.ENTER_SHORT, SpeechAction.ENTER, SpeechAction.ADD}
EXIT_ACTIONS = {SpeechAction.EXIT, SpeechAction.STOPPED, SpeechAction.TRIM}


def _speech_near(speech: list[SpeechEvent], t: float, before: float = 15.0, after: float = 10.0) -> list[SpeechEvent]:
    return [s for s in speech if t - before <= s.video_t <= t + after]


def _speech_agrees(events: list[SpeechEvent], qty_delta: int, pos_before: int) -> bool:
    opening = pos_before == 0 or (pos_before > 0) == (qty_delta > 0)
    for e in events:
        if opening and e.action in ENTRY_ACTIONS:
            if e.action == SpeechAction.ENTER_LONG and qty_delta < 0:
                continue
            if e.action == SpeechAction.ENTER_SHORT and qty_delta > 0:
                continue
            return True
        if not opening and e.action in EXIT_ACTIONS:
            return True
    return False


def readings_to_fills(
    readings: list[PanelReading],
    change_times: list[float],
    speech: list[SpeechEvent],
) -> list[Fill]:
    rs = sorted(
        (r for r in readings if r.readable and r.position_qty is not None), key=lambda r: r.video_t
    )
    fills: list[Fill] = []
    for a, b in zip(rs, rs[1:]):
        assert a.position_qty is not None and b.position_qty is not None
        if a.position_qty == b.position_qty:
            # Same qty but avg price changed => a full exit + re-entry happened between reads.
            if a.position_qty != 0 and a.avg_price and b.avg_price and abs(a.avg_price - b.avg_price) > 1e-9:
                t = _locate(a.video_t, b.video_t, change_times, speech)
                fills += [
                    _fill(t, a, -a.position_qty, 0, b.last_price, speech, change_times, a.position_qty),
                    _fill(t, b, b.position_qty, b.position_qty, b.avg_price, speech, change_times, 0),
                ]
            continue
        t = _locate(a.video_t, b.video_t, change_times, speech)
        before, after = a.position_qty, b.position_qty
        # Reversal through zero -> split into close + open.
        if before != 0 and after != 0 and (before > 0) != (after > 0):
            fills.append(_fill(t, a, -before, 0, _exit_price(a, b, speech, t), speech, change_times, before))
            fills.append(_fill(t, b, after, after, b.avg_price, speech, change_times, 0))
            continue
        delta = after - before
        increasing = abs(after) > abs(before)
        if increasing:
            price = _entry_price(a, b)
        else:
            price = _exit_price(a, b, speech, t)
        fills.append(_fill(t, b, delta, after, price, speech, change_times, before))
    return fills


def _locate(t0: float, t1: float, change_times: list[float], speech: list[SpeechEvent]) -> float:
    inside = [c for c in change_times if t0 < c <= t1]
    if inside:
        return inside[0]
    sp = [s.video_t for s in speech if t0 < s.video_t <= t1]
    return sp[0] if sp else t1


def _entry_price(a: PanelReading, b: PanelReading) -> float | None:
    """Back out the fill price from the change in average price:
    new_avg*new_qty = old_avg*old_qty + price*added."""
    assert a.position_qty is not None and b.position_qty is not None
    if b.avg_price is None:
        return b.last_price
    if a.position_qty == 0 or a.avg_price is None:
        return b.avg_price
    added = abs(b.position_qty) - abs(a.position_qty)
    if added <= 0:
        return b.avg_price
    return (b.avg_price * abs(b.position_qty) - a.avg_price * abs(a.position_qty)) / added


def _exit_price(a: PanelReading, b: PanelReading, speech: list[SpeechEvent], t: float) -> float | None:
    for s in _speech_near(speech, t, 5, 10):
        if s.price is not None and s.action in EXIT_ACTIONS:
            return s.price
    return b.last_price or a.last_price


def _fill(
    t: float, r: PanelReading, delta: int, pos_after: int, price: float | None,
    speech: list[SpeechEvent], change_times: list[float], pos_before: int,
) -> Fill:
    near = _speech_near(speech, t)
    conf = 0.6
    if any(abs(c - t) < 3 for c in change_times):
        conf += 0.2
    if _speech_agrees(near, delta, pos_before):
        conf += 0.2
    return Fill(
        video_t=t, instrument=r.instrument, qty_delta=delta, position_after=pos_after,
        price=price, source="panel", confidence=round(min(conf, 1.0), 2), speech=near,
    )


def speech_to_fills(speech: list[SpeechEvent]) -> list[Fill]:
    """Fallback when the panel is never readable: reconstruct a 1-lot
    position from narration alone. Low confidence by construction."""
    fills: list[Fill] = []
    pos = 0
    for e in sorted(speech, key=lambda s: s.video_t):
        delta = 0
        if e.action == SpeechAction.ENTER_LONG and pos <= 0:
            delta = 1 - pos
        elif e.action == SpeechAction.ENTER_SHORT and pos >= 0:
            delta = -1 - pos
        elif e.action == SpeechAction.ADD and pos != 0:
            delta = 1 if pos > 0 else -1
        elif e.action == SpeechAction.TRIM and abs(pos) > 1:
            delta = -1 if pos > 0 else 1
        elif e.action in (SpeechAction.EXIT, SpeechAction.STOPPED) and pos != 0:
            delta = -pos
        if delta == 0:
            continue
        pos += delta
        fills.append(Fill(
            video_t=e.video_t, instrument=None, qty_delta=delta, position_after=pos,
            price=e.price, source="speech", confidence=0.3, speech=[e],
        ))
    return fills


def fills_to_trades(fills: list[Fill], session_id: str) -> list[Trade]:
    trades: list[Trade] = []
    cur: list[Fill] = []
    pos = 0
    for f in sorted(fills, key=lambda f: f.video_t):
        if pos == 0 and f.qty_delta == 0:
            continue
        cur.append(f)
        pos += f.qty_delta
        if pos == 0:
            trades.append(_make_trade(cur, session_id, len(trades)))
            cur = []
    if cur:  # still open at end of stream / data gap
        trades.append(_make_trade(cur, session_id, len(trades)))
    return trades


def _make_trade(fills: list[Fill], session_id: str, idx: int) -> Trade:
    side_sign = 1 if fills[0].qty_delta > 0 else -1
    entries = [f for f in fills if f.qty_delta * side_sign > 0]
    exits = [f for f in fills if f.qty_delta * side_sign < 0]

    def vwap(fs: list[Fill]) -> float | None:
        priced = [(abs(f.qty_delta), f.price) for f in fs if f.price is not None]
        if not priced:
            return None
        q = sum(p[0] for p in priced)
        return sum(qq * pp for qq, pp in priced) / q

    pos, max_qty = 0, 0
    for f in fills:
        pos += f.qty_delta
        max_qty = max(max_qty, abs(pos))
    avg_in, avg_out = vwap(entries), vwap(exits)
    closed = pos == 0
    points = (avg_out - avg_in) * side_sign if (closed and avg_in is not None and avg_out is not None) else None
    excerpt = " ... ".join(dict.fromkeys(s.context for f in fills for s in f.speech))[:4000]
    return Trade(
        session_id=session_id,
        trade_idx=idx,
        instrument=next((f.instrument for f in fills if f.instrument), None),
        side="LONG" if side_sign > 0 else "SHORT",
        entry_video_t=fills[0].video_t,
        exit_video_t=fills[-1].video_t if closed else None,
        max_qty=max_qty,
        avg_entry=avg_in,
        avg_exit=avg_out,
        points=points,
        fills=fills,
        confidence=round(min(f.confidence for f in fills) * (1.0 if closed else 0.5), 2),
        transcript_excerpt=excerpt,
    )
