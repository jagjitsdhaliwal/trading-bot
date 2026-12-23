"""Detect trade actions in a transcript from what the trader says.

Speech is the *weakest* signal (traders narrate trades they're thinking about,
recap old trades, read chat aloud), so these events are used to corroborate
panel-detected fills and to locate candidate moments, never as ground truth
on their own. Patterns are tuned for futures scalpers' vocabulary; extend
PATTERNS as you see misses in real transcripts.
"""

from __future__ import annotations

import re

from extraction.models import SpeechAction, SpeechEvent, TranscriptSegment

_P = SpeechAction
# Order matters: more specific patterns first. Each pattern is matched on a
# lower-cased, punctuation-stripped sentence.
PATTERNS: list[tuple[SpeechAction, re.Pattern[str]]] = [
    (_P.STOPPED, re.compile(r"\b(stopped out|got stopped|stop (?:got )?hit|hit my stop)\b")),
    (_P.EXIT, re.compile(
        r"\b(i'?m (?:out|flat)|i am (?:out|flat)|flat(?:ten(?:ed|ing))? (?:here|now|it)|"
        r"closed? (?:it|that|the trade|out)|took (?:it|profit|profits)|taking (?:it off|profit|profits)|"
        r"out of (?:it|that|the trade)|exit(?:ed|ing)? (?:here|now|the trade)|get(?:ting)? out)\b"
    )),
    (_P.TRIM, re.compile(
        r"\b(trim(?:med|ming)?|scal(?:e|ed|ing) out|took (?:one|two|a couple|some|half) off|"
        r"paying myself|pay myself|leave a runner|leaving a runner)\b"
    )),
    (_P.ADD, re.compile(r"\b(add(?:ed|ing)? (?:one|two|more|to it|here|a contract)|adding|scal(?:e|ed|ing) in)\b")),
    (_P.ENTER_LONG, re.compile(
        r"\b(i'?m long|i am long|got long|going long|get(?:ting)? long|long (?:here|from|at|now)|"
        r"bought (?:it|here|that|the)|buying (?:here|it|this|now)|filled long|long filled)\b"
    )),
    (_P.ENTER_SHORT, re.compile(
        r"\b(i'?m short|i am short|got short|going short|get(?:ting)? short|short (?:here|from|at|now)|"
        r"sold (?:it|here|that|the)|selling (?:here|it|this|now)|filled short|short filled)\b"
    )),
    (_P.ENTER, re.compile(r"\b(i'?m in|i am in|got filled|filled here|i'?m filled|taking (?:it|this|the trade))\b")),
]

# A price like 5012, 5012.25, 21,450.5 -- futures index prices are 4-5 digits.
_PRICE = re.compile(r"\b(\d{1,2},?\d{3}(?:\.\d{1,2})?)\b")

# Phrases that indicate the trader is NOT describing a live action right now.
_NEGATORS = re.compile(
    r"\b(if|would|would've|could|should|i'?d|wanna|want to|gonna wait|not|don'?t|didn'?t|"
    r"yesterday|earlier|last week|this morning|that's where i)\b"
)


def _normalize(text: str) -> str:
    text = text.lower().replace("’", "'")
    return re.sub(r"[^\w\s',.]", " ", text)


def _sentences(seg: TranscriptSegment) -> list[tuple[float, str]]:
    """Split a segment into sentences with approximate start times from word
    timestamps (falls back to the segment start)."""
    parts = re.split(r"(?<=[.!?])\s+", seg.text.strip())
    if not seg.words:
        return [(seg.start, p) for p in parts if p]
    out, wi = [], 0
    for p in parts:
        if not p:
            continue
        t = seg.words[min(wi, len(seg.words) - 1)].start
        out.append((t, p))
        wi += len(p.split())
    return out


def detect_speech_events(
    segments: list[TranscriptSegment], context_window: float = 20.0
) -> list[SpeechEvent]:
    events: list[SpeechEvent] = []
    for seg in segments:
        for t, sentence in _sentences(seg):
            norm = _normalize(sentence)
            for action, pat in PATTERNS:
                m = pat.search(norm)
                if not m:
                    continue
                # Negator in the 4 words before the match -> hypothetical, skip.
                preceding = " ".join(norm[: m.start()].split()[-4:])
                if _NEGATORS.search(preceding):
                    break
                price = None
                pm = _PRICE.search(norm[m.start():])
                if pm:
                    price = float(pm.group(1).replace(",", ""))
                events.append(
                    SpeechEvent(
                        video_t=t,
                        action=action,
                        phrase=m.group(0),
                        context=_context(segments, t, context_window),
                        price=price,
                    )
                )
                break  # one action per sentence
    return _dedupe(events)


def _context(segments: list[TranscriptSegment], t: float, window: float) -> str:
    return " ".join(
        s.text.strip() for s in segments if s.end >= t - window and s.start <= t + window / 2
    )


def _dedupe(events: list[SpeechEvent], gap: float = 4.0) -> list[SpeechEvent]:
    """Traders repeat themselves ("I'm long, I'm long here"). Collapse same
    action within `gap` seconds."""
    out: list[SpeechEvent] = []
    for e in sorted(events, key=lambda e: e.video_t):
        if out and out[-1].action == e.action and e.video_t - out[-1].video_t < gap:
            if out[-1].price is None and e.price is not None:
                out[-1].price = e.price
            continue
        out.append(e)
    return out
