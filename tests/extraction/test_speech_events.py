from extraction.models import SpeechAction, TranscriptSegment
from extraction.speech_events import detect_speech_events


def seg(t, text):
    return TranscriptSegment(start=t, end=t + 3, text=text)


def actions(segs):
    return [e.action for e in detect_speech_events(segs)]


def test_basic_long_round_trip():
    segs = [
        seg(10, "Okay I'm long here at 5012.25, stop under the low."),
        seg(40, "Trimmed one, leaving a runner."),
        seg(90, "And I'm flat. Nice trade."),
    ]
    ev = detect_speech_events(segs)
    assert [e.action for e in ev] == [SpeechAction.ENTER_LONG, SpeechAction.TRIM, SpeechAction.EXIT]
    assert ev[0].price == 5012.25


def test_short_and_stop():
    assert actions([seg(0, "Got short from 21,450."), seg(30, "Stopped out, oh well.")]) == [
        SpeechAction.ENTER_SHORT, SpeechAction.STOPPED,
    ]


def test_hypotheticals_ignored():
    assert actions([seg(0, "If it breaks this level I would be going long here.")]) == []
    assert actions([seg(0, "I'm not going long here.")]) == []


def test_repeats_deduped():
    assert actions([seg(0, "I'm long. I'm long here."), seg(1, "I'm long")]) == [SpeechAction.ENTER_LONG]
