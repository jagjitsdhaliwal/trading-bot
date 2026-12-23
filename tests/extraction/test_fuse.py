from extraction.fuse import fills_to_trades, readings_to_fills, speech_to_fills
from extraction.models import PanelReading, SpeechAction, SpeechEvent


def r(t, qty, avg=None, last=None):
    return PanelReading(video_t=t, readable=True, instrument="MESH7", position_qty=qty, avg_price=avg, last_price=last)


def test_scale_in_scale_out_long():
    readings = [
        r(0, 0, last=5000),
        r(10, 1, 5001.0, 5001.25),
        r(20, 2, 5001.5, 5002.0),     # added 1 @ 5002
        r(30, 1, 5001.5, 5004.0),     # trimmed 1 @ 5004
        r(40, 0, None, 5005.0),       # flat @ 5005
        r(50, 0, None, 5003.0),
    ]
    speech = [SpeechEvent(video_t=9, action=SpeechAction.ENTER_LONG, phrase="i'm long", context="")]
    fills = readings_to_fills(readings, change_times=[8.5, 19.0, 29.0, 39.0], speech=speech)
    assert [f.qty_delta for f in fills] == [1, 1, -1, -1]
    assert fills[0].video_t == 8.5
    assert fills[1].price == 5002.0
    assert fills[0].confidence == 1.0   # panel + pixel change + speech
    trades = fills_to_trades(fills, "s1")
    assert len(trades) == 1
    t = trades[0]
    assert t.side == "LONG" and t.max_qty == 2
    assert t.avg_entry == 5001.5 and t.avg_exit == 5004.5
    assert abs(t.points - 3.0) < 1e-9


def test_reversal_splits_into_two_trades():
    readings = [r(0, 0), r(10, 1, 5000.0), r(20, -1, 4998.0, 4998.0), r(30, 0, None, 4995.0)]
    fills = readings_to_fills(readings, [], [])
    trades = fills_to_trades(fills, "s1")
    assert [t.side for t in trades] == ["LONG", "SHORT"]
    assert trades[0].points == -2.0
    assert trades[1].points == 3.0


def test_unreadable_readings_ignored_and_open_trade_flagged():
    readings = [r(0, 0), PanelReading(video_t=5, readable=False), r(10, -2, 21000.0)]
    trades = fills_to_trades(readings_to_fills(readings, [], []), "s1")
    assert len(trades) == 1 and trades[0].exit_video_t is None and trades[0].confidence < 0.6


def test_speech_only_fallback():
    sp = [
        SpeechEvent(video_t=1, action=SpeechAction.ENTER_SHORT, phrase="", context="", price=100.0),
        SpeechEvent(video_t=5, action=SpeechAction.EXIT, phrase="", context="", price=98.0),
    ]
    trades = fills_to_trades(speech_to_fills(sp), "s1")
    assert trades[0].side == "SHORT" and trades[0].points == 2.0 and trades[0].confidence == 0.3
