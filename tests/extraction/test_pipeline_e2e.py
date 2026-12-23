"""Run process_session end-to-end on a synthetic stream with Whisper and
Claude stubbed out (cached transcript + fake panel reader)."""

import json
import subprocess

from extraction import pipeline
from extraction.models import PanelReading, SessionMeta, TranscriptSegment


class FakeReader:
    """Pretends the panel shows long 1 @ 5000 between t=5..12, flat otherwise."""

    model = "fake"

    def read_panel(self, image, video_t):
        if 5 <= video_t < 12:
            return PanelReading(video_t=video_t, readable=True, instrument="MESH7", position_qty=1, avg_price=5000.0, last_price=5001.0)
        return PanelReading(video_t=video_t, readable=True, instrument="MESH7", position_qty=0, last_price=5003.0 if video_t >= 12 else 4999.0)


def test_process_session(tmp_path, monkeypatch):
    sdir = tmp_path / "abc123"
    sdir.mkdir()
    vid = sdir / "video.mp4"
    subprocess.run(
        ["ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i", "color=c=gray:s=640x360:d=20:r=10",
         "-vf", "drawbox=x=40:y=300:w=60:h=30:color=white:t=fill:enable='between(t,5,12)'",
         "-pix_fmt", "yuv420p", str(vid)],
        check=True,
    )
    (sdir / "meta.json").write_text(SessionMeta(session_id="abc123", url="https://youtu.be/abc123", title="test", video_path=str(vid), layout="e2e").model_dump_json())
    (sdir / "transcript.json").write_text(json.dumps([
        TranscriptSegment(start=4.6, end=6, text="I'm long here.").model_dump(),
        TranscriptSegment(start=12.1, end=13, text="Took profit, I'm flat.").model_dump(),
    ]))
    layouts = tmp_path / "layouts"
    layouts.mkdir()
    (layouts / "e2e.json").write_text(json.dumps({
        "position_panel": [0.0, 0.8, 0.3, 0.2],
        "position_cell": [40 / 640, 300 / 360, 60 / 640, 30 / 360],
        "chart": [0.3, 0.0, 0.7, 0.8],
        "sample_fps": 2, "periodic_read_s": 4,
    }))
    monkeypatch.setattr(pipeline, "LAYOUT_DIR", layouts)
    import extraction.vision as vision
    monkeypatch.setattr(vision, "VisionReader", FakeReader)
    monkeypatch.delenv("DATABENTO_API_KEY", raising=False)

    trades = pipeline.process_session(sdir)

    assert len(trades) == 1
    t = trades[0]
    assert t.side == "LONG" and t.avg_entry == 5000.0 and t.avg_exit == 5003.0 and t.points == 3.0
    assert abs(t.entry_video_t - 5) <= 0.5 and abs(t.exit_video_t - 12) <= 0.5
    assert t.confidence == 1.0
    assert len(t.fills[0].frame_paths) == 4
    assert (sdir / "report.md").exists() and "LONG" in (sdir / "report.md").read_text()
    # Re-running uses the cache and gives the same answer.
    assert len(pipeline.process_session(sdir)) == 1
