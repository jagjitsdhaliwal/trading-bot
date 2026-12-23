import subprocess

import pytest

from extraction import video
from extraction.models import SpeechAction, SpeechEvent
from extraction.pipeline import candidate_times


@pytest.fixture(scope="module")
def synthetic_video(tmp_path_factory):
    """20s 640x360 video: grey background, a 'position cell' box in the
    bottom-left that turns white at t=5s and back at t=12s, plus a noisy
    'P&L' area elsewhere that must not trigger changes."""
    out = tmp_path_factory.mktemp("v") / "v.mp4"
    vf = (
        "drawbox=x=40:y=300:w=60:h=30:color=white:t=fill:enable='between(t,5,12)',"
        "noise=alls=20:allf=t"
    )
    subprocess.run(
        ["ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i", "color=c=gray:s=640x360:d=20:r=10",
         "-vf", vf, "-pix_fmt", "yuv420p", str(out)],
        check=True,
    )
    return out


def test_detect_changes_finds_position_flips(synthetic_video):
    roi = (40 / 640, 300 / 360, 60 / 640, 30 / 360)
    changes = video.detect_changes(video.iter_roi_frames(synthetic_video, roi, fps=2))
    assert len(changes) == 2
    assert abs(changes[0] - 5) <= 0.5 and abs(changes[1] - 12) <= 0.5


def test_grab_frame_crops(tmp_path, synthetic_video):
    p = video.grab_frame(synthetic_video, 6, tmp_path / "f.png", (0.0, 0.5, 0.5, 0.5))
    info = video.probe(p)
    assert (info.width, info.height) == (320, 180)


def test_candidate_times_prioritises_changes():
    sp = [SpeechEvent(video_t=100, action=SpeechAction.ENTER_LONG, phrase="", context="")]
    ts = candidate_times([50.0], sp, duration=300, periodic_s=60, max_calls=4)
    assert ts == [49.0, 52.0, 97.0, 106.0]
