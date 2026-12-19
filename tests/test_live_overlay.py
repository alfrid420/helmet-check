"""live_camera overlay/tracker.

live_camera imports av + streamlit_webrtc (heavy, platform wheels),
so the whole module is importorskipped: CI without those wheels
still runs the rest of the suite.
"""
import numpy as np
import pytest

pytest.importorskip("av")
pytest.importorskip("streamlit_webrtc")

from live_camera import RiderTracker, draw_live_overlay  # noqa: E402


def _rider(box, label="Helmet", conf=95.0, shape=(720, 1280, 3)):
    return {"box": list(box), "label": label, "confidence": conf,
            "state": label, "frame_shape": shape}


def test_overlay_draws_and_returns_frame():
    frame = np.zeros((720, 1280, 3), np.uint8)
    riders = [_rider([100, 100, 160, 160], "Helmet"),
              _rider([500, 100, 160, 160], "No Helmet")]
    out = draw_live_overlay(frame.copy(), riders,
                            infer_fps=5.0, video_fps=30.0)
    assert out.shape == frame.shape
    assert out.any(), "overlay drew nothing"


def test_overlay_empty_and_confirming_states():
    frame = np.zeros((480, 640, 3), np.uint8)
    assert draw_live_overlay(frame.copy(), []).shape == frame.shape
    out = draw_live_overlay(frame.copy(), [], confirming=True)
    assert out.shape == frame.shape and out.any()


def test_rider_tracker_confirms_after_consistent_votes():
    tracker = RiderTracker()
    shape = (720, 1280, 3)
    confirmed = tracker.update([_rider([100, 100, 160, 160])],
                               shape, now=1000.0)
    assert confirmed == []  # one frame is never a verdict
    confirmed = tracker.update([_rider([104, 100, 160, 160])],
                               shape, now=1000.2)
    assert len(confirmed) == 1
    assert confirmed[0]["label"] == "Helmet"
    assert confirmed[0]["track_id"] == 1
