"""Live-camera quality profiles: no Full HD bitrate collapse."""
import numpy as np

from live_camera import (DEFAULT_QUALITY, QUALITY_PROFILES,
                         LiveHelmetProcessor, apply_encoder_bitrate,
                         media_constraints)


def test_default_is_stable_hd_720p24():
    p = QUALITY_PROFILES[DEFAULT_QUALITY]
    assert (p["width"], p["height"], p["fps"]) == (1280, 720, 24)


def test_no_profile_offers_full_hd():
    for p in QUALITY_PROFILES.values():
        assert p["width"] < 1920 and p["fps"] <= 24


def test_constraints_have_hard_maximums():
    c = media_constraints("environment", DEFAULT_QUALITY)["video"]
    assert c["facingMode"] == {"ideal": "environment"}
    assert c["width"] == {"ideal": 1280, "max": 1280}
    assert c["height"] == {"ideal": 720, "max": 720}
    assert c["frameRate"] == {"ideal": 24, "max": 24}


def test_unknown_quality_falls_back_to_stable_hd():
    c = media_constraints("user", "bogus")["video"]
    assert c["width"]["max"] == 1280


def test_processor_downscales_oversized_frames():
    proc = LiveHelmetProcessor(DEFAULT_QUALITY)
    try:
        out = proc.process_frame(
            np.zeros((1080, 1920, 3), dtype=np.uint8))
        assert out.shape[1] == 1280 and out.shape[0] == 720
    finally:
        proc.on_ended()


def test_encoder_bitrate_tuning_applies():
    assert apply_encoder_bitrate(DEFAULT_QUALITY) == 1_800_000
    from aiortc.codecs import vpx
    assert vpx.DEFAULT_BITRATE == 1_800_000
    assert vpx.MAX_BITRATE >= 1_800_000
