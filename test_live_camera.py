"""Simulate a live camera stream through LiveHelmetProcessor.

No webcam/WebRTC needed. Checks, in order:
1. Tracker unit test: one-frame / inconsistent detections never
   become a verdict; consistent detections confirm after 2 hits.
2. No-person object scenes (room furniture shapes, blank wall,
   noise, app screenshot that previously false-positived at
   person-confidence 0.21): strict live profile finds no riders.
3. Simulated 1280x720 stream of a group photo panning: per-frame
   overlay stays fast, inference passes run multiple times/sec,
   confirmed riders appear with helmet/no-helmet labels.
4. recv() round-trips an av.VideoFrame.
Saves screenshots_live.png (annotated live frame).
Run: ./venv/bin/python test_live_camera.py
"""
import math
import time

import av
import cv2
import numpy as np

from live_camera import LiveHelmetProcessor, RiderTracker
from multi_rider import check_multi


def rider(box, label="No Helmet", conf=95.0, unsure=False):
    return {"box": box, "label": label, "confidence": conf,
            "unsure": unsure}


def test_tracker():
    shape = (720, 1280, 3)
    tr = RiderTracker()
    assert tr.update([rider([100, 100, 80, 80])], shape, now=0.0) == []
    assert tr.update([], shape, now=0.3) == []
    assert tr.update([], shape, now=0.6) == []
    tr = RiderTracker()
    assert tr.update([rider([100, 100, 80, 80])], shape, now=0.0) == []
    out = tr.update([rider([104, 102, 80, 80])], shape, now=0.3)
    assert len(out) == 1 and out[0]["label"] == "No Helmet", out
    tr = RiderTracker()
    tr.update([rider([100, 100, 80, 80], "Helmet")], shape, now=0.0)
    out = tr.update([rider([100, 100, 80, 80], "No Helmet")],
                    shape, now=0.3)
    assert out == [], out
    tr = RiderTracker()
    for t in (0.0, 0.3, 0.6):
        out = tr.update([rider([100, 100, 80, 80], conf=55.0,
                               unsure=True)], shape, now=t)
    # v7: persistently uncertain shows yellow Needs Review,
    # never a Helmet/No-Helmet verdict.
    assert len(out) == 1 and out[0]["label"] == "Needs Review", out
    print("tracker: one-frame/flip-flop/unsure rejected, "
          "consistent rider confirmed OK")


def object_scenes():
    scenes = {}
    img = np.full((720, 1280, 3), (210, 205, 195), np.uint8)
    cv2.rectangle(img, (80, 80), (340, 650), (120, 80, 50), -1)
    cv2.circle(img, (300, 380), 12, (40, 40, 40), -1)
    cv2.rectangle(img, (500, 420), (900, 470), (90, 60, 40), -1)
    for x in (530, 850):
        cv2.rectangle(img, (x, 470), (x + 25, 680), (70, 45, 30), -1)
    cv2.circle(img, (1050, 220), 110, (180, 180, 180), 8)
    cv2.circle(img, (1050, 220), 25, (100, 100, 100), -1)
    for a in range(0, 360, 60):
        cv2.line(img, (1050, 220),
                 (1050 + int(100 * math.cos(math.radians(a))),
                  220 + int(100 * math.sin(math.radians(a)))),
                 (150, 150, 150), 10)
    cv2.rectangle(img, (430, 90), (760, 330), (240, 240, 240), -1)
    cv2.circle(img, (595, 190), 70, (60, 120, 200), -1)
    scenes["synthetic_room_objects"] = img
    scenes["blank_wall"] = np.full((720, 1280, 3), 190, np.uint8)
    rng = np.random.default_rng(1)
    scenes["noise"] = rng.integers(0, 255, (720, 1280, 3),
                                   dtype=np.uint8)
    shot = cv2.imread("screenshots_home.png")
    if shot is not None:
        scenes["app_screenshot"] = cv2.resize(
            shot, (1280, int(1280 * shot.shape[0] / shot.shape[1])))
    return scenes


def test_no_person():
    for name, img in object_scenes().items():
        tr = RiderTracker()
        shown, riders = [], []
        for t in (0.0, 0.3, 0.6):
            riders, _ = check_multi(img, live=True, annotate=False)
            shown = tr.update(riders, img.shape, now=t)
        print(f"no-person {name}: live detections "
              f"{len(riders)}, shown verdicts {len(shown)}")
        assert shown == [], (name, shown)


def make_feed_frame(base, t):
    canvas = np.full((720, 1280, 3), 30, np.uint8)
    img = cv2.resize(base, (720, 720))
    x = int(280 + 40 * np.sin(t * 0.7))
    canvas[:, x:x + 720] = img
    return canvas


def test_stream():
    base = cv2.imread("samples/multi_mixed.jpg")
    assert base is not None
    proc = LiveHelmetProcessor()
    latencies, annotated = [], None
    start, frames = time.time(), 0
    while time.time() - start < 5.0:
        t = time.time() - start
        frame = make_feed_frame(base, t)
        t0 = time.perf_counter()
        annotated = proc.process_frame(frame)
        latencies.append(time.perf_counter() - t0)
        frames += 1
        time.sleep(1 / 30)
    stats = dict(proc.stats)
    print(f"frames fed: {frames} in 5.0s ({frames / 5:.0f} fps)")
    print(f"process_frame latency ms: mean "
          f"{np.mean(latencies) * 1000:.1f}, p95 "
          f"{np.percentile(latencies, 95) * 1000:.1f}, max "
          f"{np.max(latencies) * 1000:.1f}")
    print(f"inference passes: {stats['inferences']} "
          f"(~{stats['inferences'] / 5:.1f} detection fps, "
          f"last {stats['infer_ms']} ms @ {stats['infer_size']}px)")
    print(f"confirmed: {stats['riders']} riders, "
          f"{stats['helmet']} helmet, {stats['no_helmet']} no helmet")
    assert annotated is not None and annotated.shape == (720, 1280, 3)
    assert np.mean(latencies) < 0.05, "overlay path too slow"
    assert stats["inferences"] >= 5, "inference thread too slow"
    assert stats["riders"] >= 1, "no confirmed riders in live feed"
    cv2.imwrite("screenshots_live.png", annotated)
    print("saved screenshots_live.png")
    frame = av.VideoFrame.from_ndarray(make_feed_frame(base, 0.0),
                                       format="bgr24")
    out = proc.recv(frame)
    assert out.to_ndarray(format="bgr24").shape == (720, 1280, 3)
    print("recv() av.VideoFrame round-trip OK")
    proc.on_ended()


if __name__ == "__main__":
    test_tracker()
    test_no_person()
    test_stream()
    print("ALL LIVE TESTS PASSED")
