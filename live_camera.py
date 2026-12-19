"""True live-camera realtime detection for HelmetCheck (WebRTC).

How it stays smooth: the full multi-rider pipeline (YOLO11n + YOLO11s
ensemble + YuNet + MobileNetV2/SVM per head) takes ~0.7-0.9 s per
frame on CPU -- far too slow to run inside every video frame. So:

- ``recv()`` (called for every camera frame) only draws the most
  recent boxes + counts banner and returns immediately, so the video
  itself plays at camera frame rate.
- A background inference thread repeatedly takes the *newest* frame
  snapshot (older queued frames are dropped -- frame skipping) and
  runs ``check_multi`` on it, updating the boxes roughly once a
  second. Boxes therefore track riders with ~1 s refresh while the
  underlying video never freezes.

Each detected rider gets a green (Helmet) / red (No Helmet) box with
confidence, drawn live on the stream. No photo/shutter step needed.
"""
import threading
import time

import av
import cv2
import numpy as np
from streamlit_webrtc import VideoProcessorBase

from multi_rider import check_multi, summarise

# Inference runs on a downscaled copy; YOLO inputs are fixed-size
# anyway, so this mainly saves the per-head crop/classify cost.
INFER_MAX_WIDTH = 854
# Minimum gap between inference starts (frame skipping). Inference
# itself takes longer than this on CPU, so in practice the thread
# simply runs back-to-back on the freshest frame.
MIN_INFER_INTERVAL = 0.35
# Boxes older than this are hidden rather than shown stale.
MAX_RESULT_AGE = 3.0


def draw_live_overlay(img_bgr, riders, infer_fps=None, video_fps=None):
    """Draw cached rider boxes + counts banner on a live frame.

    ``riders`` boxes are in the coordinate space of the frame they
    were detected on; ``rider['frame_shape']`` records that shape so
    boxes can be scaled if the stream resolution differs.
    """
    out = img_bgr.copy()
    h, w = out.shape[:2]
    font = max(0.55, min(1.1, w / 1100))
    thickness = max(2, int(font * 3))
    # Counts banner across the top.
    if riders:
        total, helmet_n, danger_n = summarise(riders)
        banner = (f"LIVE  {total} rider(s)  |  {helmet_n} helmet  |  "
                  f"{danger_n} NO HELMET")
        bg = (30, 30, 180) if danger_n else (30, 120, 40)
    else:
        banner = "LIVE  scanning... point camera at rider(s)"
        bg = (40, 40, 40)
    if infer_fps:
        banner += f"  |  detection {infer_fps:.1f} fps"
    if video_fps:
        banner += f"  |  video {video_fps:.0f} fps"
    (tw, th), _ = cv2.getTextSize(banner, cv2.FONT_HERSHEY_SIMPLEX,
                                  font, thickness)
    # Banner at the bottom so it never covers head labels.
    cv2.rectangle(out, (0, h - th - 22), (min(w, tw + 24), h), bg, -1)
    cv2.putText(out, banner, (12, h - 10), cv2.FONT_HERSHEY_SIMPLEX,
                font, (255, 255, 255), thickness, cv2.LINE_AA)
    for i, rider in enumerate(riders, 1):
        src_h, src_w = rider.get("frame_shape", (h, w))[:2]
        sx, sy = w / src_w, h / src_h
        x, y, bw, bh = rider["box"]
        x, y = int(x * sx), int(y * sy)
        bw, bh = int(bw * sx), int(bh * sy)
        label, conf = rider["label"], rider["confidence"]
        colour = (60, 200, 60) if label == "Helmet" else (40, 40, 230)
        cv2.rectangle(out, (x, y), (x + bw, y + bh), colour, thickness)
        text = f"#{i} {label} {conf:.0f}%"
        (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX,
                                      font, thickness)
        # Label above the box, or just inside its top when the head
        # is near the frame top (so the banner cannot hide it).
        ty = y + th + 14 if y < th + 80 else y
        cv2.rectangle(out, (x, ty - th - 8), (x + tw + 10, ty + 4),
                      colour, -1)
        cv2.putText(out, text, (x + 5, ty - 2),
                    cv2.FONT_HERSHEY_SIMPLEX, font, (255, 255, 255),
                    thickness, cv2.LINE_AA)
    return out


class LiveHelmetProcessor(VideoProcessorBase):
    """WebRTC video processor: live multi-rider helmet overlay."""

    def __init__(self):
        self._lock = threading.Lock()
        self._latest_frame = None       # newest frame for inference
        self._riders = []               # last detection result
        self._result_time = 0.0
        self._infer_fps = 0.0
        self._video_fps = 0.0
        self._frame_times = []
        self._stop = threading.Event()
        self._thread = None
        self._last_snapshot = 0.0
        # Public stats, readable from the Streamlit main thread.
        self.stats = {"frames": 0, "inferences": 0, "riders": 0,
                      "helmet": 0, "no_helmet": 0}

    # -- background inference -------------------------------------
    def _ensure_thread(self):
        if self._thread is None or not self._thread.is_alive():
            self._stop.clear()
            self._thread = threading.Thread(
                target=self._infer_loop, daemon=True,
                name="helmetcheck-live-infer")
            self._thread.start()

    def _infer_loop(self):
        last_start = 0.0
        while not self._stop.is_set():
            wait = MIN_INFER_INTERVAL - (time.time() - last_start)
            if wait > 0:
                self._stop.wait(wait)
            with self._lock:
                frame = self._latest_frame
                self._latest_frame = None  # drop stale, take freshest
            if frame is None:
                self._stop.wait(0.05)
                continue
            last_start = time.time()
            try:
                riders, _annotated = check_multi(frame)
            except Exception:
                riders = []
            elapsed = time.time() - last_start
            for rider in riders:
                rider["frame_shape"] = frame.shape
            total, helmet_n, danger_n = summarise(riders)
            with self._lock:
                self._riders = riders
                self._result_time = time.time()
                if elapsed > 0:
                    fps = 1.0 / elapsed
                    self._infer_fps = (fps if not self._infer_fps
                                       else 0.6 * self._infer_fps
                                       + 0.4 * fps)
                self.stats.update(inferences=self.stats["inferences"] + 1,
                                  riders=total, helmet=helmet_n,
                                  no_helmet=danger_n)

    # -- per-frame path (must stay fast) ---------------------------
    def process_frame(self, img_bgr):
        """One BGR frame -> annotated BGR frame (testable, no WebRTC)."""
        self._ensure_thread()
        now = time.time()
        # Snapshot for inference at most ~4x/sec (frame skipping);
        # inference takes ~0.8 s, so fresher snapshots would only
        # be dropped anyway. Keeps the per-frame path cheap.
        if now - self._last_snapshot >= 0.25:
            self._last_snapshot = now
            h, w = img_bgr.shape[:2]
            if w > INFER_MAX_WIDTH:
                scale = INFER_MAX_WIDTH / w
                snapshot = cv2.resize(img_bgr, (INFER_MAX_WIDTH,
                                                int(h * scale)))
            else:
                snapshot = img_bgr.copy()
            with self._lock:
                self._latest_frame = snapshot
        with self._lock:
            riders = (self._riders
                      if now - self._result_time <= MAX_RESULT_AGE
                      else [])
            infer_fps = self._infer_fps
            self.stats["frames"] += 1
            self._frame_times.append(now)
            self._frame_times = [t for t in self._frame_times
                                 if now - t <= 2.0]
            if len(self._frame_times) > 1:
                span = self._frame_times[-1] - self._frame_times[0]
                self._video_fps = (len(self._frame_times) - 1) / span \
                    if span > 0 else 0.0
            video_fps = self._video_fps
        return draw_live_overlay(img_bgr, riders, infer_fps, video_fps)

    def recv(self, frame):
        img = frame.to_ndarray(format="bgr24")
        annotated = self.process_frame(img)
        return av.VideoFrame.from_ndarray(annotated, format="bgr24")

    def on_ended(self):
        self._stop.set()
        thread = self._thread
        if thread is not None and thread is not threading.current_thread():
            thread.join(timeout=3.0)
