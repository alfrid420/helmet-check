"""True live-camera realtime detection for HelmetCheck (WebRTC).

Fixes after on-phone testing (false "riders" on objects, poor
quality, lag):

1. **No verdict from a single frame.** Detections go through a
   temporal tracker: the same rider must be found in at least
   2 detection passes, with a consistent helmet/no-helmet label,
   before a green/red verdict is shown. One-frame object
   misreads never reach the screen. Boxes are smoothed (EMA)
   so they do not jitter, and a confirmed rider survives one
   missed pass (brief occlusion) but expires quickly after.
2. **Strict live detector profile** (multi_rider live=True):
   single fast YOLO11n pass instead of the slow photo ensemble,
   high person/face confidence gates, human-plausibility filters
   and person+face corroboration. Chairs/doors/posters that the
   photo profile's 0.20 threshold accepted are rejected.
3. **Less lag.** Inference runs in a background thread on the
   freshest frame only (frame skipping); the per-frame path just
   draws cached boxes in place (no full-frame copy, no resize).
   Inference input size adapts to measured CPU speed
   (640 -> 512 -> 416 if slow, back up if fast), and a short
   yield between passes leaves CPU for video encoding.
4. **Stable quality, not maximum resolution.** Phone testing
   showed heavy pixelation/grey blocks: 1920x1080@30fps has to
   travel phone -> server -> phone, and the WebRTC return
   encoder (aiortc VP8, capped ~1.5 Mbps by default) cannot
   carry Full HD, so bitrate collapses. Default is now
   **Stable HD 1280x720@24fps** with a hard max in the camera
   constraints, the returned frame downscaled to the profile
   width, and encoder bitrate defaults raised (see
   QUALITY_PROFILES / apply_encoder_bitrate). A quality
   selector offers Smooth (weak network) and High detail
   (strong Wi-Fi only).
"""
import threading
import time
from collections import deque

import av
import cv2
import numpy as np
from streamlit_webrtc import VideoProcessorBase

from core import STATE_COLOURS_BGR, logger
from multi_rider import check_multi, summarise

# Adaptive inference: YOLO input sizes, fastest acceptable first.
INFER_SIZES = [416, 512, 640]
INFER_START_SIZE = 640
INFER_SLOW_S = 0.55      # pass slower than this -> step size down
INFER_FAST_S = 0.28      # pass faster than this -> step size up
# Short yield between passes so WebRTC encoding is not starved.
INFER_YIELD_S = 0.03
# Confirmed boxes older than this are hidden rather than stale.
MAX_RESULT_AGE = 1.6
# Temporal confirmation: hits needed + consistent label votes.
CONFIRM_HITS = 2
CONFIRM_VOTES = 2
VOTE_WINDOW = 3
MAX_MISSES = 2           # confirmed track survives this many misses

# --- Stream quality profiles -------------------------------------
# More pixels than the link/encoder can carry = pixelation, not
# quality. Stable HD is the default; Full HD is deliberately not
# offered (it caused the grey-block collapse on a real phone).
QUALITY_PROFILES = {
    "Stable HD (recommended)": {
        "width": 1280, "height": 720, "fps": 24,
        "target_bitrate": 1_800_000,
        "help": "1280×720 · 24 fps — clear and stable on most "
                "networks."},
    "Smooth (weak network)": {
        "width": 960, "height": 540, "fps": 20,
        "target_bitrate": 1_000_000,
        "help": "960×540 · 20 fps — use if the video pixelates "
                "or freezes."},
    "High detail (strong Wi-Fi)": {
        "width": 1600, "height": 900, "fps": 24,
        "target_bitrate": 2_500_000,
        "help": "1600×900 · 24 fps — only on strong Wi-Fi; can "
                "pixelate on mobile data."},
}
DEFAULT_QUALITY = "Stable HD (recommended)"


def media_constraints(facing, quality=DEFAULT_QUALITY):
    """getUserMedia constraints for a quality profile.

    Hard ``max`` values matter: with only ``ideal`` a phone may
    still hand over 1920x1080, which is exactly what collapsed.
    """
    p = QUALITY_PROFILES.get(quality, QUALITY_PROFILES[DEFAULT_QUALITY])
    return {
        "video": {
            # Back camera by default (phones); "ideal" so a
            # laptop with only a front camera still works.
            "facingMode": {"ideal": facing},
            "width": {"ideal": p["width"], "max": p["width"]},
            "height": {"ideal": p["height"], "max": p["height"]},
            "aspectRatio": {"ideal": p["width"] / p["height"]},
            "frameRate": {"ideal": p["fps"], "max": p["fps"]},
        },
        "audio": False,
    }


def apply_encoder_bitrate(quality=DEFAULT_QUALITY):
    """Raise aiortc return-encoder bitrate defaults for a profile.

    streamlit-webrtc exposes no bitrate/codec setting, and
    aiortc's VP8 encoder starts at 500 kbps capped at 1.5 Mbps —
    too little for HD, hence blocky video even before congestion
    feedback (REMB) can adapt. Setting the module defaults makes
    new encoders start near the profile target; REMB still lowers
    bitrate automatically if the network cannot carry it.
    Guarded: any aiortc layout change just skips this tuning.
    Returns the target bitrate applied (or None if skipped).
    """
    p = QUALITY_PROFILES.get(quality, QUALITY_PROFILES[DEFAULT_QUALITY])
    target = p["target_bitrate"]
    try:
        from aiortc.codecs import h264, vpx
        vpx.DEFAULT_BITRATE = target
        vpx.MAX_BITRATE = max(vpx.MAX_BITRATE, target)
        h264.DEFAULT_BITRATE = target
        h264.MAX_BITRATE = max(h264.MAX_BITRATE, target)
    except Exception:
        logger.exception("encoder bitrate tuning skipped")
        return None
    return target


def _iou(a, b):
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2 = min(a[0] + a[2], b[0] + b[2])
    y2 = min(a[1] + a[3], b[1] + b[3])
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    return inter / (a[2] * a[3] + b[2] * b[3] - inter + 1e-9)


def _centre_dist(a, b):
    ax, ay = a[0] + a[2] / 2, a[1] + a[3] / 2
    bx, by = b[0] + b[2] / 2, b[1] + b[3] / 2
    return ((ax - bx) ** 2 + (ay - by) ** 2) ** 0.5


class RiderTracker:
    """Temporal smoothing/confirmation over per-pass detections.

    A detection becomes a shown verdict only after CONFIRM_HITS
    matched passes with CONFIRM_VOTES agreeing labels inside the
    last VOTE_WINDOW votes. Low-confidence classifications vote
    "Unsure" and cannot confirm a verdict.
    """

    def __init__(self):
        self.tracks = []
        self._next_id = 1

    def update(self, riders, frame_shape, now=None):
        """Feed one inference pass; return confirmed rider dicts."""
        now = time.time() if now is None else now
        unmatched = list(range(len(riders)))
        for track in self.tracks:
            best, best_score = None, 0.0
            for idx in unmatched:
                box = riders[idx]["box"]
                score = _iou(track["box"], box)
                # Moving rider: centre proximity also matches when
                # boxes barely overlap between passes.
                reach = 0.9 * max(track["box"][2], track["box"][3])
                if score < 0.2 and _centre_dist(track["box"], box) < reach:
                    score = max(score, 0.2)
                if score > best_score:
                    best, best_score = idx, score
            if best is not None and best_score >= 0.2:
                unmatched.remove(best)
                self._absorb(track, riders[best], frame_shape, now)
            else:
                track["misses"] += 1
        for idx in unmatched:
            track = {"id": self._next_id, "box": list(riders[idx]["box"]),
                     "votes": deque(maxlen=VOTE_WINDOW), "hits": 0,
                     "misses": 0, "label": None, "confidence": 0.0,
                     "frame_shape": frame_shape, "last_seen": now}
            self._next_id += 1
            self._absorb(track, riders[idx], frame_shape, now)
            self.tracks.append(track)
        # Drop stale tracks: tentative ones fast, confirmed after
        # MAX_MISSES missed passes or MAX_RESULT_AGE seconds.
        self.tracks = [
            t for t in self.tracks
            if now - t["last_seen"] <= MAX_RESULT_AGE
            and t["misses"] <= (MAX_MISSES if t["label"] else 1)]
        return self.confirmed(now)

    def _absorb(self, track, rider, frame_shape, now):
        # Smooth box position to kill jitter between passes.
        alpha = 0.55
        track["box"] = [alpha * new + (1 - alpha) * old
                        for new, old in zip(rider["box"], track["box"])]
        track["hits"] += 1
        track["misses"] = 0
        track["last_seen"] = now
        track["frame_shape"] = frame_shape
        vote = "Unsure" if rider.get("unsure") else rider["label"]
        track["votes"].append(vote)
        if track["hits"] >= CONFIRM_HITS:
            for label in ("Helmet", "No Helmet"):
                if list(track["votes"]).count(label) >= CONFIRM_VOTES:
                    track["label"] = label
            # Persistently uncertain rider: show yellow Needs
            # Review instead of hiding or guessing a verdict.
            if (not track["label"] and track["hits"] >= 3
                    and list(track["votes"]).count("Unsure") >= 2):
                track["label"] = "Needs Review"
        if vote == track["label"]:
            conf = rider["confidence"]
            track["confidence"] = (conf if not track["confidence"]
                                   else 0.5 * track["confidence"]
                                   + 0.5 * conf)

    def confirmed(self, now=None):
        """Riders safe to show: confirmed label, not expired."""
        now = time.time() if now is None else now
        out = []
        for track in sorted(self.tracks, key=lambda t: t["box"][0]):
            if not track["label"]:
                continue
            if now - track["last_seen"] > MAX_RESULT_AGE:
                continue
            out.append({"box": [int(v) for v in track["box"]],
                        "label": track["label"],
                        "state": track["label"],
                        "confidence": track["confidence"],
                        "frame_shape": track["frame_shape"],
                        "track_id": track["id"]})
        return out

    @property
    def tentative(self):
        return sum(1 for t in self.tracks if not t["label"])


def draw_live_overlay(img_bgr, riders, infer_fps=None, video_fps=None,
                      confirming=False):
    """Draw confirmed boxes + counts banner in place on a frame."""
    out = img_bgr
    h, w = out.shape[:2]
    font = max(0.55, min(1.1, w / 1100))
    thickness = max(2, int(font * 3))
    if riders:
        total, helmet_n, danger_n, review_n = summarise(riders)
        banner = (f"LIVE  {total} rider(s)  |  {helmet_n} helmet  |  "
                  f"{danger_n} NO HELMET  |  {review_n} review")
        bg = (30, 30, 180) if danger_n else (30, 120, 40)
    elif confirming:
        banner = "LIVE  confirming rider... hold steady"
        bg = (40, 90, 140)
    else:
        banner = "LIVE  scanning... point camera at rider(s)"
        bg = (40, 40, 40)
    if infer_fps:
        banner += f"  |  detection {infer_fps:.1f} fps"
    if video_fps:
        banner += f"  |  video {video_fps:.0f} fps"
    (tw, th), _ = cv2.getTextSize(banner, cv2.FONT_HERSHEY_SIMPLEX,
                                  font, thickness)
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
        colour = STATE_COLOURS_BGR.get(label, (0, 200, 230))
        cv2.rectangle(out, (x, y), (x + bw, y + bh), colour, thickness)
        text = f"#{rider.get('track_id', i)} {label} {conf:.0f}%"
        (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX,
                                      font, thickness)
        ty = y + th + 14 if y < th + 80 else y
        cv2.rectangle(out, (x, ty - th - 8), (x + tw + 10, ty + 4),
                      colour, -1)
        cv2.putText(out, text, (x + 5, ty - 2),
                    cv2.FONT_HERSHEY_SIMPLEX, font, (255, 255, 255),
                    thickness, cv2.LINE_AA)
    return out


class LiveHelmetProcessor(VideoProcessorBase):
    """WebRTC video processor: live multi-rider helmet overlay."""

    def __init__(self, quality=DEFAULT_QUALITY):
        profile = QUALITY_PROFILES.get(
            quality, QUALITY_PROFILES[DEFAULT_QUALITY])
        # Returned (annotated) frames are capped at the profile
        # width so the encoder spends its bitrate on fewer,
        # cleaner pixels instead of collapsing on Full HD.
        self.return_max_width = profile["width"]
        self._lock = threading.Lock()
        self._latest_frame = None       # newest frame (reference)
        self._tracker = RiderTracker()
        self._riders = []               # confirmed riders to show
        self._confirming = False
        self._infer_fps = 0.0
        self._video_fps = 0.0
        self._frame_times = deque(maxlen=90)
        self._infer_size = INFER_START_SIZE
        self._stop = threading.Event()
        self._thread = None
        # Snapshot hand-off: copy a frame for inference only when
        # the inference thread is ready for one (once per pass,
        # not per video frame), and copy BEFORE drawing overlay
        # so inference never sees our own boxes/banner.
        self._infer_ready = threading.Event()
        self._infer_ready.set()
        self.stats = {"frames": 0, "inferences": 0, "riders": 0,
                      "helmet": 0, "no_helmet": 0, "needs_review": 0,
                      "tentative": 0, "errors": 0,
                      "infer_ms": 0, "infer_size": self._infer_size}

    # -- background inference -------------------------------------
    def _ensure_thread(self):
        if self._thread is None or not self._thread.is_alive():
            self._stop.clear()
            self._thread = threading.Thread(
                target=self._infer_loop, daemon=True,
                name="helmetcheck-live-infer")
            self._thread.start()

    def _adapt_size(self, elapsed):
        idx = INFER_SIZES.index(self._infer_size)
        if elapsed > INFER_SLOW_S and idx > 0:
            self._infer_size = INFER_SIZES[idx - 1]
        elif elapsed < INFER_FAST_S and idx < len(INFER_SIZES) - 1:
            self._infer_size = INFER_SIZES[idx + 1]

    def _infer_loop(self):
        while not self._stop.is_set():
            with self._lock:
                frame = self._latest_frame
                self._latest_frame = None  # freshest only, drop rest
            if frame is None:
                self._stop.wait(0.02)
                continue
            start = time.time()
            # Inference copy sized to the detector: enough pixels
            # for 640px YOLO, far cheaper than full HD/FHD.
            max_w = self._infer_size + 160
            h, w = frame.shape[:2]
            if w > max_w:
                scale = max_w / w
                small = cv2.resize(frame, (max_w, int(h * scale)),
                                   interpolation=cv2.INTER_AREA)
            else:
                small = frame
            try:
                riders, _ = check_multi(small, live=True,
                                        live_size=self._infer_size,
                                        annotate=False)
            except Exception:
                logger.exception("live inference failed")
                with self._lock:
                    self.stats["errors"] = self.stats.get("errors", 0) + 1
                riders = []
            elapsed = time.time() - start
            self._adapt_size(elapsed)
            confirmed = self._tracker.update(riders, small.shape)
            total, helmet_n, danger_n, review_n = summarise(confirmed)
            with self._lock:
                self._riders = confirmed
                self._confirming = self._tracker.tentative > 0
                if elapsed > 0:
                    fps = 1.0 / elapsed
                    self._infer_fps = (fps if not self._infer_fps
                                       else 0.6 * self._infer_fps
                                       + 0.4 * fps)
                self._infer_ready.set()
                self.stats.update(
                    inferences=self.stats["inferences"] + 1,
                    riders=total, helmet=helmet_n, no_helmet=danger_n,
                    needs_review=review_n,
                    tentative=self._tracker.tentative,
                    infer_ms=int(elapsed * 1000),
                    infer_size=self._infer_size)
            self._stop.wait(INFER_YIELD_S)

    # -- per-frame path (must stay fast) ---------------------------
    def process_frame(self, img_bgr):
        """One BGR frame -> annotated BGR frame (testable, no WebRTC).

        Draws in place: the ndarray from av is ours to modify, so
        no full-frame copy is made on the video path. Frames wider
        than the quality profile are downscaled first (some phones
        ignore constraint maximums) so the return encoder is never
        fed Full HD.
        """
        h, w = img_bgr.shape[:2]
        if w > self.return_max_width:
            scale = self.return_max_width / w
            img_bgr = cv2.resize(
                img_bgr, (self.return_max_width, int(h * scale)),
                interpolation=cv2.INTER_AREA)
        self._ensure_thread()
        now = time.time()
        if self._infer_ready.is_set():
            snapshot = img_bgr.copy()
            with self._lock:
                self._latest_frame = snapshot
            self._infer_ready.clear()
        with self._lock:
            riders = self._riders
            confirming = self._confirming
            infer_fps = self._infer_fps
            self.stats["frames"] += 1
            self._frame_times.append(now)
            while self._frame_times and now - self._frame_times[0] > 2.0:
                self._frame_times.popleft()
            if len(self._frame_times) > 1:
                span = self._frame_times[-1] - self._frame_times[0]
                self._video_fps = (len(self._frame_times) - 1) / span \
                    if span > 0 else 0.0
            video_fps = self._video_fps
        return draw_live_overlay(img_bgr, riders, infer_fps, video_fps,
                                 confirming=confirming)

    def recv(self, frame):
        img = frame.to_ndarray(format="bgr24")
        annotated = self.process_frame(img)
        return av.VideoFrame.from_ndarray(annotated, format="bgr24")

    def on_ended(self):
        self._stop.set()
        thread = self._thread
        if thread is not None and thread is not threading.current_thread():
            thread.join(timeout=3.0)
