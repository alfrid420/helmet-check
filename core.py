"""Shared core: states, validation, logging, model checks, privacy.

Phase 1/7 of the upgrade. Three honest output states everywhere:
Helmet (green) / No Helmet (red) / Needs Review (yellow). A
low-confidence prediction is NEVER counted as a violation and
never silently upgraded to a sure verdict.
"""
import hashlib
import logging
import os

import cv2
import numpy as np

BASE = os.path.dirname(os.path.abspath(__file__))
MODEL_VERSION = "helmetcheck-v7 mobilenetv2-svm + yolo11/yunet"
# Precision-first state thresholds (see EVALUATION.md): a false
# "No Helmet" accuses a compliant rider, so the violation state
# needs much stronger evidence than the "Helmet" state. The 85%
# No-Helmet bar is the smallest round-5 threshold reaching >=99%
# no-helmet precision on train out-of-fold CV probabilities
# (99.09% precision / 87.4% recall there); Helmet stays at 65%.
HELMET_MIN_CONF = 65.0
NO_HELMET_MIN_CONF = 85.0
UNCERTAIN_BELOW = HELMET_MIN_CONF  # legacy alias (Helmet-side band)

MAX_IMAGE_BYTES = 10 * 1024 * 1024      # 10 MB per photo
MAX_VIDEO_BYTES = 100 * 1024 * 1024     # 100 MB per clip
MAX_IMAGE_PIXELS = 40_000_000           # decompression-bomb guard
MAX_VIDEO_SECONDS = 300
IMAGE_TYPES = {"jpg", "jpeg", "png", "webp"}
VIDEO_TYPES = {"mp4", "mov", "avi", "mkv"}

REQUIRED_MODELS = [
    "model/mobilenetv2_features.onnx", "model/head.npz",
    "model/yolo11n.onnx", "model/yolo11s_fp16.onnx",
    "model/face_detection_yunet_2023mar.onnx", "model/metrics.json",
]

logger = logging.getLogger("helmetcheck")
if not logger.handlers:
    _h = logging.StreamHandler()
    _h.setFormatter(logging.Formatter(
        "%(asctime)s %(levelname)s %(name)s %(message)s"))
    logger.addHandler(_h)
    logger.setLevel(logging.INFO)


def state_threshold(label):
    """Confidence % a raw label needs to become a decided state."""
    return NO_HELMET_MIN_CONF if label == "No Helmet" else HELMET_MIN_CONF


def classify_state(label, confidence, threshold=None):
    """Raw (label, conf%) -> Helmet / No Helmet / Needs Review.

    Label-dependent bars: Helmet >= 65%, No Helmet >= 85%
    (precision-first violation state). An explicit `threshold`
    overrides both bars (legacy callers/tests only).
    """
    if label not in ("Helmet", "No Helmet") or confidence is None:
        return "Needs Review"
    bar = state_threshold(label) if threshold is None else threshold
    if float(confidence) < bar:
        return "Needs Review"
    return label


STATE_COLOURS_BGR = {"Helmet": (60, 200, 60), "No Helmet": (40, 40, 230),
                     "Needs Review": (0, 200, 230)}


def sha256_bytes(data):
    return hashlib.sha256(data).hexdigest()


def validate_models():
    """Return list of missing/empty model files ([] = healthy)."""
    bad = []
    for rel in REQUIRED_MODELS:
        path = os.path.join(BASE, rel)
        if not os.path.isfile(path) or os.path.getsize(path) == 0:
            bad.append(rel)
    if bad:
        logger.error("model validation failed missing=%s", bad)
    return bad


def _ext(name):
    return os.path.splitext(str(name or ""))[1].lower().lstrip(".")


def validate_image_bytes(data, name="upload.jpg"):
    """Bytes -> BGR ndarray, or raise ValueError with a safe message."""
    if not data:
        raise ValueError("Empty file. Please choose a photo.")
    if len(data) > MAX_IMAGE_BYTES:
        raise ValueError(
            f"Photo too large ({len(data)//1024//1024} MB). "
            f"Limit is {MAX_IMAGE_BYTES//1024//1024} MB.")
    if _ext(name) and _ext(name) not in IMAGE_TYPES:
        raise ValueError("Unsupported image type. Use JPG, PNG or WebP.")
    img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if img is None or img.size == 0:
        raise ValueError("Could not read that image — it may be "
                         "corrupted. Try JPG or PNG.")
    h, w = img.shape[:2]
    if h < 24 or w < 24:
        raise ValueError("Image is too small to check reliably.")
    if h * w > MAX_IMAGE_PIXELS:
        raise ValueError("Image resolution is too large to process safely.")
    return img


def validate_video_bytes(data, name="upload.mp4"):
    if not data:
        raise ValueError("Empty file. Please choose a video.")
    if len(data) > MAX_VIDEO_BYTES:
        raise ValueError(
            f"Video too large ({len(data)//1024//1024} MB). "
            f"Limit is {MAX_VIDEO_BYTES//1024//1024} MB.")
    if _ext(name) and _ext(name) not in VIDEO_TYPES:
        raise ValueError("Unsupported video type. Use MP4, MOV, AVI or MKV.")
    return True


def blur_boxes(img_bgr, boxes, strength=51):
    """Privacy blur over [(x,y,w,h), ...] regions. Returns new image."""
    out = img_bgr.copy()
    h, w = out.shape[:2]
    k = strength if strength % 2 else strength + 1
    for box in boxes or []:
        x, y, bw, bh = [int(v) for v in box[:4]]
        x1, y1 = max(0, x), max(0, y)
        x2, y2 = min(w, x + bw), min(h, y + bh)
        if x2 - x1 < 4 or y2 - y1 < 4:
            continue
        roi = out[y1:y2, x1:x2]
        out[y1:y2, x1:x2] = cv2.GaussianBlur(roi, (k, k), 0)
    return out


def privacy_blur(img_bgr, blur_faces=True, blur_plates=True):
    """Blur faces (YuNet) + plate-like rectangles for public demos.

    Plate detection is an experimental contour heuristic (bright
    wide rectangles in the lower half) — documented as such; it can
    miss plates and occasionally blur signs. Face blur is reliable.
    Detection itself always runs on the original image; this is
    applied only to displayed/exported copies when enabled.
    """
    boxes = []
    if blur_faces:
        try:
            from multi_rider import face_boxes
            boxes += [f[:4] for f in face_boxes(img_bgr, conf=0.5)]
        except Exception:
            logger.exception("privacy face blur detection failed")
    if blur_plates:
        try:
            gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
            edges = cv2.Canny(cv2.bilateralFilter(gray, 9, 75, 75), 60, 180)
            contours, _ = cv2.findContours(
                edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            h, w = img_bgr.shape[:2]
            for c in contours:
                x, y, bw, bh = cv2.boundingRect(c)
                if (y > h * 0.35 and 2.2 < bw / max(bh, 1) < 6.5
                        and 0.06 * w < bw < 0.45 * w and bh > 14):
                    boxes.append((x, y, bw, bh))
        except Exception:
            logger.exception("privacy plate blur heuristic failed")
    return blur_boxes(img_bgr, boxes)
