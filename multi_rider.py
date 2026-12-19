"""Multi-rider detection: find every rider, classify each head.

Why two detectors? A face detector alone misses most helmeted riders
(the helmet covers the face -- measured on this dataset, see README).
So HelmetCheck v3 combines:

1. YOLO11 person detection ensemble (Ultralytics, COCO-pretrained,
   ONNX, CPU): YOLO11n at 960px (catches small/distant riders) +
   YOLO11s at 640px (stronger detector). The head region is the
   top-centre square of each person box. This ensemble lifted
   held-out multi-rider recall from 71.7% to 81.0% (eval_multi.py).
2. YuNet face detection (OpenCV Zoo, ONNX, 228 KB). Each face box is
   expanded upward to include where a helmet would sit.

Head boxes from both are merged and de-duplicated (IoU > 0.5), then
each crop is classified by the existing 95.4% MobileNetV2+SVM model
(predict.py). If no rider is found, the caller falls back to the
single-rider whole-photo verdict.

Model sources (documented for judges):
- model/yolo11n.onnx / model/yolo11s_fp16.onnx -- Ultralytics YOLO11
  ONNX exports, https://github.com/ultralytics/assets (AGPL-3.0);
  yolo11s via Hugging Face mirror Kalray/yolo11
- model/face_detection_yunet_2023mar.onnx -- OpenCV Zoo YuNet,
  https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet
  (MIT)
"""
import os
import threading

import cv2
import numpy as np

from core import STATE_COLOURS_BGR, classify_state, logger
from predict import predict

BASE = os.path.dirname(os.path.abspath(__file__))
YOLO_ONNX = os.path.join(BASE, "model", "yolo11n.onnx")
YOLO_S_ONNX = os.path.join(BASE, "model", "yolo11s_fp16.onnx")
YUNET_ONNX = os.path.join(BASE, "model", "face_detection_yunet_2023mar.onnx")

PERSON_CONF = 0.20
FACE_CONF = 0.45
MAX_RIDERS = 20

# Live camera is a different trade-off from a still photo. A photo
# check can afford the slow ensemble + low thresholds (recall first,
# a human sees the result). Live, a 0.20-confidence "person" is very
# often a chair/door/poster, and the ensemble costs ~0.8 s/frame.
# So live mode uses ONE fast detector (YOLO11n @640, ~0.1 s) with
# strict gates, and live_camera.py additionally requires the same
# rider to be seen consistently across frames before any verdict
# is shown. Photo mode is unchanged (81.0% recall ensemble).
LIVE_PERSON_CONF = 0.35       # candidate floor (see corroboration)
LIVE_PERSON_ALONE_CONF = 0.48  # person alone, no face needed
LIVE_FACE_CONF = 0.75         # candidate floor for faces
LIVE_FACE_ALONE_CONF = 0.82   # face alone, no person needed
LIVE_MAX_RIDERS = 8
LIVE_CLASSIFY_MIN_CONF = 68.0  # below this a live vote is "Unsure"

_yolo = None
_yolo_s = None
_face = None
# OpenCV DNN nets / YuNet are not thread-safe; live-camera inference
# runs in a background thread while photo checks use the main thread.
_detect_lock = threading.Lock()


def _get_yolo():
    global _yolo
    if _yolo is None:
        _yolo = cv2.dnn.readNetFromONNX(YOLO_ONNX)
    return _yolo


def _get_yolo_s():
    global _yolo_s
    if _yolo_s is None:
        _yolo_s = cv2.dnn.readNetFromONNX(YOLO_S_ONNX)
    return _yolo_s


def _get_face():
    global _face
    if _face is None:
        _face = cv2.FaceDetectorYN.create(
            YUNET_ONNX, "", (320, 320), FACE_CONF, 0.3, 5000)
    return _face


def _clip(box, width, height):
    x, y, w, h = box
    x1, y1 = max(0, int(x)), max(0, int(y))
    x2, y2 = min(width, int(x + w)), min(height, int(y + h))
    if x2 - x1 < 16 or y2 - y1 < 16:
        return None
    return [x1, y1, x2 - x1, y2 - y1]


def _iou(a, b):
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2 = min(a[0] + a[2], b[0] + b[2])
    y2 = min(a[1] + a[3], b[1] + b[3])
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    return inter / (a[2] * a[3] + b[2] * b[3] - inter + 1e-9)


def person_boxes(img_bgr, net=None, size=960, conf=PERSON_CONF):
    """YOLO person boxes [(x, y, w, h, score)], letterboxed input."""
    h, w = img_bgr.shape[:2]
    scale = min(size / w, size / h)
    nw, nh = int(w * scale), int(h * scale)
    canvas = np.full((size, size, 3), 114, np.uint8)
    top, left = (size - nh) // 2, (size - nw) // 2
    canvas[top:top + nh, left:left + nw] = cv2.resize(img_bgr, (nw, nh))
    net = net or _get_yolo()
    net.setInput(cv2.dnn.blobFromImage(canvas, 1 / 255, (size, size),
                                       swapRB=True, crop=False))
    out = net.forward()[0].T  # 8400 x 84, class 0 = person
    boxes, scores = [], []
    for row in out:
        score = float(row[4])
        if score < conf:
            continue
        cx, cy, bw, bh = row[:4]
        boxes.append([(cx - bw / 2 - left) / scale,
                      (cy - bh / 2 - top) / scale,
                      bw / scale, bh / scale])
        scores.append(score)
    if not boxes:
        return []
    keep = cv2.dnn.NMSBoxes(boxes, scores, conf, 0.45)
    return [(*boxes[i], scores[i])
            for i in (keep.flatten() if len(keep) else [])]


def face_boxes(img_bgr, conf=FACE_CONF):
    """YuNet face boxes [(x, y, w, h, score)] with score >= conf."""
    h, w = img_bgr.shape[:2]
    det = _get_face()
    det.setInputSize((w, h))
    _, faces = det.detect(img_bgr)
    if faces is None:
        return []
    return [(*f[:4].tolist(), float(f[14])) for f in faces
            if float(f[14]) >= conf]


def head_from_person(box):
    """Top-centre square of a person box = head region (with padding)."""
    x, y, w, h = box[:4]
    size = min(w * 1.0, h * 0.38)
    return [x + w / 2 - size / 2, y - size * 0.05, size, size]


def head_from_face(box):
    """Expand a face box upward/sideways to include a possible helmet."""
    x, y, w, h = box[:4]
    return [x - w * 0.38, y - h * 0.62, w * 1.76, h * 1.85]


def _plausible_person(box, frame_w, frame_h):
    """Reject person boxes that cannot be a rider in this frame.

    Objects misread as people are usually tiny, frame-filling, or
    have a non-human aspect ratio (wide furniture, tall doors).
    A seated rider is roughly as tall as wide; a standing person
    up to ~4x taller than wide. Close-up torso shots are allowed.
    """
    x, y, w, h = box[:4]
    if w < 28 or h < 56:
        return False
    if h < 0.13 * frame_h or w < 0.022 * frame_w:
        return False
    if w > 0.92 * frame_w and h > 0.92 * frame_h:
        return False
    aspect = h / max(w, 1)
    return 0.72 <= aspect <= 4.2


def _plausible_face(box, frame_w, frame_h):
    x, y, w, h = box[:4]
    if w < 24 or h < 24:
        return False
    if w > 0.65 * frame_w or h > 0.75 * frame_h:
        return False
    return 0.5 <= h / max(w, 1) <= 1.7


def _face_corroborates(person_box, faces):
    """(best score, face box) for a face in the person's head zone."""
    x, y, w, h = person_box[:4]
    best, best_box = 0.0, None
    for face in faces:
        fx, fy, fw, fh, score = face
        cx, cy = fx + fw / 2, fy + fh / 2
        if (x - 0.15 * w <= cx <= x + 1.15 * w
                and y - 0.10 * h <= cy <= y + 0.58 * h
                and score > best):
            best, best_box = score, face
    return best, best_box


def detect_riders(img_bgr, live=False, live_size=640):
    """Thread-safe wrapper around _detect_riders (see its docstring)."""
    with _detect_lock:
        return _detect_riders(img_bgr, live=live, live_size=live_size)


def _detect_riders(img_bgr, live=False, live_size=640):
    """All rider head boxes, merged + de-duplicated, left to right.

    Returns [{box:[x,y,w,h], source:'person'|'face', det_score:float}]
    Person-derived boxes win duplicates (they cover helmeted riders).

    live=True: strict + fast profile for the camera stream --
    single YOLO11n pass, high confidence gates, plausibility
    filters, and corroboration: a mid-confidence person needs a
    face in its head zone, a mid-confidence face needs a person.
    This is what stops chairs/doors/posters becoming "riders".
    """
    h, w = img_bgr.shape[:2]
    candidates = []
    if live:
        faces = [f for f in face_boxes(img_bgr, LIVE_FACE_CONF)
                 if _plausible_face(f, w, h)]
        persons = person_boxes(img_bgr, _get_yolo(), live_size,
                               conf=LIVE_PERSON_CONF)
        for box in persons:
            if not _plausible_person(box, w, h):
                continue
            face_score, face_box = _face_corroborates(box, faces)
            if box[4] < LIVE_PERSON_ALONE_CONF and not face_score:
                continue  # weak person, no face: probably an object
            head = _clip(head_from_person(box), w, h)
            if head and head[2] >= 28:
                # Face-derived head crop as an alternative: for
                # close riders it localises the head far better
                # than the top of a torso-sized person box.
                alt = (_clip(head_from_face(face_box), w, h)
                       if face_box else None)
                candidates.append({
                    "box": head, "alt_box": alt, "source": "person",
                    "det_score": box[4], "face_score": face_score,
                    "corroborated": bool(face_score)})
        for box in faces:
            # A face inside an accepted person is already covered;
            # a standalone face must be very confident (close rider).
            if box[4] < LIVE_FACE_ALONE_CONF:
                continue
            head = _clip(head_from_face(box), w, h)
            if head and head[2] >= 28:
                candidates.append({
                    "box": head, "source": "face",
                    "det_score": box[4], "face_score": box[4],
                    "corroborated": False})
        # Strongest evidence first, so de-dup keeps the best box.
        candidates.sort(key=lambda c: (c["corroborated"],
                                       c["det_score"]), reverse=True)
    else:
        # Ensemble: nano at 960px + small at 640px, merged below.
        ensemble = (person_boxes(img_bgr, _get_yolo(), 960)
                    + person_boxes(img_bgr, _get_yolo_s(), 640))
        for box in ensemble:
            head = _clip(head_from_person(box), w, h)
            if head:
                candidates.append({"box": head, "source": "person",
                                   "det_score": box[4]})
        for box in face_boxes(img_bgr):
            head = _clip(head_from_face(box), w, h)
            if head:
                candidates.append({"box": head, "source": "face",
                                   "det_score": box[4]})
    riders = []
    for cand in candidates:
        # Duplicate = high IoU, or one box mostly inside the other
        # (face box nested in a person head box for the same rider).
        def duplicate(other):
            a, b = cand["box"], other["box"]
            x1, y1 = max(a[0], b[0]), max(a[1], b[1])
            x2 = min(a[0] + a[2], b[0] + b[2])
            y2 = min(a[1] + a[3], b[1] + b[3])
            inter = max(0, x2 - x1) * max(0, y2 - y1)
            containment = inter / min(a[2] * a[3], b[2] * b[3])
            return _iou(a, b) > 0.5 or containment > 0.55
        if all(not duplicate(r) for r in riders):
            riders.append(cand)
    riders.sort(key=lambda r: r["box"][0])
    return riders[:LIVE_MAX_RIDERS if live else MAX_RIDERS]


def check_multi(img_bgr, live=False, live_size=640, annotate=True):
    """Classify every detected rider.

    Returns (riders, annotated_bgr). Each rider dict gains label,
    confidence. Annotated image has green/red boxes + labels drawn.
    Empty riders list means: fall back to single-rider verdict.
    live=True uses the strict/fast live profile; annotate=False
    skips drawing entirely (live overlay draws on the stream).
    """
    riders = detect_riders(img_bgr, live=live, live_size=live_size)
    if not annotate:
        for i, rider in enumerate(riders, 1):
            x, y, w, h = rider["box"]
            label, conf = predict(img_bgr[y:y + h, x:x + w])
            alt = rider.get("alt_box")
            if alt:
                ax, ay, aw, ah = alt
                alt_label, alt_conf = predict(
                    img_bgr[ay:ay + ah, ax:ax + aw])
                if alt_conf > conf:
                    label, conf = alt_label, alt_conf
                    rider["box"] = alt
            rider.update(label=label, confidence=conf, index=i,
                         state=classify_state(label, conf),
                         unsure=conf < LIVE_CLASSIFY_MIN_CONF)
        return riders, img_bgr
    annotated = img_bgr.copy()
    # Scale label text to image size so it stays readable.
    font_scale = max(0.55, min(1.4, annotated.shape[1] / 1100))
    thickness = max(2, int(font_scale * 3))
    for i, rider in enumerate(riders, 1):
        x, y, w, h = rider["box"]
        crop = img_bgr[y:y + h, x:x + w]
        label, conf = predict(crop)
        state = classify_state(label, conf)
        rider.update(label=label, confidence=conf, index=i, state=state)
        colour = STATE_COLOURS_BGR[state]
        cv2.rectangle(annotated, (x, y), (x + w, y + h), colour, thickness)
        text = f"#{i} {state} {conf:.0f}%"
        (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX,
                                      font_scale, thickness)
        ty = max(th + 8, y)
        cv2.rectangle(annotated, (x, ty - th - 8), (x + tw + 10, ty + 4),
                      colour, -1)
        cv2.putText(annotated, text, (x + 5, ty - 2),
                    cv2.FONT_HERSHEY_SIMPLEX, font_scale,
                    (255, 255, 255), thickness, cv2.LINE_AA)
    return riders, annotated


def summarise(riders):
    """(total, helmet, no_helmet, needs_review).

    Uncertain riders are Needs Review -- never counted as violations.
    """
    def state(r):
        return r.get("state") or classify_state(
            r.get("label"), r.get("confidence", 0))
    helmet = sum(state(r) == "Helmet" for r in riders)
    danger = sum(state(r) == "No Helmet" for r in riders)
    review = len(riders) - helmet - danger
    return len(riders), helmet, danger, review
