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

from predict import predict

BASE = os.path.dirname(os.path.abspath(__file__))
YOLO_ONNX = os.path.join(BASE, "model", "yolo11n.onnx")
YOLO_S_ONNX = os.path.join(BASE, "model", "yolo11s_fp16.onnx")
YUNET_ONNX = os.path.join(BASE, "model", "face_detection_yunet_2023mar.onnx")

PERSON_CONF = 0.20
FACE_CONF = 0.45
MAX_RIDERS = 20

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


def person_boxes(img_bgr, net=None, size=960):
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
        if score < PERSON_CONF:
            continue
        cx, cy, bw, bh = row[:4]
        boxes.append([(cx - bw / 2 - left) / scale,
                      (cy - bh / 2 - top) / scale,
                      bw / scale, bh / scale])
        scores.append(score)
    if not boxes:
        return []
    keep = cv2.dnn.NMSBoxes(boxes, scores, PERSON_CONF, 0.45)
    return [(*boxes[i], scores[i])
            for i in (keep.flatten() if len(keep) else [])]


def face_boxes(img_bgr):
    """YuNet face boxes [(x, y, w, h, score)]."""
    h, w = img_bgr.shape[:2]
    det = _get_face()
    det.setInputSize((w, h))
    _, faces = det.detect(img_bgr)
    if faces is None:
        return []
    return [(*f[:4].tolist(), float(f[14])) for f in faces]


def head_from_person(box):
    """Top-centre square of a person box = head region (with padding)."""
    x, y, w, h = box[:4]
    size = min(w * 1.0, h * 0.38)
    return [x + w / 2 - size / 2, y - size * 0.05, size, size]


def head_from_face(box):
    """Expand a face box upward/sideways to include a possible helmet."""
    x, y, w, h = box[:4]
    return [x - w * 0.38, y - h * 0.62, w * 1.76, h * 1.85]


def detect_riders(img_bgr):
    """Thread-safe wrapper around _detect_riders (see its docstring)."""
    with _detect_lock:
        return _detect_riders(img_bgr)


def _detect_riders(img_bgr):
    """All rider head boxes, merged + de-duplicated, left to right.

    Returns [{box:[x,y,w,h], source:'person'|'face', det_score:float}]
    Person-derived boxes win duplicates (they cover helmeted riders).
    """
    h, w = img_bgr.shape[:2]
    candidates = []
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
    return riders[:MAX_RIDERS]


def check_multi(img_bgr):
    """Classify every detected rider.

    Returns (riders, annotated_bgr). Each rider dict gains label,
    confidence. Annotated image has green/red boxes + labels drawn.
    Empty riders list means: fall back to single-rider verdict.
    """
    riders = detect_riders(img_bgr)
    annotated = img_bgr.copy()
    # Scale label text to image size so it stays readable.
    font_scale = max(0.55, min(1.4, annotated.shape[1] / 1100))
    thickness = max(2, int(font_scale * 3))
    for i, rider in enumerate(riders, 1):
        x, y, w, h = rider["box"]
        crop = img_bgr[y:y + h, x:x + w]
        label, conf = predict(crop)
        rider.update(label=label, confidence=conf, index=i)
        colour = (60, 200, 60) if label == "Helmet" else (40, 40, 230)
        cv2.rectangle(annotated, (x, y), (x + w, y + h), colour, thickness)
        text = f"#{i} {label} {conf:.0f}%"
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
    """(total, helmet_count, no_helmet_count) for UI + dashboard."""
    helmet = sum(r["label"] == "Helmet" for r in riders)
    return len(riders), helmet, len(riders) - helmet
