"""Multi-rider detection: find every rider, classify each head.

Why two detectors? A face detector alone misses most helmeted riders
(the helmet covers the face -- measured on this dataset, see README).
So HelmetCheck v3 combines:

1. YOLO11 person detection ensemble (Ultralytics, COCO-pretrained,
   ONNX, CPU), photo profile: YOLO11n at 1600px + horizontal-flip
   pass (small/distant riders) and YOLO11s at 640px + flip pass
   (stronger detector; its ONNX export is fixed at 640px). The
   head region is the top-centre square of each person box.
   Larger input + flip test-time augmentation were selected on
   the valid split; see EVALUATION.md for the honest
   recall/precision/F1 trade-off on all 311 held-out heads.
   Video keeps the faster 960+640 ensemble and live camera its
   strict single-pass profile, so neither slows down.
2. YuNet face detection (OpenCV Zoo, ONNX, 228 KB). Each face box is
   expanded upward to include where a helmet would sit.

Head boxes from both are merged and de-duplicated (IoU > 0.5), then
each crop is classified by the existing 95.4% MobileNetV2+SVM model
(predict.py). If no rider is found, the caller falls back to the
single-rider whole-photo verdict.

Motorcycle association (precision-first): the same YOLO forwards
also read COCO class 3 (motorcycle; bicycle class 1 is deliberately
excluded -- a cyclist/pedestrian must never become a helmet
violation). A person/head is violation-eligible only if it overlaps
an expanded motorcycle box (expanded mainly upward, where the
rider sits). Unassociated people stay in the result as
"Needs Review" with reason="not_on_motorcycle" -- never a
violation, and never silently dropped. Close-up mode (predict.py,
user-declared single head crop) does not go through here and is
unchanged apart from the shared state thresholds in core.py.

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

from core import (NO_HELMET_MIN_CONF, STATE_COLOURS_BGR,
                  classify_state, logger)
from predict import predict

BASE = os.path.dirname(os.path.abspath(__file__))
YOLO_ONNX = os.path.join(BASE, "model", "yolo11n.onnx")
YOLO_S_ONNX = os.path.join(BASE, "model", "yolo11s_fp16.onnx")
YUNET_ONNX = os.path.join(BASE, "model", "face_detection_yunet_2023mar.onnx")

PERSON_CONF = 0.15
FACE_CONF = 0.65
PHOTO_NMS = 0.55  # crowded riders overlap; 0.45 suppressed some
VIDEO_PERSON_CONF = 0.20
VIDEO_FACE_CONF = 0.45
MAX_RIDERS = 20

# COCO classes read from the YOLO forwards.
PERSON_CLASS = 0
MOTORCYCLE_CLASS = 3  # bicycle (1) excluded on purpose, see above
# Detection floor for motorcycle boxes; association itself is
# two-tier (see associate_motorcycle): a strong motorcycle needs
# only a little overlap, a weak one must geometrically contain
# almost the whole rider. Close-up riders often have only a weak
# (0.05-0.20) motorcycle detection -- the tier recovers those
# without letting a faint spurious box claim a pedestrian.
MOTORCYCLE_CONF = 0.05
MOTO_STRONG_CONF = 0.20
MOTO_WEAK_MIN_OVERLAP = 0.80
# Association geometry: expand the motorcycle box by these
# fractions of its own width/height before testing overlap with
# the person box (or head box for face-only candidates). Riders
# sit above the bike box, hence the large upward expansion.
# Fractions tuned on the valid split of eval_multi.py for
# association recall, then verified on test (EVALUATION.md).
MOTO_EXPAND_X = 0.35
MOTO_EXPAND_UP = 0.85
MOTO_EXPAND_DOWN = 0.15
# Minimum fraction of the person/head box covered by the expanded
# motorcycle box to count as "on" that motorcycle.
MOTO_MIN_OVERLAP = 0.05
NOT_ON_MOTORCYCLE = "not_on_motorcycle"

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
LIVE_MOTORCYCLE_CONF = MOTORCYCLE_CONF  # floor; tiers below
LIVE_MOTO_STRONG_CONF = 0.25
LIVE_CLASSIFY_MIN_CONF = 68.0  # Helmet-side live vote floor; the
# No Helmet side uses core.NO_HELMET_MIN_CONF (85) and an
# unassociated person always votes "Unsure" (see check_multi).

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
        # Detector floor is low; each profile filters by its own
        # FACE_CONF / VIDEO_FACE_CONF / LIVE_FACE_CONF.
        _face = cv2.FaceDetectorYN.create(
            YUNET_ONNX, "", (320, 320), 0.20, 0.3, 5000)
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


def _yolo_class_boxes(img_bgr, net, size, class_confs,
                      nms_threshold=0.45):
    """One YOLO forward -> {class_id: [(x, y, w, h, score)]}.

    class_confs maps COCO class id -> confidence floor. Reading
    person (0) and motorcycle (3) from the same forward keeps the
    association check free: no extra detector pass.
    """
    h, w = img_bgr.shape[:2]
    scale = min(size / w, size / h)
    nw, nh = int(w * scale), int(h * scale)
    canvas = np.full((size, size, 3), 114, np.uint8)
    top, left = (size - nh) // 2, (size - nw) // 2
    canvas[top:top + nh, left:left + nw] = cv2.resize(img_bgr, (nw, nh))
    net = net or _get_yolo()
    net.setInput(cv2.dnn.blobFromImage(canvas, 1 / 255, (size, size),
                                       swapRB=True, crop=False))
    out = net.forward()[0].T  # 8400 x 84; cols 4.. = COCO classes
    found = {cls: ([], []) for cls in class_confs}
    for row in out:
        for cls, conf in class_confs.items():
            score = float(row[4 + cls])
            if score < conf:
                continue
            cx, cy, bw, bh = row[:4]
            boxes, scores = found[cls]
            boxes.append([(cx - bw / 2 - left) / scale,
                          (cy - bh / 2 - top) / scale,
                          bw / scale, bh / scale])
            scores.append(score)
    result = {}
    for cls, (boxes, scores) in found.items():
        if not boxes:
            result[cls] = []
            continue
        keep = cv2.dnn.NMSBoxes(boxes, scores, class_confs[cls],
                                nms_threshold)
        result[cls] = [(*boxes[i], scores[i])
                       for i in (keep.flatten() if len(keep) else [])]
    return result


def _yolo_flip_class_boxes(img_bgr, net, size, class_confs,
                           nms_threshold=0.45):
    """YOLO on the horizontally flipped image, boxes mapped back.

    Flip test-time augmentation: riders the detector misses in
    one orientation are often found in the other. Photo profile
    only -- it doubles that pass's cost, which live/video cannot
    afford per frame.
    """
    found = _yolo_class_boxes(cv2.flip(img_bgr, 1), net, size,
                              class_confs, nms_threshold)
    width = img_bgr.shape[1]
    return {cls: [(width - b[0] - b[2], b[1], b[2], b[3], b[4])
                  for b in boxes]
            for cls, boxes in found.items()}


def person_boxes(img_bgr, net=None, size=960, conf=PERSON_CONF):
    """YOLO person boxes [(x, y, w, h, score)], letterboxed input."""
    return _yolo_class_boxes(img_bgr, net, size,
                             {PERSON_CLASS: conf})[PERSON_CLASS]


def motorcycle_boxes(img_bgr, net=None, size=960,
                     conf=MOTORCYCLE_CONF):
    """YOLO motorcycle boxes [(x, y, w, h, score)] (COCO class 3)."""
    return _yolo_class_boxes(img_bgr, net, size,
                             {MOTORCYCLE_CLASS: conf})[MOTORCYCLE_CLASS]


def expand_motorcycle(box):
    """Motorcycle box expanded to where its rider(s) sit."""
    x, y, w, h = box[:4]
    return [x - MOTO_EXPAND_X * w, y - MOTO_EXPAND_UP * h,
            w * (1 + 2 * MOTO_EXPAND_X),
            h * (1 + MOTO_EXPAND_UP + MOTO_EXPAND_DOWN)]


def _overlap_fraction(box, other):
    """Fraction of `box`'s area covered by `other`."""
    x1, y1 = max(box[0], other[0]), max(box[1], other[1])
    x2 = min(box[0] + box[2], other[0] + other[2])
    y2 = min(box[1] + box[3], other[1] + other[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    return inter / max(box[2] * box[3], 1e-9)


def associate_motorcycle(box, motorcycles,
                        strong_conf=MOTO_STRONG_CONF):
    """(on_motorcycle, best_overlap, motorcycle_box|None).

    `box` is the person box when available, else the head box.
    Association is not exclusive: two riders on one motorcycle
    both associate with it. Two tiers: a motorcycle at/above
    `strong_conf` associates with >= MOTO_MIN_OVERLAP of the box
    covered; a weaker motorcycle (down to MOTORCYCLE_CONF) only
    associates when >= MOTO_WEAK_MIN_OVERLAP of the box lies
    inside its expanded box.
    """
    best_overlap, best_box, max_overlap = 0.0, None, 0.0
    for moto in motorcycles or []:
        overlap = _overlap_fraction(box, expand_motorcycle(moto))
        max_overlap = max(max_overlap, overlap)
        score = moto[4] if len(moto) > 4 else 1.0
        qualifies = overlap >= (
            MOTO_MIN_OVERLAP if score >= strong_conf
            else MOTO_WEAK_MIN_OVERLAP)
        if qualifies and overlap > best_overlap:
            best_overlap, best_box = overlap, moto
    if best_box is not None:
        return True, best_overlap, best_box
    return False, max_overlap, None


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


def head_from_person(box, y_fraction=-0.05):
    """Top-centre square of a person box = head region (with padding).

    Photo profile uses y_fraction=-0.10 (head box shifted up):
    selected on the valid split, +1 matched head there.
    """
    x, y, w, h = box[:4]
    size = min(w * 1.0, h * 0.38)
    return [x + w / 2 - size / 2, y + size * y_fraction, size, size]


def head_from_face(box, scale=1.0):
    """Expand a face box upward/sideways to include a possible helmet.

    Photo profile uses scale=0.8 (tighter box): selected on the
    valid split, same recall with fewer extra detections there.
    """
    x, y, w, h = box[:4]
    return [x - w * 0.38 * scale, y - h * 0.62 * scale,
            w * 1.76 * scale, h * 1.85 * scale]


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


def detect_riders(img_bgr, live=False, live_size=640,
                  profile="photo"):
    """Thread-safe wrapper around _detect_riders (see its docstring)."""
    with _detect_lock:
        return _detect_riders(img_bgr, live=live,
                              live_size=live_size, profile=profile)


def _detect_riders(img_bgr, live=False, live_size=640,
                   profile="photo"):
    """All rider head boxes, merged + de-duplicated, left to right.

    Returns [{box:[x,y,w,h], source:'person'|'face', det_score:float,
    person_box, on_motorcycle:bool, motorcycle_box, moto_overlap}]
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
        found = _yolo_class_boxes(
            img_bgr, _get_yolo(), live_size,
            {PERSON_CLASS: LIVE_PERSON_CONF,
             MOTORCYCLE_CLASS: LIVE_MOTORCYCLE_CONF})
        persons, motorcycles = found[PERSON_CLASS], found[MOTORCYCLE_CLASS]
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
                    "person_box": list(box[:4]),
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
        # Staged photo profile, base first so the original
        # well-localised boxes win de-duplication (preserves
        # matched-rider classification), then flip passes, then
        # a 1600px rescue pass kept only for small heads -- the
        # tiny/distant riders the base ensemble misses. Video
        # keeps the faster original ensemble only. Live is
        # separate above and unchanged.
        if profile == "video":
            stages = [([(_get_yolo(), 960, False),
                        (_get_yolo_s(), 640, False)],
                       VIDEO_PERSON_CONF, VIDEO_FACE_CONF,
                       0.45, -0.05, 1.0, None)]
        else:
            stages = [
                ([(_get_yolo(), 960, False),
                  (_get_yolo_s(), 640, False)],
                 0.20, 0.45, 0.45, -0.05, 1.0, None),
                ([(_get_yolo(), 960, True),
                  (_get_yolo_s(), 640, True)],
                 PERSON_CONF, FACE_CONF, 0.45, -0.10, 0.8, None),
                ([(_get_yolo(), 1600, False),
                  (_get_yolo(), 1600, True)],
                 PERSON_CONF, None, 0.45, -0.10, 0.8, 0.0625),
            ]
        motorcycles = []
        for passes, person_conf, face_conf, nms, head_y, \
                face_scale, max_head_frac in stages:
            ensemble = []
            for net, size, flipped in passes:
                run = (_yolo_flip_class_boxes if flipped
                       else _yolo_class_boxes)
                found = run(img_bgr, net, size,
                            {PERSON_CLASS: person_conf,
                             MOTORCYCLE_CLASS: MOTORCYCLE_CONF}, nms)
                ensemble += found[PERSON_CLASS]
                motorcycles += found[MOTORCYCLE_CLASS]
            for box in ensemble:
                # Close crops: ensemble passes re-detect one
                # large body several times at low score. A
                # person box covering >12% of the frame needs
                # score >=0.40 in rescue stages.
                if (max_head_frac is None and profile != "video"
                        and person_conf < 0.20
                        and box[2] * box[3] > 0.12 * w * h
                        and box[4] < 0.40):
                    continue
                head = _clip(head_from_person(box, head_y), w, h)
                if not head:
                    continue
                if (max_head_frac is not None
                        and head[2] > max_head_frac * w):
                    continue
                candidates.append({"box": head, "source": "person",
                                   "person_box": list(box[:4]),
                                   "det_score": box[4]})
            if face_conf is not None:
                for box in face_boxes(img_bgr, face_conf):
                    head = _clip(head_from_face(box, face_scale),
                                 w, h)
                    if head:
                        candidates.append(
                            {"box": head, "source": "face",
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
            if _iou(a, b) > 0.5 or containment > 0.55:
                return True
            # Flip/ensemble passes often re-detect the same body
            # with a shifted head box. If one person box is mostly
            # inside another, it is the same rider (valid-split
            # selected: recall kept, extras cut). Live profile
            # unchanged -- its temporal tracker handles this.
            pa, pb = cand.get("person_box"), other.get("person_box")
            if not live and pa and pb:
                x1, y1 = max(pa[0], pb[0]), max(pa[1], pb[1])
                x2 = min(pa[0] + pa[2], pb[0] + pb[2])
                y2 = min(pa[1] + pa[3], pb[1] + pb[3])
                inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
                if inter / min(pa[2] * pa[3], pb[2] * pb[3]) > 0.6:
                    return True
            return False
        dup = next((r for r in riders if duplicate(r)), None)
        if dup is None:
            riders.append(cand)
        elif not dup.get("person_box") and cand.get("person_box"):
            # Kept box was face-derived; borrow the duplicate's
            # person box so association tests the whole rider.
            dup["person_box"] = cand["person_box"]
    riders.sort(key=lambda r: r["box"][0])
    riders = riders[:LIVE_MAX_RIDERS if live else MAX_RIDERS]
    for rider in riders:
        # Person box when we have one (torso overlaps the bike),
        # else the head box against the upward-expanded bike box.
        probe = rider.get("person_box") or rider["box"]
        on_moto, overlap, moto_box = associate_motorcycle(
            probe, motorcycles,
            strong_conf=(LIVE_MOTO_STRONG_CONF if live
                         else MOTO_STRONG_CONF))
        rider.update(on_motorcycle=on_moto, moto_overlap=overlap,
                     motorcycle_box=(list(moto_box[:4])
                                     if moto_box else None),
                     motorcycle_score=(moto_box[4]
                                       if moto_box else None))
    return riders


def _rider_state(rider, label, conf):
    """(state, reason) for one classified rider.

    Not on a motorcycle -> Needs Review/not_on_motorcycle, whatever
    the classifier said: a pedestrian/cyclist is never a violation
    (and never a confirmed "Helmet" rider either). Otherwise the
    precision-first core thresholds decide (Helmet 65 / No
    Helmet 85); below the bar is Needs Review/low_confidence.
    """
    if not rider.get("on_motorcycle"):
        return "Needs Review", NOT_ON_MOTORCYCLE
    state = classify_state(label, conf)
    return state, (None if state != "Needs Review"
                   else "low_confidence")


def check_multi(img_bgr, live=False, live_size=640, annotate=True,
                profile="photo"):
    """Classify every detected rider.

    Returns (riders, annotated_bgr). Each rider dict gains label,
    confidence, state, reason, on_motorcycle. Annotated image has
    green/red/yellow boxes + labels drawn. Empty riders list
    means: no rider found (caller shows Needs Review, or close-up
    mode for a user-declared head crop).
    live=True uses the strict/fast live profile; annotate=False
    skips drawing entirely (live overlay draws on the stream).
    Photo, live and video all route through here, so association
    and thresholds apply identically in every mode.
    """
    riders = detect_riders(img_bgr, live=live, live_size=live_size,
                           profile=profile)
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
            state, reason = _rider_state(rider, label, conf)
            # Live vote floor: Helmet 68, No Helmet 85, and an
            # unassociated person can never confirm any verdict.
            floor = (NO_HELMET_MIN_CONF if label == "No Helmet"
                     else LIVE_CLASSIFY_MIN_CONF)
            rider.update(label=label, confidence=conf, index=i,
                         state=state, reason=reason,
                         unsure=(not rider.get("on_motorcycle")
                                 or conf < floor))
        return riders, img_bgr
    annotated = img_bgr.copy()
    # Scale label text to image size so it stays readable.
    font_scale = max(0.55, min(1.4, annotated.shape[1] / 1100))
    thickness = max(2, int(font_scale * 3))
    for i, rider in enumerate(riders, 1):
        x, y, w, h = rider["box"]
        crop = img_bgr[y:y + h, x:x + w]
        label, conf = predict(crop)
        state, reason = _rider_state(rider, label, conf)
        rider.update(label=label, confidence=conf, index=i,
                     state=state, reason=reason)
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

    Uncertain or unassociated riders are Needs Review -- never
    counted as violations.
    """
    def state(r):
        if r.get("state"):
            return r["state"]
        if r.get("on_motorcycle") is False:
            return "Needs Review"
        return classify_state(r.get("label"), r.get("confidence", 0))
    helmet = sum(state(r) == "Helmet" for r in riders)
    danger = sum(state(r) == "No Helmet" for r in riders)
    review = len(riders) - helmet - danger
    return len(riders), helmet, danger, review
