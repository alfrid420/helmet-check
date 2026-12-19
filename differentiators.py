"""Judge-facing differentiators built only on signals we already have.

Honesty rules:
- Triple-riding = >=3 associated riders grouped on one motorcycle
  box. It is a review flag, not an automatic challan.
- No strap/quality, speed or wrong-side claims: we have no labels
  or camera calibration for those, so we do not fake them.
"""
import cv2

VOICE_ALERTS = {
    "English": {
        "lang": "en-IN",
        "no_helmet": "Warning. Rider without helmet detected. "
                     "Please wear a helmet.",
        "triple": "Warning. Triple riding detected. "
                  "Please stop safely.",
        "safe": "All riders wearing helmets. Thank you.",
        "review": "Rider needs review. Please check manually.",
    },
    "Hindi": {
        "lang": "hi-IN",
        "no_helmet": "चेतावनी। बिना हेलमेट वाला सवार मिला है। "
                     "कृपया हेलमेट पहनें।",
        "triple": "चेतावनी। एक बाइक पर तीन सवार मिले हैं। "
                  "कृपया सुरक्षित रुकें।",
        "safe": "सभी सवारों ने हेलमेट पहना है। धन्यवाद।",
        "review": "सवार की जांच जरूरी है। कृपया खुद देखें।",
    },
    "Telugu": {
        "lang": "te-IN",
        "no_helmet": "హెచ్చరిక. హెల్మెట్ లేని రైడర్ కనిపించాడు. "
                     "దయచేసి హెల్మెట్ ధరించండి.",
        "triple": "హెచ్చరిక. ఒక బైక్‌పై ముగ్గురు ప్రయాణిస్తున్నారు. "
                  "దయచేసి సురక్షితంగా ఆగండి.",
        "safe": "అందరు రైడర్లు హెల్మెట్ ధరించారు. ధన్యవాదాలు.",
        "review": "రైడర్‌ను తనిఖీ చేయాలి. దయచేసి మాన్యువల్‌గా చూడండి.",
    },
}


def _iou(a, b):
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2 = min(a[0] + a[2], b[0] + b[2])
    y2 = min(a[1] + a[3], b[1] + b[3])
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    union = a[2] * a[3] + b[2] * b[3] - inter
    return inter / union if union else 0.0


def group_by_motorcycle(riders):
    """Cluster associated riders by overlapping motorcycle boxes.

    Ensemble detectors can return slightly different boxes for the
    same bike, so grouping is by IoU >= 0.35, not exact equality.
    Returns [{motorcycle_box, riders:[...]}] for associated only.
    """
    groups = []
    for rider in riders or []:
        if not rider.get("on_motorcycle"):
            continue
        box = rider.get("motorcycle_box")
        if not box:
            continue
        group = next((g for g in groups
                      if _iou(box, g["motorcycle_box"]) >= 0.35), None)
        if group is None:
            group = {"motorcycle_box": list(box), "riders": []}
            groups.append(group)
        group["riders"].append(rider)
    return groups


def scene_alerts(riders):
    """Review flags from one analysed scene.

    Returns list of dicts {kind, message, rider_indexes,
    motorcycle_box}. Kind: triple_riding.
    It does not change a rider's helmet state or creates a
    violation by itself.
    """
    alerts = []
    for group in group_by_motorcycle(riders):
        members = group["riders"]
        indexes = [r.get("index") for r in members]
        if len(members) >= 3:
            alerts.append({
                "kind": "triple_riding",
                "message": f"Triple riding: {len(members)} riders "
                           "on one motorcycle — human review flag.",
                "rider_indexes": indexes,
                "motorcycle_box": group["motorcycle_box"],
            })
    return alerts


def annotate_scene(img_bgr, alerts):
    """Draw purple motorcycle outlines for scene-level flags."""
    out = img_bgr.copy()
    for alert in alerts or []:
        x, y, w, h = [int(v) for v in alert["motorcycle_box"]]
        label = "TRIPLE RIDING - REVIEW"
        cv2.rectangle(out, (x, y), (x + w, y + h), (255, 0, 255), 3)
        cv2.putText(out, label, (x + 4, max(22, y - 8)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 0, 255),
                    2, cv2.LINE_AA)
    return out


def alert_kind_for(riders, alerts):
    """Which voice alert fits this scene, most serious first."""
    kinds = {a["kind"] for a in alerts or []}
    if "triple_riding" in kinds:
        return "triple"
    if any(r.get("state") == "No Helmet" for r in riders or []):
        return "no_helmet"
    if not riders or any(r.get("state") == "Needs Review"
                         for r in riders):
        return "review"  # never claim safe when undecided
    return "safe"


def voice_alert(language, kind):
    """(text, BCP-47 lang) for browser speechSynthesis."""
    pack = VOICE_ALERTS.get(language, VOICE_ALERTS["English"])
    return pack.get(kind, pack["safe"]), pack["lang"]


