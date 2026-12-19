"""Winning-impact features for HelmetCheck (v6).

1. Violation evidence report (PDF): timestamped photo evidence for
   every flagged no-helmet rider -- the artefact a traffic-police /
   gate-security user actually needs to act on a detection.
2. Safety score: one 0-100 number for a checkpoint / session.
3. Night / low-light enhancement: CLAHE + gamma before detection.
4. Shareable report card (PNG): one image to forward on WhatsApp.

No new dependencies: OpenCV for enhancement, PIL (ships with
Streamlit) for the PDF / share card.
"""
import io

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

# ------------------------------------------------------------------
# Night / low-light enhancement
# ------------------------------------------------------------------

def brightness(img_bgr):
    """Mean brightness 0-255 of a BGR image."""
    return float(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY).mean())


def is_low_light(img_bgr, threshold=85):
    return brightness(img_bgr) < threshold


def enhance_low_light(img_bgr):
    """CLAHE on the L channel + mild gamma lift.

    Lifts shadows (where a dark helmet hides at night) without
    blowing out headlights / street lights. Returns a new BGR image.
    """
    lab = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2LAB)
    l_ch, a_ch, b_ch = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.6, tileGridSize=(8, 8))
    l_ch = clahe.apply(l_ch)
    out = cv2.cvtColor(cv2.merge((l_ch, a_ch, b_ch)), cv2.COLOR_LAB2BGR)
    # gamma < 1 brightens mid-tones/shadows
    table = np.array([((i / 255.0) ** 0.72) * 255 for i in range(256)],
                     dtype=np.uint8)
    return cv2.LUT(out, table)


# ------------------------------------------------------------------
# Safety score
# ------------------------------------------------------------------

def safety_score(history):
    """0-100 checkpoint safety score + grade.

    Transparent formula (judges can audit it):
      score = helmet compliance %  -  2 points per flagged violation
              (penalty capped at 20, floor 0)
    A checkpoint where everyone wears a helmet scores 100/A+.
    """
    total = len(history)
    if total == 0:
        return {"score": None, "grade": "—", "label": "No checks yet",
                "compliance": None, "violations": 0, "uncertain": 0, "total": 0}
    helmet = sum(h["verdict"] == "Helmet" for h in history)
    violations = sum(h["verdict"] == "No Helmet" for h in history)
    uncertain = total - helmet - violations
    decided = helmet + violations
    # Compliance is over DECIDED riders only; Needs Review is not
    # a violation and must not drag the score down.
    compliance = helmet / decided * 100 if decided else 0
    score = max(0, round(compliance - min(20, violations * 2)))
    grade, label = (
        ("A+", "Excellent — model checkpoint") if score >= 95 else
        ("A", "Very safe") if score >= 85 else
        ("B", "Good, keep enforcing") if score >= 70 else
        ("C", "Needs enforcement") if score >= 50 else
        ("D", "High risk — intervene") if score >= 30 else
        ("E", "Critical — immediate action"))
    return {"score": score, "grade": grade, "label": label,
            "compliance": round(compliance, 1),
            "violations": violations, "uncertain": uncertain,
            "total": total}


# ------------------------------------------------------------------
# Evidence PDF + shareable card (PIL, no extra deps)
# ------------------------------------------------------------------

def _font(size, bold=False):
    names = (["DejaVuSans-Bold.ttf", "LiberationSans-Bold.ttf"] if bold
             else ["DejaVuSans.ttf", "LiberationSans-Regular.ttf"])
    for name in names:
        for root in ("/usr/share/fonts/truetype/dejavu/",
                     "/usr/share/fonts/truetype/liberation/"):
            try:
                return ImageFont.truetype(root + name, size)
            except OSError:
                continue
    return ImageFont.load_default()


BG = (10, 18, 34)
ORANGE = (255, 122, 24)
WHITE = (238, 244, 255)
MUTED = (160, 180, 215)
RED = (248, 113, 113)
GREEN = (74, 222, 128)


def _page(w=1240, h=1754):  # A4 @150dpi
    img = Image.new("RGB", (w, h), BG)
    return img, ImageDraw.Draw(img)


def _header(draw, title, subtitle, w=1240):
    draw.rectangle([0, 0, w, 150], fill=(16, 28, 52))
    draw.rectangle([0, 150, w, 158], fill=ORANGE)
    draw.text((60, 34), title, font=_font(52, True), fill=WHITE)
    draw.text((60, 100), subtitle, font=_font(30), fill=MUTED)


def make_evidence_pdf(evidence, history, location=""):
    """evidence: list of dicts {timestamp, source, file, verdict,
    confidence_%, location, image_jpeg(bytes)} for flagged riders.
    Returns PDF bytes: summary page + one page per violation."""
    pages = []
    stats = safety_score(history)

    # ---- summary page ----
    img, d = _page()
    _header(d, "HelmetCheck — Violation Evidence Report",
            "Traffic-police / gate-security safety audit")
    y = 230
    lines = [
        ("Checkpoint / location", location or "Not specified"),
        ("Riders checked", str(stats["total"])),
        ("With helmet", str(stats["total"] - stats["violations"])),
        ("No-helmet violations flagged", str(stats["violations"])),
        ("Helmet compliance",
         f"{stats['compliance']}%" if stats["compliance"] is not None
         else "—"),
        ("Safety score",
         f"{stats['score']}/100  (Grade {stats['grade']} — "
         f"{stats['label']})" if stats["score"] is not None else "—"),
        ("Evidence pages attached", str(len(evidence))),
    ]
    for k, v in lines:
        d.text((60, y), k, font=_font(34), fill=MUTED)
        d.text((640, y), v, font=_font(34, True), fill=WHITE)
        y += 72
    y += 30
    d.text((60, y), "How to use this report", font=_font(40, True),
           fill=ORANGE)
    y += 70
    for line in [
            "Each following page is one flagged rider: photo with",
            "detection boxes, timestamp, location and model confidence.",
            "",
            "IMPORTANT: AI detection is evidence for human review,",
            "not an automatic challan. Verify the photo before any",
            "penalty. Model: MobileNetV2 + SVM, 95.4% held-out",
            "accuracy, 96.2% no-helmet recall (583 held-out crops)."]:
        d.text((60, y), line, font=_font(32), fill=WHITE)
        y += 50
    pages.append(img)

    # ---- one page per violation ----
    for i, ev in enumerate(evidence, 1):
        img, d = _page()
        _header(d, f"Violation #{i} — No Helmet",
                f"{ev['timestamp']}  ·  {ev.get('location') or location or 'Location not specified'}")
        y = 210
        rows = [("Verdict", ev["verdict"]),
                ("Event ID", str(ev.get("event_id", "—"))),
                ("Model confidence", f"{ev['confidence_%']}%"),
                ("Model version", str(ev.get("model_version", "—"))[:44]),
                ("Review status", str(ev.get("review_status",
                                          "pending_human_review"))),
                ("Source", ev["source"]),
                ("File / rider", str(ev["file"])),
                ("Timestamp", f"{ev['timestamp']} {ev.get('timezone','')}"),
                ("Original SHA-256",
                 str(ev.get("original_sha256") or "—")[:32] + "…"),
                ("Annotated SHA-256",
                 str(ev.get("annotated_sha256") or "—")[:32] + "…")]
        for k, v in rows:
            d.text((60, y), k, font=_font(34), fill=MUTED)
            d.text((480, y), v, font=_font(30, True),
                   fill=RED if k == "Verdict" else WHITE)
            y += 52
        y += 14
        try:
            photo = Image.open(io.BytesIO(ev["image_jpeg"])).convert("RGB")
            photo.thumbnail((1120, 760))
            img.paste(photo, ((1240 - photo.width) // 2, y))
            y += photo.height + 30
        except Exception:
            d.text((60, y), "(photo unavailable)", font=_font(32),
                   fill=RED)
            y += 60
        d.text((60, min(y, 1620)),
               "Verify manually before enforcement. HelmetCheck AI.",
               font=_font(28), fill=MUTED)
        pages.append(img)

    buf = io.BytesIO()
    pages[0].save(buf, "PDF", save_all=True, append_images=pages[1:],
                  resolution=150)
    return buf.getvalue()


def make_share_card(history, location=""):
    """1200x630 PNG report card, WhatsApp/LinkedIn friendly."""
    stats = safety_score(history)
    img = Image.new("RGB", (1200, 630), BG)
    d = ImageDraw.Draw(img)
    d.rectangle([0, 0, 1200, 12], fill=ORANGE)
    d.text((60, 50), "HelmetCheck Safety Report",
           font=_font(54, True), fill=WHITE)
    d.text((60, 125), location or "Checkpoint safety audit",
           font=_font(32), fill=MUTED)
    score = stats["score"]
    d.text((60, 210), f"{score}/100" if score is not None else "—",
           font=_font(150, True), fill=ORANGE)
    d.text((60, 400),
           f"Safety score · Grade {stats['grade']} · {stats['label']}",
           font=_font(34, True), fill=WHITE)
    d.text((60, 470),
           f"{stats['total']} riders checked · "
           f"{stats['compliance']}% helmet compliance · "
           f"{stats['violations']} violation(s) flagged",
           font=_font(32), fill=MUTED)
    d.text((60, 545),
           "AI helmet detection · 95.4% accuracy · helmet-check.streamlit.app",
           font=_font(28), fill=MUTED)
    buf = io.BytesIO()
    img.save(buf, "PNG")
    return buf.getvalue()
