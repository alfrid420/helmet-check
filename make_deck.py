"""Build HelmetCheck pitch deck PPTX (dark + orange theme)."""
import os

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.util import Inches, Pt

BASE = os.path.dirname(os.path.abspath(__file__))
BG = RGBColor(0x0B, 0x12, 0x20)
ORANGE = RGBColor(0xFF, 0x7A, 0x18)
WHITE = RGBColor(0xEE, 0xF4, 0xFF)
MUTED = RGBColor(0xC7, 0xD6, 0xF2)

prs = Presentation()
prs.slide_width, prs.slide_height = Inches(13.33), Inches(7.5)
BLANK = prs.slide_layouts[6]


def slide(title, lines, image=None, size=24):
    s = prs.slides.add_slide(BLANK)
    s.background.fill.solid()
    s.background.fill.fore_color.rgb = BG
    box = s.shapes.add_textbox(Inches(0.6), Inches(0.4), Inches(7.2), Inches(1))
    tf = box.text_frame; tf.word_wrap = True
    p = tf.paragraphs[0]; p.text = title
    p.font.size, p.font.bold, p.font.color.rgb = Pt(40), True, ORANGE
    box = s.shapes.add_textbox(Inches(0.6), Inches(1.7), Inches(7.2), Inches(5.4))
    tf = box.text_frame; tf.word_wrap = True
    for i, line in enumerate(lines):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.text = line
        p.font.size, p.font.color.rgb = Pt(size), WHITE
        p.space_after = Pt(14 if size >= 24 else 8)
    if image and os.path.exists(image):
        s.shapes.add_picture(image, Inches(8.1), Inches(0.6),
                             width=Inches(4.6), height=Inches(6.3))
    return s


slide("🪖 HelmetCheck", [
    "One photo. One answer:",
    "is the rider wearing a helmet?",
    "",
    "Road Safety Hackathon 2027",
    "Monu Mishra",
], os.path.join(BASE, "screenshots_verdict.png"))

slide("The problem", [
    "• Head injury is the top killer in two-wheeler crashes",
    "• Helmet = 42% lower death risk (WHO)",
    "• Helmet = 69% lower head-injury risk (WHO)",
    "• Manual checking at every signal does not scale",
    "• Cameras already watch the road — teach them to check",
])

slide("The solution", [
    "• LIVE camera: HD back camera streams, every",
    "  rider boxed green/red on the video itself",
    "  (no photo to take; verdict confirmed across",
    "  frames so objects are not misread as riders)",
    "• Photo or video upload also works",
    "• Group photo: every rider found + checked",
    "• Instant verdict: Helmet ✅ / No Helmet 🚨",
    "• Calibrated confidence + honest unsure warning",
    "• Heatmap shows where the model looked",
    "• Review dashboard: safety score /100,",
    "  timestamped violation evidence PDF,",
    "  CSV audit + shareable report card",
    "• Night-mode enhancement for dark photos",
    "• Runs on CPU, no GPU — judges can test it live",
], os.path.join(BASE, "screenshots_live.png"), 19)

slide("Only 3 new additions", [
    "Quality over feature count (Riders theme):",
    "1. Triple-riding review flag — 3+ riders",
    "   on one motorcycle = purple outline.",
    "   Human review, NOT auto-challan.",
    "2. Hindi / Telugu / English voice alert",
    "   — tap to play, browser speech.",
    "   Needs Review never says \u201csafe\u201d.",
    "3. One-tap Judge Demo tab (first tab):",
    "   group sample \u2192 no-motorcycle",
    "   Needs Review \u2192 voice alert.",
    "NOT added: strap/quality, child age,",
    "speed/wrong-side, impact calculator,",
    "map, offline \u2014 no labels/calibration,",
    "so we did not fake them.",
], os.path.join(BASE, "screenshots_judge_demo_run.png"), 18)

slide("How it works", [
    "1. Find every rider: YOLO11 ensemble +",
    "   YuNet face detection (face-only misses",
    "   helmeted riders — so we use both)",
    "2. MobileNetV2 transfer learning",
    "   → frozen, 1280 pooled features",
    "3. SVM classifier on those features",
    "   → threshold + calibration by 5-fold CV",
    "4. Occlusion heatmap for explainability",
], os.path.join(BASE, "samples", "helmet_1_heatmap.jpg"))

slide("Real results (held-out)", [
    "• Test accuracy: 95.4%  (v1 was 90.9%)",
    "• Balanced accuracy: 95.7% · AUC 0.988",
    "• 583 held-out head crops, never trained on",
    "• No-helmet recall: 96.2% (76/79 caught)",
    "• Helmet recall: 95.2% (480/504)",
    "• Confusion: TP 480 · TN 76 · FP 3 · FN 24",
    "",
    "Multi-rider: 81.0% heads found,",
    "93.3% matched riders correct (86 group photos)",
    "• 65 tests passed",
], os.path.join(BASE, "screenshots_multi.png"), 20)

slide("Future + closing", [
    "• Improve multi-rider recall (fine-tune)",
    "• Number-plate reading (human-verified)",
    "• Only with labels/calibration: strap,",
    "  speed, wrong-side — not faked today",
    "• Rain / Indian traffic fine-tune",
    "  (night enhancement already shipped)",
    "",
    "HelmetCheck — one photo, one answer,",
    "safer roads. Thank you!",
], os.path.join(BASE, "samples", "helmet_1.jpg"))

out = os.path.join(BASE, "HelmetCheck_Pitch_Deck.pptx")
prs.save(out)
print(out)
