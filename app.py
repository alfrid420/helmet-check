"""HelmetCheck — Road Safety Hackathon 2027. Run: streamlit run app.py

Light, clean, professional UI (Monu reference, Dec 19 2026):
top bar with logo / How it works / Try live demo, hero "Every
rider checked." with orange Run-demo button, Check your own
photo, Photo/Live camera/Video segmented control, and a real
sample-result card. Report/dashboard, details, voice alert and
options live behind More or collapsed boxes. All features work.

Model: frozen MobileNetV2 pooled features + RBF SVM,
95.4% held-out accuracy, 96.2% no-helmet recall.
"""
import base64
import csv
import hashlib
import io
import json
import os
import tempfile
import time
from datetime import datetime

import cv2
import numpy as np
import streamlit as st

from core import (MODEL_VERSION, logger, privacy_blur,
                  validate_image_bytes, validate_models,
                  validate_video_bytes)
from differentiators import (alert_kind_for, annotate_scene,
                             scene_alerts, voice_alert)
from dashboard import (checkpoint_comparison, compliance_by_hour,
                       confidence_histogram, counts as dash_counts,
                       filter_history, violations_by_day)
from events import events_to_csv, events_to_json, make_event
from evidence import (brightness, enhance_low_light, is_low_light,
                      make_evidence_pdf, make_share_card, safety_score)
from video_analysis import analyse_video
from heatmap import occlusion_heatmap
from multi_rider import check_multi, summarise
from predict import NO_HELMET_MIN_CONF, UNCERTAIN_BELOW, predict_state

try:
    from streamlit_webrtc import RTCConfiguration, WebRtcMode, webrtc_streamer
    from live_camera import (DEFAULT_QUALITY, QUALITY_PROFILES,
                             LiveHelmetProcessor,
                             apply_encoder_bitrate,
                             media_constraints)
    WEBRTC_AVAILABLE = True
except Exception:  # keep app alive if the component fails to install
    WEBRTC_AVAILABLE = False

BASE = os.path.dirname(os.path.abspath(__file__))
METRICS = json.load(open(os.path.join(BASE, "model", "metrics.json")))
ACC = METRICS["test_accuracy"] * 100
RECALL = METRICS["no_helmet_recall"] * 100

st.set_page_config(page_title="HelmetCheck — AI Helmet Detection",
                   page_icon="HC", layout="wide",
                   initial_sidebar_state="collapsed")

st.markdown("""

<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');
header[data-testid="stHeader"], [data-testid="stToolbar"],
[data-testid="stDecoration"], [data-testid="stStatusWidget"],
#MainMenu, footer {display:none !important; visibility:hidden !important;}
[data-testid="stSidebar"], [data-testid="stSidebarCollapsedControl"] {display:none !important;}
.stApp {background:linear-gradient(180deg,#ffffff 0%,#f7f9fc 55%,#fdf8f1 100%);
  font-family:'Inter',system-ui,sans-serif;}
[data-testid="stMainBlockContainer"], .block-container {
  max-width:1240px !important; padding:.6rem 2rem 1.6rem !important;}
h1,h2,h3,h4 {font-family:'Inter',system-ui,sans-serif; color:#0b1e3a !important;
  letter-spacing:-.02em;}
p,li,label,span,div {color:#334155;}
[data-testid="stCaptionContainer"], .stCaption {color:#64748b !important;}
::selection {background:#ff8a00; color:#fff;}

/* top bar */
.st-key-topbar {border-bottom:1px solid #e8edf3; padding:.55rem 0 .8rem; margin-bottom:.4rem;}
.st-key-topbar [data-testid="stHorizontalBlock"] {flex-wrap:nowrap !important; align-items:center;}
.st-key-topbar [data-testid="stColumn"] {min-width:0 !important;}
.logo {display:flex; align-items:center; gap:11px; font-size:1.55rem; font-weight:800;
  color:#0b1e3a; letter-spacing:-.03em; white-space:nowrap;}
.logo-mark {width:44px; height:44px; border-radius:12px; flex:0 0 44px;
  background:linear-gradient(145deg,#16365f,#0b1e3a); color:#fff;
  display:flex; align-items:center; justify-content:center; font-size:1.25rem;
  box-shadow:0 6px 16px rgba(11,30,58,.22);}
.logo-mark svg {width:27px; height:27px;}

/* buttons: clean rounded, clearly pressable */
.stButton > button, .stDownloadButton > button,
[data-testid="stBaseButton-secondary"], [data-testid="stBaseButton-primary"],
[data-testid="stFileUploaderDropzone"] button,
[data-testid="stCameraInput"] button {
  width:100%; border-radius:14px !important; border:1.5px solid #d7dee8 !important;
  background:#ffffff !important; color:#0b1e3a !important; min-height:52px !important;
  padding:12px 18px !important; font-size:1rem !important; font-weight:700 !important;
  cursor:pointer !important; box-shadow:0 2px 8px rgba(15,35,65,.06) !important;
  transition:transform .1s ease, box-shadow .15s ease, background .15s ease, border-color .15s ease !important;}
.stButton > button p, .stDownloadButton > button p {color:inherit !important; font-weight:700 !important;}
.stButton > button:hover, .stDownloadButton > button:hover {
  border-color:#ff8a00 !important; transform:translateY(-1px);
  box-shadow:0 8px 20px rgba(15,35,65,.12) !important;}
.stButton > button:active, .stDownloadButton > button:active {transform:translateY(1px) !important;}
.stButton > button:focus-visible {outline:3px solid #ffb35c !important; outline-offset:2px !important;}
/* orange primary actions */
.st-key-run-demo .stButton > button, .st-key-try-demo .stButton > button {
  background:linear-gradient(90deg,#ff8a00,#ffa02e) !important; border-color:#ff8a00 !important;
  color:#ffffff !important; box-shadow:0 12px 26px rgba(255,138,0,.35) !important;}
.st-key-run-demo .stButton > button p, .st-key-try-demo .stButton > button p {color:#fff !important;}
.st-key-run-demo .stButton > button {min-height:66px !important; font-size:1.18rem !important; border-radius:16px !important;}
.st-key-run-demo .stButton > button p {font-size:1.18rem !important;}
.st-key-try-demo .stButton > button {min-height:48px !important; border-radius:12px !important;
  background:#fff !important; color:#0b1e3a !important; border-color:#cfd9e6 !important;
  box-shadow:0 2px 8px rgba(15,35,65,.06) !important;}
.st-key-try-demo .stButton > button p {color:#0b1e3a !important;}
.st-key-try-demo .stButton > button:hover {border-color:#ff8a00 !important;}
.st-key-how-link .stButton > button {border-color:transparent !important; box-shadow:none !important;
  background:transparent !important; min-height:48px !important;}
.st-key-how-link .stButton > button:hover {color:#ff8a00 !important; transform:none;}
/* check your own photo: quiet underlined link-button */
.st-key-check-photo .stButton > button {border:none !important; box-shadow:none !important;
  background:transparent !important; text-align:left; justify-content:flex-start;
  min-height:44px !important; padding:8px 2px !important; font-size:1.05rem !important;}
.st-key-check-photo .stButton > button p {text-decoration:underline dotted #94a3b8 2px;
  text-underline-offset:6px; font-size:1.05rem !important;}
.st-key-check-photo .stButton > button:hover {color:#ff8a00 !important; transform:none;}
.st-key-check-photo .stButton > button > div {justify-content:flex-start !important; width:100%;}
.st-key-check-photo .stButton > button p {text-align:left !important;}
/* segmented Photo / Live camera / Video */
.st-key-segmented {background:#fff; border:1.5px solid #e2e8f0; border-radius:16px;
  padding:6px; box-shadow:0 4px 16px rgba(15,35,65,.05); margin-top:1.1rem;}
.st-key-segmented [data-testid="stHorizontalBlock"] {flex-wrap:nowrap !important; gap:4px !important;}
.st-key-segmented [data-testid="stColumn"] {flex:1 1 0 !important; min-width:0 !important;}
.st-key-segmented .stButton > button {border-color:transparent !important; box-shadow:none !important;
  min-height:56px !important; border-radius:12px !important; font-size:1.02rem !important;}
.st-key-segmented .st-key-seg-photo .stButton > button {
  background:#fff3e0 !important; border:1.5px solid #ffd9a8 !important;}
.st-key-segmented .stButton > button:hover {background:#fff7ec !important; transform:none;}
/* quiet back / more / samples */
.st-key-quiet-back .stButton > button, .st-key-more-action .stButton > button,
.st-key-quiet-sample-clear .stButton > button, .st-key-samples .stButton > button {
  background:#fff !important; border:1.5px solid #d7dee8 !important; min-height:50px !important;}
.st-key-more-action {margin-top:1rem;}
.st-key-quiet-back {max-width:190px;}

/* hero */
.st-key-hero {padding:1.35rem 0 .2rem;}
.st-key-hero [data-testid="stHorizontalBlock"] {align-items:center; flex-wrap:nowrap !important;}
.st-key-hero [data-testid="stColumn"] {flex:1 1 0 !important; min-width:0 !important;}
.pill {display:inline-flex; align-items:center; gap:8px; background:#eafaf0;
  border:1.5px solid #b9e8c8; color:#15803d; border-radius:999px;
  padding:7px 16px; font-weight:600; font-size:.95rem; margin-bottom:1.05rem;}
.pill .dot {width:9px; height:9px; border-radius:50%; background:#22c55e;}
.hero-title {font-size:clamp(2.9rem,5vw,4.25rem); font-weight:800; line-height:1.04;
  color:#0b1e3a; letter-spacing:-.035em; margin:0 0 1.2rem;}
.hero-title .period {color:#ff8a00;}
.hero-title .underline {display:block; width:min(310px,72%); height:7px; border-radius:99px;
  background:linear-gradient(90deg,#ffb35c,#ff8a00); margin-top:10px; transform:rotate(-.6deg);}
.hero-sub {font-size:1.22rem; line-height:1.55; color:#475569; max-width:520px; margin-bottom:1.9rem;}
/* sample result card */
.sample-card {background:#fff; border:1.5px solid #e6ebf2; border-radius:22px;
  box-shadow:0 24px 55px rgba(15,35,65,.13); padding:14px 14px 16px;}
.sample-head {display:flex; justify-content:space-between; align-items:center;
  padding:2px 6px 12px; font-weight:700; color:#0b1e3a; font-size:.98rem;}
.sample-head .live-dot {display:inline-block; width:10px; height:10px; border-radius:50%;
  background:#22c55e; margin-right:9px;}
.sample-head .time {white-space:nowrap; background:#f1f5f9; color:#475569; border-radius:999px;
  padding:4px 12px; font-size:.88rem; font-weight:600;}
.sample-img-wrap {position:relative;}
.sample-img-wrap img {width:100%; display:block; border-radius:16px;}
.riders-chip {position:absolute; left:14px; bottom:14px; background:rgba(8,20,38,.78);
  color:#fff; border-radius:10px; padding:8px 14px; font-weight:700; font-size:.95rem;}
.count-row {display:flex; gap:10px; margin-top:14px; flex-wrap:wrap;}
.count-chip {flex:1 1 0; min-width:120px; display:flex; justify-content:space-between; align-items:center;
  border-radius:12px; padding:11px 14px; font-weight:700; font-size:.98rem; border:1.5px solid;}
.count-chip .n {color:#64748b; font-weight:600;}
.chip-green {background:#eafaf0; border-color:#b9e8c8; color:#15803d;}
.chip-red {background:#fef1f1; border-color:#f5c2c2; color:#b91c1c;}
.chip-yellow {background:#fff8e1; border-color:#f2dd9b; color:#92600a;}
/* footer strip */
.footer-strip {border-top:1px solid #e8edf3; margin-top:1.5rem; padding:1.25rem 0 .4rem;
  display:flex; justify-content:center; gap:2.6rem; flex-wrap:wrap;
  color:#475569; font-size:1.02rem;}
.footer-strip b {color:#0b1e3a;}
.footer-strip .sep {width:1px; background:#e2e8f0;}

/* inner views */
.view-title {font-size:2rem; font-weight:800; color:#0b1e3a; margin:.9rem 0 .25rem;}
.view-sub {color:#64748b; font-size:1.02rem; margin-bottom:1.1rem; line-height:1.55;}
.st-key-inner {max-width:840px; margin:0 auto; width:100%;}
[data-testid="stFileUploaderDropzone"] {background:#fff !important;
  border:2px dashed #c3d0e2 !important; border-radius:16px !important; padding:24px 18px !important;}
[data-testid="stFileUploaderDropzone"] * {color:#334155 !important;}
[data-testid="stSelectbox"] [data-baseweb="select"] > div, [data-testid="stTextInput"] input {
  border-radius:12px !important; border:1.5px solid #d7dee8 !important;
  background:#fff !important; min-height:52px !important; color:#0b1e3a !important;}
[data-testid="stExpander"] details {border:1.5px solid #e2e8f0 !important;
  border-radius:14px !important; background:#fff !important; margin-top:14px;}
[data-testid="stExpander"] summary {min-height:54px; padding:14px 16px !important;
  cursor:pointer !important; font-weight:700 !important; color:#0b1e3a !important;}
[data-testid="stRadio"] [role="radiogroup"] label, [data-testid="stCheckbox"] label {
  background:#fff !important; border:1.5px solid #d7dee8 !important; border-radius:12px !important;
  padding:12px 14px !important; margin:0 8px 8px 0 !important; cursor:pointer !important;
  min-height:50px; align-items:center;}
[data-testid="stRadio"] [role="radiogroup"] label:has(input:checked),
[data-testid="stCheckbox"] label:has(input:checked) {border-color:#ff8a00 !important; background:#fff7ec !important;}
[data-testid="stAlert"] {border-radius:14px !important; border:1px solid #f2dd9b !important; background:#fffaf0 !important;}
[data-testid="stAlert"] * {color:#7c5a10 !important;}
[data-testid="stDataFrame"] {border-radius:12px; overflow:hidden; border:1px solid #e2e8f0;}
[data-testid="stImage"] img {border-radius:16px; border:1px solid #e2e8f0;}
[data-testid="stImageCaption"] {color:#64748b !important; text-align:center;}
[data-testid="stCameraInput"] video, [data-testid="stCameraInput"] img {border-radius:16px;}

/* verdict: light pastel */
.verdict {border-radius:18px; padding:22px 20px 18px; text-align:center; margin:14px 0;
  border:1.5px solid;}
.verdict .v-icon {width:48px; height:48px; margin:0 auto 8px; border-radius:50%;
  display:flex; align-items:center; justify-content:center; font-size:1.4rem; font-weight:800;
  background:rgba(255,255,255,.75);}
.verdict .v-label {font-size:1.5rem; font-weight:800; line-height:1.25; color:#0b1e3a;}
.verdict .v-note {font-size:.98rem; margin-top:5px; line-height:1.55; color:#475569;}
.verdict .v-meta {display:flex; justify-content:center; gap:10px; flex-wrap:wrap; margin-top:14px;}
.v-chip {background:#fff; border:1px solid #e2e8f0; border-radius:999px;
  padding:6px 15px; font-size:.9rem; font-weight:700; color:#334155;}
.conf-track {height:10px; border-radius:99px; background:rgba(15,35,65,.09);
  overflow:hidden; margin-top:16px;}
.conf-fill {height:100%; border-radius:99px;}
.safe {background:#eafaf0; border-color:#b9e8c8;} .safe .conf-fill {background:#22c55e;}
.safe .v-icon {color:#15803d;}
.danger {background:#fef1f1; border-color:#f5c2c2;} .danger .conf-fill {background:#ef4444;}
.danger .v-icon {color:#b91c1c;}
.unsure {background:#fff8e1; border-color:#f2dd9b;} .unsure .conf-fill {background:#f5b301;}
.unsure .v-icon {color:#92600a;}

/* cards / steps */
.stats {display:grid; grid-template-columns:repeat(2,1fr); gap:12px; margin:12px 0;}
.card {background:#fff; border:1.5px solid #e6ebf2; border-radius:16px;
  padding:18px 14px; text-align:center; box-shadow:0 4px 14px rgba(15,35,65,.04);}
.card .icon {font-size:.72rem; font-weight:700; letter-spacing:.14em; color:#94a3b8; margin-bottom:8px;}
.card .big {font-size:2rem; font-weight:800; line-height:1; color:#0b1e3a;}
.card .small {font-size:.9rem; color:#64748b; margin-top:8px; line-height:1.45;}
.step {background:#fff; border:1.5px solid #e6ebf2; border-radius:16px; padding:18px; margin-bottom:12px;}
.step .num {width:32px; height:32px; border-radius:10px; display:flex; align-items:center;
  justify-content:center; font-weight:800; color:#fff; background:#ff8a00; margin-bottom:12px;}
.step h4 {margin:0 0 6px; font-size:1.02rem;}
.step p {margin:0; font-size:.94rem; line-height:1.6; color:#64748b;}
.footer {margin-top:28px; text-align:center; color:#94a3b8; font-size:.9rem; line-height:1.7;}
.footer b {color:#0b1e3a;}
hr {border-color:#e8edf3 !important;}

@media (max-width: 860px) {
  [data-testid="stMainBlockContainer"], .block-container {padding:.4rem 1rem 1.4rem !important;}
  .st-key-hero {padding:1.3rem 0 .4rem;}
  .st-key-hero [data-testid="stHorizontalBlock"] {flex-direction:column !important; gap:1.8rem !important;}
  .st-key-hero [data-testid="stColumn"] {width:100% !important; flex:1 1 auto !important;}
  .hero-title {font-size:2.75rem;}
  .hero-sub {font-size:1.08rem;}
  .logo {font-size:1.25rem;} .logo-mark {width:38px; height:38px; flex-basis:38px;}
  .st-key-how-link {display:none;}
  .st-key-topbar [data-testid="stColumn"]:nth-child(2),
  .st-key-topbar [data-testid="stColumn"]:nth-child(3) {display:none !important;}
  .st-key-topbar [data-testid="stColumn"]:nth-child(4) {
    flex:0 0 148px !important; margin-left:auto;}
  .st-key-topbar .stButton > button p {white-space:nowrap !important;}
  .st-key-segmented .stButton > button {padding:10px 4px !important; font-size:.92rem !important;}
  .st-key-segmented [data-testid="stHorizontalBlock"],
  .st-key-topbar [data-testid="stHorizontalBlock"] {flex-direction:row !important;}
  .sample-head {font-size:.88rem;}
  .footer-strip {gap:1rem; font-size:.95rem; text-align:center;}
  .footer-strip .sep {display:none;}
  .verdict .v-label {font-size:1.3rem;}
  [data-testid="stRadio"] [role="radiogroup"] label,
  [data-testid="stCheckbox"] label {width:100%; margin-right:0 !important;}
}
@media (prefers-reduced-motion: reduce) {*, *::before, *::after {transition-duration:.01ms !important;}}
</style>

""", unsafe_allow_html=True)

_missing_models = validate_models()

# ---- session state ----
if "history" not in st.session_state:
    st.session_state.history = []   # session checks for the report
if "evidence" not in st.session_state:
    st.session_state.evidence = []  # flagged riders + photo evidence
if "view" not in st.session_state:
    st.session_state.view = "home"
if "_verdict_cache" not in st.session_state:
    st.session_state._verdict_cache = {}


def go(view):
    st.session_state.view = view


def back_button():
    with st.container(key="quiet-back"):
        st.button("← Back", key="back_btn", on_click=go, args=("home",),
                  use_container_width=True)


def record(source, name, label, conf, location=""):
    now = datetime.now()
    st.session_state.history.append({
        "time": now.strftime("%H:%M:%S"),
        "timestamp": now.strftime("%Y-%m-%d %H:%M:%S"),
        "source": source, "location": location or "Not specified",
        "file": name, "verdict": label, "state": label,
        "confidence_%": round(conf, 1)})


def _jpeg(img_bgr):
    ok, buf = cv2.imencode(".jpg", img_bgr,
                           [cv2.IMWRITE_JPEG_QUALITY, 88])
    return buf.tobytes() if ok else None


def capture_evidence(source, name, conf, annotated, location="",
                     original=None, track_id=None, state="No Helmet"):
    """Flagged rider -> auditable evidence event (ID + hashes)."""
    if st.session_state.get("privacy_saved"):
        annotated = privacy_blur(annotated)
        if original is not None:
            original = privacy_blur(original)
    st.session_state.evidence.append(make_event(
        source, state, conf, location=location, file=name,
        original_jpeg=_jpeg(original) if original is not None else None,
        annotated_jpeg=_jpeg(annotated), track_id=track_id))


def voice_button(riders, alerts, key):
    """Hindi/Telugu/English spoken alert via browser TTS.

    Runs entirely in the judge's browser (speechSynthesis) — no
    audio leaves the device, no server TTS dependency. Needs a
    tap, which browsers require before speaking anyway.
    """
    lang = st.selectbox(
        "Voice alert language",
        ["English", "Hindi", "Telugu"], key=f"voice_lang_{key}")
    text, code = voice_alert(lang, alert_kind_for(riders, alerts))
    st.components.v1.html(f"""
      <style>
        .voice-btn {{background:#ff8a00;color:#fff;
          border:2px solid #ff8a00;border-radius:14px;
          padding:14px 22px;font-size:16px;font-weight:800;cursor:pointer;
          width:100%;min-height:54px;
          box-shadow:0 10px 22px rgba(255,138,0,.32);
          transition:transform .08s ease,box-shadow .08s ease;}}
        .voice-btn:hover {{background:#ffa02e;transform:translateY(-1px);
          box-shadow:0 14px 26px rgba(255,138,0,.38);}}
        .voice-btn:active {{transform:translateY(4px);
          box-shadow:0 4px 10px rgba(255,138,0,.3);}}
      </style>
      <button class="voice-btn" onclick="speak()">Play voice alert</button>
      <script>
      function speak() {{
        const u = new SpeechSynthesisUtterance({json.dumps(text)});
        u.lang = {json.dumps(code)}; u.rate = 0.95;
        speechSynthesis.cancel(); speechSynthesis.speak(u);
      }}
      </script>""", height=58)
    st.caption(f"“{text}”")


def verdict_html(label, conf, secs, note):
    # Precision-first bars: No Helmet needs 85%, Helmet 65%.
    bar = NO_HELMET_MIN_CONF if label == "No Helmet" else UNCERTAIN_BELOW
    if conf < bar or label == "Needs Review":
        css, icon, shown = "unsure", "!", "Needs Review"
    elif label == "Helmet":
        css, icon, shown = "safe", "✓", "Helmet"
    else:
        css, icon, shown = "danger", "×", "No Helmet"
    return f"""
    <div class="verdict {css}">
      <div class="v-icon">{icon}</div>
      <div class="v-label">{shown}</div>
      <div class="v-note">{note}</div>
      <div class="v-meta">
        <span class="v-chip">{conf:.1f}% confident</span>
        <span class="v-chip">{secs:.2f}s</span>
      </div>
      <div class="conf-track">
        <div class="conf-fill" style="width:{conf:.1f}%"></div>
      </div>
    </div>"""


def _compute_verdict(name, img, source, location, mode):
    """Run detection once; record history/evidence exactly once."""
    start = time.time()
    if mode == "closeup":
        state, conf = predict_state(img)
        secs = time.time() - start
        record(source, name, state, conf, location)
        if state == "No Helmet":
            capture_evidence(source, name, conf, img, location,
                             original=img)
        return {"kind": "closeup", "state": state, "conf": conf,
                "secs": secs, "img": img, "heat": None}
    try:
        riders, annotated = check_multi(img)
    except Exception:
        logger.exception("photo inference failed for %s", name)
        return {"kind": "error"}
    secs = time.time() - start
    if not riders:
        record(source, name, "Needs Review", 0.0, location)
        return {"kind": "none", "secs": secs, "img": img}
    for r in riders:
        record(source, f"{name} rider #{r['index']}", r["state"],
               r["confidence"], location)
        if r["state"] == "No Helmet":
            capture_evidence(source, f"{name} rider #{r['index']}",
                             r["confidence"], annotated, location,
                             original=img)
    alerts = scene_alerts(riders)
    if alerts:
        annotated = annotate_scene(annotated, alerts)
    return {"kind": "multi", "riders": riders, "annotated": annotated,
            "alerts": alerts, "secs": secs}


def show_verdict(name, img, source, key, location="", mode="auto"):
    """Per-rider verdict. NO unsafe whole-image fallback:

    - riders detected -> each classified, yellow = Needs Review
    - none detected -> Needs Review (never guess from whole photo)
    - mode="closeup" (user-declared single head crop) -> classify
      the crop directly; this is the training distribution.

    Result is cached per image so re-runs (opening More, changing
    voice language) never duplicate history/evidence. Details and
    the voice alert sit behind a collapsed "More" box.
    """
    digest = hashlib.sha256(img.tobytes()).hexdigest()[:16]
    cache_key = f"{source}:{mode}:{name}:{digest}"
    cache = st.session_state._verdict_cache
    if cache_key not in cache:
        result = _compute_verdict(name, img, source, location, mode)
        if result["kind"] == "error":
            st.error("Detection failed for this photo — please retry. "
                     "The failure was logged, not hidden.")
            return "Needs Review", 0.0
        cache[cache_key] = result
    result = cache[cache_key]

    if result["kind"] == "closeup":
        state, conf = result["state"], result["conf"]
        note = {"Helmet": "Safe rider. Helmet on, good to go.",
                "No Helmet": "Flag this rider: no helmet detected.",
                "Needs Review": "Low confidence — clearer, closer "
                                "photo please."}[state]
        st.markdown(verdict_html(state, conf, result["secs"], note),
                    unsafe_allow_html=True)
        st.image(cv2.cvtColor(result["img"], cv2.COLOR_BGR2RGB),
                 use_container_width=True,
                 caption=f"{name} · close-up")
        with st.expander("More"):
            if st.checkbox("Why? Show heatmap", key=f"heat_{key}"):
                if result["heat"] is None:
                    with st.spinner("Covering patches one by one..."):
                        result["heat"] = occlusion_heatmap(result["img"])
                a, b = st.columns(2)
                a.image(cv2.cvtColor(result["img"], cv2.COLOR_BGR2RGB),
                        caption="Photo")
                b.image(cv2.cvtColor(result["heat"], cv2.COLOR_BGR2RGB),
                        caption="Bright = model looked here")
        return state, conf

    if result["kind"] == "none":
        st.markdown(verdict_html(
            "Needs Review", 0.0, result["secs"],
            "No rider detected — not guessing from the whole photo. "
            "Use a clearer road photo, or Close-up mode under "
            "More options for a single head crop."),
            unsafe_allow_html=True)
        st.image(cv2.cvtColor(result["img"], cv2.COLOR_BGR2RGB),
                 use_container_width=True, caption=name)
        return "Needs Review", 0.0

    riders, annotated = result["riders"], result["annotated"]
    total, helmet_n, danger_n, review_n = summarise(riders)
    css = "danger" if danger_n else ("unsure" if review_n else "safe")
    icon = "×" if danger_n else ("!" if review_n else "✓")
    st.markdown(f"""
    <div class="verdict {css}">
      <div class="v-icon">{icon}</div>
      <div class="v-label">{total} rider(s) · {helmet_n} helmet ·
      {danger_n} no helmet · {review_n} needs review</div>
      <div class="v-note">{"Flag the red rider(s): no helmet."
      if danger_n else ("Yellow rider(s) need a clearer photo — "
      "not counted as violations." if review_n else
      "All detected riders are wearing helmets.")}</div>
      <div class="v-meta"><span class="v-chip">{result['secs']:.2f}s</span></div>
      <div class="conf-track">
        <div class="conf-fill" style="width:{helmet_n/max(total,1)*100:.0f}%">
        </div></div>
    </div>""", unsafe_allow_html=True)
    for alert in result["alerts"]:
        st.warning(alert["message"])
    shown = privacy_blur(annotated) if st.session_state.get(
        "privacy_saved") else annotated
    st.image(cv2.cvtColor(shown, cv2.COLOR_BGR2RGB),
             use_container_width=True,
             caption="Green: helmet · Red: no helmet · "
                     "Yellow: needs review")
    with st.expander("More"):
        st.dataframe([{"rider": r["index"], "verdict": r["state"],
                       "confidence_%": round(r["confidence"], 1),
                       "on_motorcycle": bool(r.get("on_motorcycle"))}
                      for r in riders], use_container_width=True)
        voice_button(riders, result["alerts"], key)
    return riders[0]["state"], riders[0]["confidence"]


def view_header(title, sub=""):
    back_button()
    st.markdown(f'<div class="view-title">{title}</div>'
                + (f'<div class="view-sub">{sub}</div>' if sub else ""),
                unsafe_allow_html=True)
    if _missing_models:
        st.error("Model files missing: " + ", ".join(_missing_models)
                 + " — detection is unavailable until restored.")


# ============================ HOME ============================
_HELMET_SVG = (
    '<svg viewBox="0 0 24 24" fill="none" stroke="white" '
    'stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round">'
    '<path d="M4 15a8 8 0 0 1 16 0v1H4z" fill="white" stroke="none"/>'
    '<path d="M3 19h18"/><path d="m9 18 2.2 2.2L16 15.4" stroke="#ff8a00"/>'
    '</svg>')


@st.cache_data(show_spinner=False)
def _sample_card_b64():
    """Real annotated sample (generated by check_multi on
    samples/multi_riders.jpg: 5 riders, 4 helmet, 1 needs review).
    Falls back to the plain sample if the annotated file is absent."""
    for name in ("home_sample_annotated.jpg", "multi_riders.jpg"):
        path = os.path.join(BASE, "samples", name)
        if os.path.exists(path):
            with open(path, "rb") as fh:
                return base64.b64encode(fh.read()).decode()
    return ""


def render_home():
    # ---- top bar: logo | How it works | Try live demo ----
    with st.container(key="topbar"):
        logo_col, _sp, how_col, try_col = st.columns([3.2, 2.2, 1.25, 1.55])
        logo_col.markdown(
            f'<div class="logo"><span class="logo-mark">{_HELMET_SVG}'
            '</span>HelmetCheck</div>', unsafe_allow_html=True)
        with how_col:
            with st.container(key="how-link"):
                st.button("How it works", key="nav_how", on_click=go,
                          args=("how",), use_container_width=True)
        with try_col:
            with st.container(key="try-demo"):
                st.button("Try live demo  →", key="nav_try_demo",
                          on_click=go, args=("demo",),
                          use_container_width=True)
    if _missing_models:
        st.error("Model files missing: " + ", ".join(_missing_models)
                 + " — detection is unavailable until restored.")

    # ---- hero: left copy/actions, right real sample card ----
    with st.container(key="hero"):
        left, right = st.columns([1.02, 1.0])
        with left:
            st.markdown("""
            <span class="pill"><span class="dot"></span>
            For safer roads · India</span>
            <div class="hero-title">Every rider<br>checked<span
            class="period">.</span><span class="underline"></span></div>
            <p class="hero-sub">Photo, live camera or video — uncertain
            cases go to human review, never an automatic violation.</p>
            """, unsafe_allow_html=True)
            with st.container(key="run-demo"):
                st.button("Run demo — no upload needed  →",
                          key="nav_demo", on_click=go, args=("demo",),
                          use_container_width=True)
            with st.container(key="check-photo"):
                st.button("⬆  Check your own photo", key="nav_check_photo",
                          on_click=go, args=("photo",),
                          use_container_width=True)
            with st.container(key="segmented"):
                seg = st.columns(3)
                with seg[0]:
                    with st.container(key="seg-photo"):
                        st.button("▦  Photo", key="nav_photo",
                                  on_click=go, args=("photo",),
                                  use_container_width=True)
                with seg[1]:
                    st.button("◉  Live camera", key="nav_live",
                              on_click=go, args=("live",),
                              use_container_width=True)
                with seg[2]:
                    st.button("▶  Video", key="nav_video", on_click=go,
                              args=("video",), use_container_width=True)
            with st.container(key="more-action"):
                st.button("More — report & downloads", key="nav_more",
                          on_click=go, args=("more",),
                          use_container_width=True)
        with right:
            st.markdown(f"""
            <div class="sample-card">
              <div class="sample-head">
                <span><span class="live-dot"></span>Sample result ·
                multi_riders.jpg</span>
                <span class="time">real output</span>
              </div>
              <div class="sample-img-wrap">
                <img src="data:image/jpeg;base64,{_sample_card_b64()}"
                     alt="Sample riders with helmet detection boxes">
                <span class="riders-chip">⛶&nbsp; 5 riders detected</span>
              </div>
              <div class="count-row">
                <span class="count-chip chip-green">✓ Helmet
                  <span class="n">4</span></span>
                <span class="count-chip chip-red">✕ No helmet
                  <span class="n">0</span></span>
                <span class="count-chip chip-yellow">? Needs review
                  <span class="n">1</span></span>
              </div>
            </div>
            """, unsafe_allow_html=True)

    # ---- footer strip ----
    st.markdown(f"""
    <div class="footer-strip">
      <span>✓&nbsp; <b>{ACC:.1f}% accuracy</b> · {METRICS['test_images']}
      unseen test images</span>
      <span class="sep"></span>
      <span><b>Human-verified flags</b></span>
    </div>
    """, unsafe_allow_html=True)


# ============================ DEMO ============================
def render_demo():
    view_header("Demo sample", "Two sample photos. Nothing to upload.")
    st.markdown("**1. Group photo**")
    demo_img = cv2.imread(os.path.join(BASE, "samples", "multi_riders.jpg"))
    show_verdict("multi_riders.jpg", demo_img, "judge-demo",
                 "judge1", "Miyapur signal, Hyderabad")
    st.markdown("**2. Unclear photo — sent for review, "
                "not marked as a violation**")
    demo_img2 = cv2.imread(os.path.join(BASE, "samples", "multi_mixed.jpg"))
    show_verdict("multi_mixed.jpg", demo_img2, "judge-demo",
                 "judge2", "Miyapur signal, Hyderabad")
    st.caption("Done. Your report is under More on the home screen.")


# ============================ PHOTO ============================
def render_photo():
    view_header("Photo", "Upload a rider photo.")
    # Options live below the result; read last run's values first.
    location = st.session_state.get("checkpoint_location", "")
    mode_label = st.session_state.get("photo_mode", "Road / group photo")
    night_mode = st.session_state.get("night_mode", False)

    uploaded = st.file_uploader(
        "Upload one or more photos",
        type=["jpg", "jpeg", "png", "webp"],
        accept_multiple_files=True)

    samples = [("Helmet", "sample_helmet.jpg"),
               ("No helmet", "sample_no_helmet.jpg"),
               ("Group photo", "multi_riders.jpg"),
               ("Unclear photo", "multi_mixed.jpg"),
               ("Helmet 2", "helmet_3.jpg"),
               ("No helmet 2", "no_helmet_3.jpg")]
    with st.expander("Sample photos"):
        with st.container(key="samples"):
            cols = st.columns(2)
            for i, (label, fname) in enumerate(samples):
                cols[i % 2].button(
                    label, key=f"sample_{fname}",
                    on_click=lambda f=fname: st.session_state.update(
                        sample_choice=f),
                    use_container_width=True)
        if st.session_state.get("sample_choice"):
            with st.container(key="quiet-sample-clear"):
                st.button("Clear sample", key="sample_clear",
                          on_click=lambda: st.session_state.update(
                              sample_choice=None),
                          use_container_width=True)

    images = []
    if uploaded:
        for f in uploaded:
            try:
                images.append((f.name,
                               validate_image_bytes(f.read(), f.name)))
            except ValueError as exc:
                st.error(f"{f.name}: {exc}")
    elif st.session_state.get("sample_choice"):
        fname = st.session_state.sample_choice
        images.append((fname, cv2.imread(os.path.join(BASE, "samples",
                                                      fname))))

    if not images:
        st.caption("Your result will appear here.")
    for i, (name, img) in enumerate(images):
        if img is None:
            st.error(f"{name}: could not be read.")
            continue
        if is_low_light(img) and not night_mode:
            st.warning(f"{name} looks low-light "
                       f"(brightness {brightness(img):.0f}/255). "
                       "Turn on Night enhancement under More options "
                       "for a fairer check.")
        if night_mode:
            enhanced = enhance_low_light(img)
            a, b = st.columns(2)
            a.image(cv2.cvtColor(img, cv2.COLOR_BGR2RGB),
                    caption=f"{name} — original")
            b.image(cv2.cvtColor(enhanced, cv2.COLOR_BGR2RGB),
                    caption="Night enhanced (checked)")
            img = enhanced
        show_verdict(name, img, "photo", f"photo_{i}_{name}",
                     location=location,
                     mode="closeup" if mode_label.startswith("Close-up")
                     else "auto")

    with st.expander("More options"):
        st.text_input("Checkpoint / location (goes on the report)",
                      placeholder="e.g. Miyapur signal, Hyderabad",
                      key="checkpoint_location")
        st.radio("Photo type",
                 ["Road / group photo", "Close-up single head"],
                 key="photo_mode")
        st.toggle("Privacy blur", value=False, key="privacy_blur")
        st.toggle("Night / low-light enhancement", value=False,
                  key="night_mode")
    # Non-widget copies survive view switches (report/video use them).
    st.session_state.checkpoint_saved = st.session_state.get(
        "checkpoint_location", "")
    st.session_state.privacy_saved = st.session_state.get(
        "privacy_blur", False)


# ============================ LIVE ============================
def render_live():
    view_header("Live camera",
                "Tap START and point the back camera at riders. "
                "Boxes appear on the video automatically.")
    # Options live below the stream; read last run's values first.
    cam_choice = st.session_state.get("live_cam_choice",
                                      "Back camera (default)")
    quality = st.session_state.get("live_quality", DEFAULT_QUALITY)
    if quality not in QUALITY_PROFILES:
        quality = DEFAULT_QUALITY
    facing = "environment" if cam_choice.startswith("Back") else "user"

    if WEBRTC_AVAILABLE:
        apply_encoder_bitrate(quality)
        # STUN is enough on most networks. Some networks (incl.
        # sometimes Streamlit Cloud) need a TURN relay: set
        # TURN_URLS / TURN_USERNAME / TURN_CREDENTIAL in Streamlit
        # secrets or env vars and it is picked up automatically.
        ice_servers = [{"urls": ["stun:stun.l.google.com:19302",
                                 "stun:stun1.l.google.com:19302"]}]
        def _cfg(name):
            try:
                return st.secrets.get(name) or os.environ.get(name)
            except Exception:
                return os.environ.get(name)
        if _cfg("TURN_URLS"):
            ice_servers.append({
                "urls": [u.strip() for u in
                         str(_cfg("TURN_URLS")).split(",")],
                "username": _cfg("TURN_USERNAME") or "",
                "credential": _cfg("TURN_CREDENTIAL") or ""})
        ctx = webrtc_streamer(
            # Key includes facing+quality so changing either
            # restarts the stream with the new constraints.
            key=f"helmetcheck-live-{facing}-{quality}",
            mode=WebRtcMode.SENDRECV,
            rtc_configuration=RTCConfiguration(
                {"iceServers": ice_servers}),
            # Stable HD 1280x720@24fps default with hard maximums
            # (see live_camera.QUALITY_PROFILES): Full HD caused
            # bitrate collapse / grey pixelation on a real phone.
            media_stream_constraints=media_constraints(facing, quality),
            video_processor_factory=(
                lambda q=quality: LiveHelmetProcessor(q)),
            async_processing=True,
            # Small receiver queue: stale frames are dropped
            # instead of adding lag behind the live moment.
            video_receiver_size=2,
        )
        if ctx.state.playing and ctx.video_processor:
            stats = ctx.video_processor.stats
            st.caption(
                f"LIVE — {stats['riders']} rider(s) in frame · "
                f"{stats['helmet']} helmet · "
                f"{stats['no_helmet']} no helmet · "
                f"{stats['inferences']} detection passes so far.")
        else:
            st.caption("Press START above and allow camera permission.")
    else:
        st.warning("Live streaming is unavailable here — "
                   "use the snapshot check under More options.")

    with st.expander("More options"):
        st.radio("Camera", ["Back camera (default)", "Front camera"],
                 horizontal=True, key="live_cam_choice",
                 help="Back camera opens by default on phones. "
                      "Laptops fall back to the front camera.")
        st.radio("Video quality", list(QUALITY_PROFILES),
                 index=list(QUALITY_PROFILES).index(DEFAULT_QUALITY),
                 horizontal=True, key="live_quality",
                 help="Stable HD is clearest on most networks. "
                      "If video blocks/freezes, pick Smooth.")
        st.caption(QUALITY_PROFILES[quality]["help"])
        st.markdown("**Snapshot check** — backup if the live stream "
                    "cannot connect on your network.")
        shot = st.camera_input("Take a photo")
        if shot is not None:
            img = cv2.imdecode(np.frombuffer(shot.read(), np.uint8),
                               cv2.IMREAD_COLOR)
            if img is not None:
                show_verdict("camera photo", img, "camera", "camera")


# ============================ VIDEO ============================
def render_video():
    view_header("Video", "Upload a short clip. Each rider is counted once.")
    n_frames = st.session_state.get("video_frames", 24)
    video = st.file_uploader("Upload a video",
                             type=["mp4", "mov", "avi", "mkv"])
    video_key = f"{video.name}:{video.size}" if video is not None else None

    if video is not None and st.button("Check video",
                                       use_container_width=True):
        tmp_path = None
        try:
            data = video.read()
            validate_video_bytes(data, video.name)
            with tempfile.NamedTemporaryFile(
                    delete=False,
                    suffix=os.path.splitext(video.name)[1]) as tmp:
                tmp.write(data)
                tmp_path = tmp.name
            with st.spinner("Tracking riders frame by frame..."):
                result = analyse_video(tmp_path, max_frames=n_frames)
            for t in result["tracks"]:
                record("video",
                       f"{video.name} rider #{t['track_id']}",
                       t["state"], t["confidence"],
                       st.session_state.get("checkpoint_saved", ""))
            annotated_bytes = None
            if result["annotated_path"]:
                with open(result["annotated_path"], "rb") as fh:
                    annotated_bytes = fh.read()
                os.unlink(result["annotated_path"])
            st.session_state.video_result = {
                "key": video_key, "stats": result["stats"],
                "events": result["events"],
                "annotated": annotated_bytes}
        except ValueError as exc:
            st.error(str(exc))
        except Exception:
            logger.exception("video analysis failed")
            st.error("Video analysis failed — the error was logged. "
                     "Try a shorter MP4 clip.")
        finally:
            if tmp_path and os.path.exists(tmp_path):
                os.unlink(tmp_path)

    cached = st.session_state.get("video_result")
    if cached and video_key and cached["key"] == video_key:
        stats = cached["stats"]
        css = "danger" if stats["no_helmet"] else (
            "unsure" if stats["needs_review"] else "safe")
        st.markdown(f"""
        <div class="verdict {css}">
          <div class="v-icon">▶</div>
          <div class="v-label">{stats['unique_riders']} unique
          rider(s) · {stats['helmet']} helmet ·
          {stats['no_helmet']} no helmet ·
          {stats['needs_review']} needs review</div>
          <div class="v-note">{stats['frames_checked']} frames
          checked · {stats['violation_events']} deduped
          violation event(s)</div>
        </div>""", unsafe_allow_html=True)
        if cached["annotated"]:
            st.video(cached["annotated"])
            st.download_button(
                "Annotated video (MP4)", cached["annotated"],
                "helmetcheck_annotated.mp4", "video/mp4",
                use_container_width=True)
        if cached["events"]:
            with st.expander("More"):
                st.dataframe(
                    [{"track": e["track_id"], "state": e["state"],
                      "confidence_%": e["confidence"],
                      "first_seen_s": round(e["first_seen"], 1),
                      "confirmed_s": round(e["confirmed_at"], 1)}
                     for e in cached["events"]],
                    use_container_width=True)

    with st.expander("More options"):
        st.slider("Frames to check", 4, 60, 24, key="video_frames")


# ============================ MORE ============================
def render_more():
    view_header("More", "Report, downloads and how it works.")
    hist_all = st.session_state.history
    st.markdown('<div class="view-title" style="font-size:1.3rem">'
                'Report</div>', unsafe_allow_html=True)
    if not hist_all:
        st.caption("No checks yet this session. Check a photo, "
                   "live camera or video first — results and "
                   "downloads appear here.")
    else:
        with st.expander("Filters"):
            src = st.selectbox("Source", ["All"] + sorted(
                {h["source"] for h in hist_all}), key="dash_src")
            loc_f = st.selectbox("Checkpoint", ["All"] + sorted(
                {h["location"] for h in hist_all}), key="dash_loc")
            state_f = st.selectbox(
                "State", ["All", "Helmet", "No Helmet", "Needs Review"],
                key="dash_state")
        hist = filter_history(
            hist_all,
            source=None if src == "All" else src,
            location=None if loc_f == "All" else loc_f,
            state=None if state_f == "All" else state_f)
        c = dash_counts(hist)
        st.markdown(f"""
        <div class="stats">
          <div class="card"><div class="icon">RIDERS</div>
            <div class="big">{c['total']}</div>
            <div class="small">riders checked</div></div>
          <div class="card"><div class="icon">HELMET</div>
            <div class="big">{c['helmet']}</div>
            <div class="small">with helmet</div></div>
          <div class="card"><div class="icon">NO HELMET</div>
            <div class="big">{c['no_helmet']}</div>
            <div class="small">no helmet flagged</div></div>
          <div class="card"><div class="icon">REVIEW</div>
            <div class="big">{c['needs_review']}</div>
            <div class="small">needs review (not violations)</div></div>
        </div>""", unsafe_allow_html=True)
        score = safety_score(hist)
        if score["score"] is not None:
            st.markdown(f"""
            <div class="verdict {'safe' if score['score'] >= 70 else 'danger'}">
              <div class="v-icon">✓</div>
              <div class="v-label">Safety score {score['score']}/100 ·
              Grade {score['grade']}</div>
              <div class="v-note">{score['label']} — experimental
              score: {score['compliance']}% compliance over decided
              riders, minus 2/violation (cap 20).
              {c['needs_review']} needs-review excluded.</div>
              <div class="conf-track">
                <div class="conf-fill" style="width:{score['score']}%"></div>
              </div>
            </div>""", unsafe_allow_html=True)
        loc = st.session_state.get("checkpoint_saved", "")
        st.download_button(
            "Download evidence report (PDF)",
            make_evidence_pdf(st.session_state.evidence, hist, loc),
            "helmetcheck_evidence_report.pdf", "application/pdf",
            use_container_width=True)
        with st.expander("More downloads"):
            buf = io.StringIO()
            if hist:
                writer = csv.DictWriter(buf,
                                        fieldnames=list(hist[0].keys()))
                writer.writeheader(); writer.writerows(hist)
            st.download_button("Session CSV", buf.getvalue(),
                               "helmetcheck_report.csv", "text/csv",
                               use_container_width=True)
            st.download_button(
                "Evidence JSON",
                events_to_json(st.session_state.evidence),
                "helmetcheck_evidence.json", "application/json",
                use_container_width=True)
            st.download_button(
                "Evidence CSV (IDs + hashes)",
                events_to_csv(st.session_state.evidence),
                "helmetcheck_evidence.csv", "text/csv",
                use_container_width=True)
            st.download_button(
                "Share card PNG", make_share_card(hist, loc),
                "helmetcheck_safety_report.png", "image/png",
                use_container_width=True)
        with st.expander("Detailed analysis"):
            st.caption("Compliance % by hour")
            by_hour = compliance_by_hour(hist)
            if by_hour:
                st.bar_chart(by_hour)
            st.caption("Violations by day")
            by_day = violations_by_day(hist)
            if by_day:
                st.bar_chart(by_day)
            st.caption("Confidence distribution")
            st.bar_chart(confidence_histogram(hist))
            st.caption("Checkpoint comparison")
            st.dataframe(
                [{"checkpoint": k, **v} for k, v in
                 checkpoint_comparison(hist).items()],
                use_container_width=True)
            st.caption(f"{len(st.session_state.evidence)} evidence "
                       f"event(s) · model {MODEL_VERSION}")
            if hist:
                st.dataframe(hist, use_container_width=True)

    with st.expander("How it works"):
        render_how_content()


def render_how_content():
    st.markdown(f"""
    <div class="stats">
      <div class="card"><div class="icon">ACCURACY</div>
        <div class="big">{ACC:.1f}%</div>
        <div class="small">on {METRICS['test_images']} unseen
        test images</div></div>
      <div class="card"><div class="icon">NO-HELMET CAUGHT</div>
        <div class="big">{RECALL:.1f}%</div>
        <div class="small">of riders without a helmet were
        flagged</div></div>
    </div>
    <p>Why it matters: helmets reduce the risk of death by
    <b>42%</b> and head injury by <b>69%</b> (WHO).</p>
    <div class="step"><div class="num">1</div>
      <h4>Find every rider</h4>
      <p>YOLO11n (960px) + YOLO11s (640px) person-detection
      ensemble + YuNet face detection locate each head —
      face-only misses helmeted riders, so we use both.</p></div>
    <div class="step"><div class="num">2</div>
      <h4>MobileNetV2 features</h4>
      <p>Pretrained on ImageNet and frozen. We take its 1280
      pooled features — no giant model to retrain.</p></div>
    <div class="step"><div class="num">3</div>
      <h4>SVM classifier</h4>
      <p>A class-balanced SVM on those features, with threshold
      and confidence calibration chosen by
      cross-validation.</p></div>
    <div class="step"><div class="num">4</div>
      <h4>Occlusion heatmap</h4>
      <p>Cover one patch at a time; bright areas changed the
      decision most — so judges can see <i>why</i>.</p></div>
    """, unsafe_allow_html=True)

    st.markdown("""
    <div class="footer">
      <b>HelmetCheck</b> · Road Safety Hackathon 2027<br>
      Uncertain cases go to human review — never an automatic violation.
    </div>
    """, unsafe_allow_html=True)


def render_how():
    view_header("How it works",
                "Find every rider, check each head, send uncertain "
                "cases to a human — never an automatic violation.")
    render_how_content()
    with st.container(key="run-demo"):
        st.button("Run demo — no upload needed  →", key="how_run_demo",
                  on_click=go, args=("demo",), use_container_width=True)


VIEWS = {"home": render_home, "demo": render_demo, "photo": render_photo,
         "live": render_live, "video": render_video, "more": render_more,
         "how": render_how}
if st.session_state.view == "home":
    render_home()
else:
    with st.container(key="inner"):
        VIEWS.get(st.session_state.view, render_home)()
