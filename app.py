"""HelmetCheck v5 live camera - Road Safety Hackathon 2027. Run: streamlit run app.py

Tabs: Photo check (batch + samples + heatmap) | Live camera
(true realtime WebRTC stream, back camera by default, live
green/red boxes on every rider, no shutter step) |
Video check (frame sampling) | Impact dashboard (session stats +
downloadable report). Model: frozen MobileNetV2 pooled features +
RBF SVM, 95.4% held-out accuracy, 96.2% no-helmet recall.
UI: custom premium dark theme, Streamlit chrome hidden.
"""
import base64
import csv
import html
import io
import json
import os
import tempfile
import time
from datetime import datetime

import cv2
import numpy as np
import streamlit as st

from evidence import (brightness, enhance_low_light, is_low_light,
                      make_evidence_pdf, make_share_card, safety_score)
from heatmap import occlusion_heatmap
from multi_rider import check_multi, summarise
from predict import UNCERTAIN_BELOW, predict

try:
    from streamlit_webrtc import RTCConfiguration, WebRtcMode, webrtc_streamer
    from live_camera import LiveHelmetProcessor
    WEBRTC_AVAILABLE = True
except Exception:  # keep app alive if the component fails to install
    WEBRTC_AVAILABLE = False

BASE = os.path.dirname(os.path.abspath(__file__))
METRICS = json.load(open(os.path.join(BASE, "model", "metrics.json")))
st.set_page_config(page_title="HelmetCheck — AI Helmet Detection",
                   page_icon="🪖", layout="wide",
                   initial_sidebar_state="collapsed")


def b64(path):
    with open(path, "rb") as fh:
        return base64.b64encode(fh.read()).decode()


HERO_IMG = b64(os.path.join(BASE, "samples", "helmet_3.jpg"))
ACC = METRICS["test_accuracy"] * 100
RECALL = METRICS["no_helmet_recall"] * 100

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Sora:wght@500;600;700;800&family=Inter:wght@400;500;600;700&display=swap');

/* ---- hide Streamlit chrome ---- */
header[data-testid="stHeader"], [data-testid="stToolbar"],
[data-testid="stDecoration"], [data-testid="stStatusWidget"],
#MainMenu, footer {display:none !important; visibility:hidden !important;}
[data-testid="stSidebar"], [data-testid="stSidebarCollapsedControl"] {display:none !important;}

/* ---- page ---- */
.stApp {
  background:
    radial-gradient(900px 480px at 85% -10%, rgba(255,122,24,.20), transparent 60%),
    radial-gradient(800px 500px at -10% 30%, rgba(20,184,166,.14), transparent 60%),
    radial-gradient(700px 600px at 110% 90%, rgba(59,130,246,.12), transparent 60%),
    linear-gradient(165deg,#070d1a 0%,#0a1526 55%,#071a1c 100%);
  font-family:'Inter',system-ui,sans-serif;
}
[data-testid="stMainBlockContainer"], .block-container {
  max-width:1280px; padding:2.2rem 2rem 3rem !important;
}
h1,h2,h3,h4 {font-family:'Sora','Inter',sans-serif; color:#f4f8ff !important; letter-spacing:-.02em;}
p,li,label,span,div {color:#dbe7fb;}
[data-testid="stCaptionContainer"], .stCaption {color:#8fa6c8 !important;}
::selection {background:#ff7a18; color:#141414;}
* {scrollbar-width:thin; scrollbar-color:#ff7a18 #0a1526;}

/* ---- hero ---- */
@keyframes fadeUp {from{opacity:0; transform:translateY(16px);} to{opacity:1; transform:none;}}
@keyframes scan {0%{top:6%;} 50%{top:88%;} 100%{top:6%;}}
@keyframes pulseDot {0%,100%{box-shadow:0 0 0 0 rgba(74,222,128,.55);} 50%{box-shadow:0 0 0 7px rgba(74,222,128,0);}}
@keyframes floaty {0%,100%{transform:translateY(0);} 50%{transform:translateY(-6px);}}
.hero {
  display:grid; grid-template-columns:1.25fr .75fr; gap:28px; align-items:center;
  background:linear-gradient(120deg, rgba(255,122,24,.16), rgba(255,255,255,.045) 45%, rgba(20,184,166,.12));
  border:1px solid rgba(255,255,255,.14); border-radius:28px;
  padding:38px 40px; margin-bottom:22px; position:relative; overflow:hidden;
  box-shadow:0 24px 60px rgba(0,0,0,.45), inset 0 1px 0 rgba(255,255,255,.12);
  animation:fadeUp .7s ease both;
}
.hero::before {content:""; position:absolute; inset:0;
  background-image:linear-gradient(rgba(255,255,255,.035) 1px,transparent 1px),
                   linear-gradient(90deg,rgba(255,255,255,.035) 1px,transparent 1px);
  background-size:44px 44px; mask-image:radial-gradient(70% 90% at 30% 20%,#000,transparent);}
.hero > * {position:relative; z-index:1;}
.badge {display:inline-flex; align-items:center; gap:8px; font-size:.78rem; font-weight:700;
  letter-spacing:.14em; text-transform:uppercase; color:#ffd9b3;
  background:rgba(255,122,24,.16); border:1px solid rgba(255,160,80,.45);
  padding:7px 14px; border-radius:999px;}
.badge .dot {width:8px; height:8px; border-radius:50%; background:#4ade80; animation:pulseDot 1.8s infinite;}
.hero h1 {font-size:clamp(2.6rem,5.2vw,4.2rem); line-height:1.02; margin:18px 0 12px; font-weight:800;}
.hero h1 .grad {background:linear-gradient(92deg,#ffb347,#ff7a18 55%,#ff5e3a);
  -webkit-background-clip:text; background-clip:text; color:transparent;}
.hero .sub {font-size:clamp(1.02rem,1.6vw,1.22rem); line-height:1.55; color:#c3d5f2; max-width:560px; margin:0;}
.hero .sub b {color:#fff;}
.pills {display:flex; flex-wrap:wrap; gap:10px; margin-top:22px;}
.pill {font-size:.86rem; font-weight:600; color:#e8f1ff; background:rgba(255,255,255,.07);
  border:1px solid rgba(255,255,255,.16); padding:8px 14px; border-radius:999px;
  backdrop-filter:blur(6px); transition:transform .25s, border-color .25s;}
.pill:hover {transform:translateY(-2px); border-color:rgba(255,160,80,.7);}
.hero-visual {position:relative; border-radius:22px; overflow:hidden; min-height:280px;
  border:1px solid rgba(255,255,255,.2); box-shadow:0 20px 44px rgba(0,0,0,.5);}
.hero-visual img {width:100%; height:100%; min-height:280px; object-fit:cover; display:block;
  filter:saturate(1.08) contrast(1.05);}
.hero-visual::after {content:""; position:absolute; inset:0;
  background:linear-gradient(180deg,transparent 45%,rgba(4,10,20,.82));}
.scanline {position:absolute; left:5%; right:5%; height:3px; border-radius:3px; z-index:2;
  background:linear-gradient(90deg,transparent,#ffb347,#ff7a18,transparent);
  box-shadow:0 0 18px 4px rgba(255,140,40,.75); animation:scan 3.6s ease-in-out infinite;}
.hero-chip {position:absolute; z-index:3; left:16px; right:16px; bottom:16px; display:block;
  background:rgba(6,40,26,.78); border:1px solid rgba(74,222,128,.55); color:#d9ffe6;
  font-weight:700; font-size:.95rem; padding:10px 16px; border-radius:14px; backdrop-filter:blur(8px);
  animation:floaty 4s ease-in-out infinite;}
.hero-chip small {display:block; font-weight:500; color:#a7e8c0; font-size:.78rem;}

/* ---- stat cards ---- */
.stats {display:grid; grid-template-columns:repeat(4,1fr); gap:16px; margin:4px 0 26px;
  animation:fadeUp .7s .12s ease both;}
.card {background:linear-gradient(160deg,rgba(255,255,255,.075),rgba(255,255,255,.03));
  border:1px solid rgba(255,255,255,.13); border-radius:20px; padding:22px 18px; text-align:center;
  box-shadow:0 14px 34px rgba(0,0,0,.32), inset 0 1px 0 rgba(255,255,255,.09);
  transition:transform .25s ease, border-color .25s ease, box-shadow .25s ease;}
.card:hover {transform:translateY(-4px); border-color:rgba(255,160,80,.6);
  box-shadow:0 20px 42px rgba(0,0,0,.42), 0 0 0 1px rgba(255,160,80,.25);}
.card .icon {font-size:1.35rem; margin-bottom:6px;}
.card .big {font-family:'Sora',sans-serif; font-size:2.15rem; font-weight:800; line-height:1;
  background:linear-gradient(92deg,#ffd9a8,#ff8a2a); -webkit-background-clip:text;
  background-clip:text; color:transparent;}
.card .small {font-size:.88rem; color:#a9bedd; margin-top:8px; line-height:1.45;}

/* ---- section headers ---- */
.eyebrow {font-size:.74rem; font-weight:700; letter-spacing:.18em; text-transform:uppercase; color:#ffab5e;}
.sec-title {font-family:'Sora',sans-serif; font-size:1.55rem; font-weight:700; color:#f4f8ff; margin:4px 0 6px;}
.sec-sub {color:#93a9cb; font-size:.95rem; margin-bottom:14px; line-height:1.55;}

/* ---- tabs (Streamlit 1.68 react-aria) ---- */
[data-testid="stTabs"] [role="tablist"] {
  display:flex !important; flex-wrap:wrap; gap:6px;
  background:rgba(255,255,255,.055); border:1px solid rgba(255,255,255,.13);
  border-radius:18px; padding:7px; box-shadow:0 12px 30px rgba(0,0,0,.3);}
[data-testid="stTab"] {
  border-radius:13px !important; padding:11px 20px !important; font-weight:600;
  font-size:.98rem; cursor:pointer; transition:all .25s ease; border-bottom:none !important;}
[data-testid="stTab"] p {color:#b9cbe8 !important; font-weight:600; margin:0;}
[data-testid="stTab"]:hover {background:rgba(255,255,255,.09);}
[data-testid="stTab"]:hover p {color:#ffffff !important;}
[data-testid="stTab"][aria-selected="true"] {
  background:linear-gradient(92deg,#ffb347,#ff7a18) !important;
  box-shadow:0 8px 22px rgba(255,122,24,.42);}
[data-testid="stTab"][aria-selected="true"] p {color:#1a1206 !important;}
.react-aria-SelectionIndicator {display:none !important;}
[data-testid="stTabPanel"] {padding-top:24px; animation:fadeUp .45s ease both;}

/* ---- panels / inputs ---- */
[data-testid="stFileUploaderDropzone"] {
  background:rgba(255,255,255,.045) !important; border:1.8px dashed rgba(255,160,80,.55) !important;
  border-radius:20px !important; padding:26px 20px !important; transition:all .25s ease;}
[data-testid="stFileUploaderDropzone"]:hover {border-color:#ff8a2a !important;
  background:rgba(255,122,24,.08) !important;}
[data-testid="stFileUploaderDropzone"] * {color:#dbe7fb !important;}
[data-testid="stFileUploaderDropzone"] button {
  background:linear-gradient(92deg,#ffb347,#ff7a18) !important; color:#1a1206 !important;
  border:none !important; border-radius:12px !important; font-weight:700 !important;
  padding:10px 22px !important; box-shadow:0 8px 20px rgba(255,122,24,.4);}
[data-testid="stFileUploaderDropzone"] button * {color:#1a1206 !important;}
[data-testid="stCameraInput"] video, [data-testid="stCameraInput"] img {border-radius:20px;}
[data-testid="stCameraInput"] button {border-radius:12px !important; font-weight:700 !important;}
[data-testid="stSlider"] [data-baseweb="slider"] div[role="slider"] {
  background:#ff7a18 !important; border-color:#ffb347 !important;
  box-shadow:0 4px 14px rgba(255,122,24,.55);}
[data-testid="stCheckbox"] label {font-weight:600;}
[data-testid="stAlert"] {border-radius:16px !important; border:1px solid rgba(255,255,255,.16) !important;
  background:rgba(255,255,255,.06) !important;}
[data-testid="stAlert"] * {color:#e8f1ff !important;}
[data-testid="stDataFrame"] {border-radius:16px; overflow:hidden;
  border:1px solid rgba(255,255,255,.14); box-shadow:0 12px 30px rgba(0,0,0,.3);}
[data-testid="stImage"] img {border-radius:20px; border:1px solid rgba(255,255,255,.16);
  box-shadow:0 18px 40px rgba(0,0,0,.42);}
[data-testid="stImageCaption"] {color:#8fa6c8 !important; text-align:center;}

/* ---- buttons ---- */
.stButton button, .stDownloadButton button {
  width:100%; background:linear-gradient(92deg,#ffb347,#ff7a18); color:#1a1206;
  font-family:'Inter',sans-serif; font-weight:700; font-size:.95rem; border:none;
  border-radius:14px; padding:12px 16px; box-shadow:0 10px 24px rgba(255,122,24,.35);
  transition:transform .2s ease, box-shadow .2s ease, filter .2s ease;}
.stButton button:hover, .stDownloadButton button:hover {
  transform:translateY(-2px); filter:brightness(1.07);
  box-shadow:0 16px 32px rgba(255,122,24,.48); color:#1a1206;}
.stButton button:active, .stDownloadButton button:active {transform:translateY(0) scale(.985);}
.stButton button p, .stDownloadButton button p {color:#1a1206 !important; font-weight:700;}
.stButton button:focus-visible, .stDownloadButton button:focus-visible {
  outline:3px solid rgba(255,179,71,.8); outline-offset:2px;}

/* ---- verdict ---- */
@keyframes verdictIn {from{opacity:0; transform:scale(.96) translateY(10px);} to{opacity:1; transform:none;}}
@keyframes barFill {from{width:0;} }
.verdict {border-radius:22px; padding:26px 24px 22px; text-align:center; margin-bottom:14px;
  animation:verdictIn .5s cubic-bezier(.2,.9,.3,1.2) both; position:relative; overflow:hidden;}
.verdict::before {content:""; position:absolute; inset:0;
  background:radial-gradient(420px 160px at 50% -40%, rgba(255,255,255,.28), transparent 65%);}
.verdict > * {position:relative;}
.verdict .v-icon {width:64px; height:64px; margin:0 auto 10px; border-radius:50%;
  display:flex; align-items:center; justify-content:center; font-size:1.9rem;
  background:rgba(255,255,255,.16); border:2px solid rgba(255,255,255,.4);
  box-shadow:0 10px 26px rgba(0,0,0,.3);}
.verdict .v-label {font-family:'Sora',sans-serif; font-size:2.1rem; font-weight:800; line-height:1.1;}
.verdict .v-note {font-size:.98rem; opacity:.92; margin-top:5px;}
.verdict .v-meta {display:flex; justify-content:center; gap:10px; flex-wrap:wrap; margin-top:16px;}
.v-chip {background:rgba(0,0,0,.26); border:1px solid rgba(255,255,255,.3); border-radius:999px;
  padding:7px 15px; font-size:.88rem; font-weight:700;}
.conf-track {height:12px; border-radius:999px; background:rgba(255,255,255,.14);
  overflow:hidden; margin:4px 0 8px; border:1px solid rgba(255,255,255,.12);}
.conf-fill {height:100%; border-radius:999px; animation:barFill 1s .15s cubic-bezier(.2,.8,.3,1) both;}
.safe {background:linear-gradient(135deg,#0c6b3f,#0a4d2e 60%,#083c24); color:#e2ffef;
  border:1px solid rgba(74,222,128,.55); box-shadow:0 20px 44px rgba(10,90,50,.45);}
.safe .conf-fill {background:linear-gradient(90deg,#4ade80,#a7f3c9);}
.danger {background:linear-gradient(135deg,#a31621,#7a1018 60%,#5c0b12); color:#ffe9ea;
  border:1px solid rgba(248,113,113,.6); box-shadow:0 20px 44px rgba(140,20,30,.48);}
.danger .conf-fill {background:linear-gradient(90deg,#f87171,#fecaca);}
.unsure {background:linear-gradient(135deg,#8a6108,#664d03 60%,#4d3a02); color:#fff6d8;
  border:1px solid rgba(250,204,21,.55); box-shadow:0 20px 44px rgba(120,90,10,.45);}
.unsure .conf-fill {background:linear-gradient(90deg,#facc15,#fde68a);}
.empty-verdict {border:1.8px dashed rgba(255,255,255,.22); border-radius:22px; padding:38px 26px;
  text-align:center; background:rgba(255,255,255,.035);}
.empty-verdict .e-icon {font-size:2.6rem; margin-bottom:10px;}
.empty-verdict .e-title {font-family:'Sora',sans-serif; font-weight:700; font-size:1.15rem; color:#eef4ff;}
.empty-verdict .e-sub {color:#93a9cb; font-size:.92rem; margin-top:6px; line-height:1.55;}
.legend {display:flex; gap:8px; justify-content:center; flex-wrap:wrap; margin-top:16px;}
.legend span {font-size:.8rem; font-weight:600; padding:5px 12px; border-radius:999px;
  border:1px solid rgba(255,255,255,.18); background:rgba(255,255,255,.05);}

/* ---- how it works / footer ---- */
.steps {display:grid; grid-template-columns:repeat(4,1fr); gap:16px; margin:8px 0 6px;}
.step {background:linear-gradient(160deg,rgba(255,255,255,.07),rgba(255,255,255,.028));
  border:1px solid rgba(255,255,255,.12); border-radius:20px; padding:22px 20px;
  transition:transform .25s ease, border-color .25s ease;}
.step:hover {transform:translateY(-4px); border-color:rgba(20,184,166,.6);}
.step .num {width:38px; height:38px; border-radius:12px; display:flex; align-items:center;
  justify-content:center; font-family:'Sora',sans-serif; font-weight:800; color:#1a1206;
  background:linear-gradient(135deg,#ffb347,#ff7a18); box-shadow:0 8px 20px rgba(255,122,24,.4);
  margin-bottom:14px;}
.step h4 {margin:0 0 7px; font-size:1.02rem;}
.step p {margin:0; font-size:.9rem; line-height:1.6; color:#a9bedd;}
.footer {margin-top:34px; padding:22px 26px; border-radius:20px; text-align:center;
  background:rgba(255,255,255,.04); border:1px solid rgba(255,255,255,.1);
  color:#8fa6c8; font-size:.88rem; line-height:1.7;}
.footer b {color:#e8f1ff;}
hr {border-color:rgba(255,255,255,.12) !important;}

/* ---- responsive ---- */
@media (max-width: 900px) {
  .hero {grid-template-columns:1fr; padding:30px 24px;}
  .hero-visual, .hero-visual img {min-height:220px;}
  .stats, .steps {grid-template-columns:repeat(2,1fr);}
}
@media (max-width: 560px) {
  [data-testid="stMainBlockContainer"], .block-container {padding:1.1rem .9rem 2rem !important;}
  .hero {padding:26px 20px; border-radius:22px;}
  .hero h1 {font-size:2.35rem;}
  .stats {grid-template-columns:repeat(2,1fr); gap:11px;}
  .steps {grid-template-columns:1fr;}
  .card {padding:17px 12px;} .card .big {font-size:1.65rem;}
  [data-testid="stTab"] {padding:10px 8px !important; font-size:.88rem; flex:1 1 42%; text-align:center; justify-content:center;}
  .verdict .v-label {font-size:1.7rem;}
  .st-key-samples [data-testid="stHorizontalBlock"] {
    flex-direction:row !important; flex-wrap:nowrap; gap:10px !important;}
  .st-key-samples [data-testid="stColumn"] {
    flex:1 1 0 !important; min-width:0 !important; width:auto !important;}
  .stButton button {padding:13px 10px;}
}
@media (prefers-reduced-motion: reduce) {
  *, *::before, *::after {animation-duration:.01ms !important; animation-iteration-count:1 !important;
    transition-duration:.01ms !important;}
}
</style>
""", unsafe_allow_html=True)

st.markdown(f"""
<div class="hero">
  <div>
    <span class="badge"><span class="dot"></span> AI Road Safety · Live Model</span>
    <h1>Helmet<span class="grad">Check</span></h1>
    <p class="sub">One photo. One answer: <b>is the rider wearing a helmet?</b>
    Built for parking gates, fleet depots and traffic checks — a verdict in a
    tenth of a second, with the confidence shown honestly.</p>
    <div class="pills">
      <span class="pill">🎯 {ACC:.1f}% held-out accuracy</span>
      <span class="pill">⚡ ~0.1s per photo</span>
      <span class="pill">🎥 Live realtime camera</span>
      <span class="pill">📸 Photo · Video</span>
      <span class="pill">👥 Multi-rider detection</span>
      <span class="pill">🔍 Explainable heatmap</span>
      <span class="pill">🧾 Violation evidence PDF</span>
      <span class="pill">🌙 Night-mode enhancement</span>
      <span class="pill">🛡️ Safety score</span>
    </div>
  </div>
  <div class="hero-visual">
    <img src="data:image/jpeg;base64,{HERO_IMG}" alt="Rider wearing a helmet">
    <div class="scanline"></div>
    <div class="hero-chip">✅ Helmet detected
      <small>MobileNetV2 + SVM · calibrated confidence</small></div>
  </div>
</div>
<div class="stats">
  <div class="card"><div class="icon">🛡️</div><div class="big">42%</div>
    <div class="small">lower risk of death with a helmet (WHO)</div></div>
  <div class="card"><div class="icon">🧠</div><div class="big">69%</div>
    <div class="small">lower risk of head injury (WHO)</div></div>
  <div class="card"><div class="icon">🎯</div><div class="big">{ACC:.1f}%</div>
    <div class="small">held-out accuracy on {METRICS['test_images']} unseen crops</div></div>
  <div class="card"><div class="icon">🚨</div><div class="big">{RECALL:.1f}%</div>
    <div class="small">of no-helmet riders caught (recall)</div></div>
</div>
""", unsafe_allow_html=True)

if "history" not in st.session_state:
    st.session_state.history = []  # session checks for the dashboard
if "evidence" not in st.session_state:
    st.session_state.evidence = []  # flagged riders + photo evidence


def record(source, name, label, conf, location=""):
    now = datetime.now()
    st.session_state.history.append({
        "time": now.strftime("%H:%M:%S"),
        "timestamp": now.strftime("%Y-%m-%d %H:%M:%S"),
        "source": source, "location": location or "Not specified",
        "file": name, "verdict": label,
        "confidence_%": round(conf, 1)})


def capture_evidence(source, name, conf, img_bgr, location=""):
    """Store a flagged rider as timestamped photo evidence."""
    ok, buf = cv2.imencode(".jpg", img_bgr,
                           [cv2.IMWRITE_JPEG_QUALITY, 88])
    if ok:
        st.session_state.evidence.append({
            "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "source": source, "file": name, "verdict": "No Helmet",
            "confidence_%": round(conf, 1),
            "location": location or "Not specified",
            "image_jpeg": buf.tobytes()})


def section(eyebrow, title, sub=""):
    st.markdown(f'<div class="eyebrow">{eyebrow}</div>'
                f'<div class="sec-title">{title}</div>'
                + (f'<div class="sec-sub">{sub}</div>' if sub else ""),
                unsafe_allow_html=True)


def verdict_html(label, conf, secs, note):
    if conf < UNCERTAIN_BELOW:
        css, icon, shown = "unsure", "⚠️", "Unsure"
    elif label == "Helmet":
        css, icon, shown = "safe", "✅", "Helmet"
    else:
        css, icon, shown = "danger", "🚨", "No Helmet"
    return f"""
    <div class="verdict {css}">
      <div class="v-icon">{icon}</div>
      <div class="v-label">{shown}</div>
      <div class="v-note">{note}</div>
      <div class="v-meta">
        <span class="v-chip">{conf:.1f}% confident</span>
        <span class="v-chip">⚡ {secs:.2f}s</span>
      </div>
      <div class="conf-track" style="margin-top:18px">
        <div class="conf-fill" style="width:{conf:.1f}%"></div>
      </div>
    </div>"""


def show_verdict(name, img, source, key, location=""):
    # Multi-rider first: find every rider, classify each head.
    start = time.time()
    riders, annotated = check_multi(img)
    if len(riders) >= 2:
        secs = time.time() - start
        total, helmet_n, danger_n = summarise(riders)
        for r in riders:
            record(source, f"{name} rider #{r['index']}",
                   r["label"], r["confidence"], location)
            if r["label"] != "Helmet":
                capture_evidence(source, f"{name} rider #{r['index']}",
                                 r["confidence"], annotated, location)
        css = "danger" if danger_n else "safe"
        icon = "🚨" if danger_n else "✅"
        st.markdown(f"""
        <div class="verdict {css}">
          <div class="v-icon">{icon}</div>
          <div class="v-label">{total} riders · {helmet_n} helmet ·
          {danger_n} no helmet</div>
          <div class="v-note">{"Flag the red rider(s): no helmet."
          if danger_n else "All detected riders are wearing helmets."}</div>
          <div class="v-meta"><span class="v-chip">⚡ {secs:.2f}s</span>
          <span class="v-chip">👥 multi-rider</span></div>
          <div class="conf-track" style="margin-top:18px">
            <div class="conf-fill" style="width:{helmet_n/total*100:.0f}%">
            </div></div>
        </div>""", unsafe_allow_html=True)
        st.image(cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB),
                 use_container_width=True,
                 caption=f"{name} — green = helmet, red = no helmet")
        st.dataframe([{"rider": r["index"], "verdict": r["label"],
                       "confidence_%": round(r["confidence"], 1)}
                      for r in riders], use_container_width=True)
        return riders[0]["label"], riders[0]["confidence"]
    # 0-1 riders found: single-rider whole-photo verdict (fallback).
    start = time.time()
    label, conf = predict(img)
    secs = time.time() - start
    record(source, name, label, conf, location)
    if label != "Helmet" and conf >= UNCERTAIN_BELOW:
        flagged = img.copy()
        cv2.rectangle(flagged, (0, 0), (flagged.shape[1] - 1,
                                       flagged.shape[0] - 1),
                      (0, 0, 230), max(4, flagged.shape[1] // 160))
        cv2.putText(flagged, f"NO HELMET {conf:.0f}%",
                    (18, 52), cv2.FONT_HERSHEY_SIMPLEX, 1.3,
                    (0, 0, 230), 3, cv2.LINE_AA)
        capture_evidence(source, name, conf, flagged, location)
    if conf < UNCERTAIN_BELOW:
        note = "Low confidence — please use a clearer, closer photo."
    elif label == "Helmet":
        note = "Safe rider. Helmet on, good to go."
    else:
        note = "Flag this rider: no helmet detected."
    st.markdown(verdict_html(label, conf, secs, note),
                unsafe_allow_html=True)
    st.caption(f"{html.escape(str(name))}")
    if st.checkbox(f"Why? Show heatmap ({name})", key=f"heat_{key}"):
        with st.spinner("Covering patches one by one..."):
            heat = occlusion_heatmap(img)
        a, b = st.columns(2)
        a.image(cv2.cvtColor(img, cv2.COLOR_BGR2RGB), caption="Photo")
        b.image(cv2.cvtColor(heat, cv2.COLOR_BGR2RGB),
                caption="Bright = model looked here")
    else:
        st.image(cv2.cvtColor(img, cv2.COLOR_BGR2RGB),
                 use_container_width=True)
    return label, conf


tab_photo, tab_cam, tab_video, tab_dash = st.tabs(
    ["📸 Photo check", "🎥 Live camera", "🎬 Video check",
     "📊 Impact dashboard"])

with tab_photo:
    left, right = st.columns([1.05, 1], gap="large")
    with left:
        section("Step 1 · Upload", "Check a rider",
                "Drop one photo — or a whole batch from a gate camera. "
                "Group photos work too: every rider is found and "
                "checked separately, green/red boxes drawn.")
        uploaded = st.file_uploader(
            "Upload one or more photos (batch works)",
            type=["jpg", "jpeg", "png", "webp"],
            accept_multiple_files=True)
        st.caption("No photo handy? Try a sample:")
        samples = ["helmet_1.jpg", "no_helmet_1.jpg", "multi_riders.jpg",
                   "multi_mixed.jpg", "helmet_2.jpg", "no_helmet_2.jpg"]
        chosen = None
        with st.container(key="samples"):
            cols = st.columns(3)
            for i, name in enumerate(samples):
                if cols[i % 3].button(f"Sample {i+1}",
                                      use_container_width=True):
                    chosen = os.path.join(BASE, "samples", name)
        st.caption("Blurry or tiny heads get a low-confidence warning, "
                   "not a fake sure answer.")
        location = st.text_input(
            "📍 Checkpoint / location (goes on the evidence report)",
            placeholder="e.g. Miyapur signal, Hyderabad",
            key="checkpoint_location")
        night_mode = st.toggle(
            "🌙 Night / low-light enhancement",
            value=False, key="night_mode",
            help="CLAHE + gamma lift before detection. Dark photos "
                 "are auto-detected and suggested below.")
    images = []
    if uploaded:
        for f in uploaded:
            img = cv2.imdecode(np.frombuffer(f.read(), np.uint8),
                               cv2.IMREAD_COLOR)
            if img is None:
                st.error(f"Could not read {f.name} — try JPG or PNG.")
            else:
                images.append((f.name, img))
    if chosen:
        images.append((os.path.basename(chosen), cv2.imread(chosen)))
    with right:
        section("Step 2 · Result", "🔍 Verdict")
        if not images:
            st.markdown("""
            <div class="empty-verdict">
              <div class="e-icon">🪖</div>
              <div class="e-title">Waiting for a rider photo</div>
              <div class="e-sub">Upload a photo or tap a sample on the
              left. The verdict, confidence and heatmap appear here.</div>
              <div class="legend">
                <span>🟢 Helmet</span><span>🔴 No helmet</span>
                <span>🟡 Unsure</span>
              </div>
            </div>""", unsafe_allow_html=True)
        for i, (name, img) in enumerate(images):
            dark = is_low_light(img)
            if dark and not night_mode:
                st.warning(f"🌙 {name} looks low-light "
                           f"(brightness {brightness(img):.0f}/255). "
                           "Turn on Night-mode enhancement for a "
                           "fairer check.")
            if night_mode:
                enhanced = enhance_low_light(img)
                a, b = st.columns(2)
                a.image(cv2.cvtColor(img, cv2.COLOR_BGR2RGB),
                        caption=f"{name} — original")
                b.image(cv2.cvtColor(enhanced, cv2.COLOR_BGR2RGB),
                        caption="Night-mode enhanced (checked)")
                img = enhanced
            show_verdict(name, img, "photo", f"photo_{i}_{name}",
                         location=location)

with tab_cam:
    section("Live · Realtime", "Live camera — realtime detection",
            "Tap START, allow camera access, and point the "
            "<b>back camera</b> at riders. No photo to take: every "
            "rider is boxed live on the video — "
            "🟢 green = helmet, 🔴 red = no helmet, with confidence "
            "and a live count banner. A verdict appears only after "
            "the same rider is confirmed across frames, so objects "
            "are not misread as riders. HD back camera is requested; "
            "video stays smooth while detection runs in the "
            "background.")
    if WEBRTC_AVAILABLE:
        cam_choice = st.radio(
            "Camera", ["📷 Back camera (default)", "🤳 Front camera"],
            horizontal=True, key="live_cam_choice",
            help="Back camera opens by default on phones "
                 "(facingMode: environment). Laptops with only a "
                 "front camera fall back to it automatically.")
        facing = "environment" if cam_choice.startswith("📷") else "user"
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
            key=f"helmetcheck-live-{facing}",
            mode=WebRtcMode.SENDRECV,
            rtc_configuration=RTCConfiguration(
                {"iceServers": ice_servers}),
            media_stream_constraints={
                "video": {
                    # Back camera by default (phones); "ideal" so a
                    # laptop with only a front camera still works.
                    "facingMode": {"ideal": facing},
                    # HD/FHD back camera: inference downscales
                    # its own copy, display keeps full quality.
                    "width": {"ideal": 1920, "min": 1280},
                    "height": {"ideal": 1080, "min": 720},
                    "aspectRatio": {"ideal": 1.7777777778},
                    "frameRate": {"ideal": 30, "max": 30},
                },
                "audio": False,
            },
            video_processor_factory=LiveHelmetProcessor,
            async_processing=True,
        )
        if ctx.state.playing and ctx.video_processor:
            stats = ctx.video_processor.stats
            st.caption(
                f"🔴 LIVE — {stats['riders']} rider(s) in frame · "
                f"{stats['helmet']} helmet · "
                f"{stats['no_helmet']} no helmet · "
                f"{stats['inferences']} detection passes so far. "
                "Counts refresh as you move the camera.")
        else:
            st.caption("Press START above and allow camera permission. "
                       "On a phone the back camera opens by default — "
                       "point it at the road / riders.")
    else:
        st.warning("Live streaming component unavailable in this "
                   "environment — use the snapshot check below.")
    with st.expander("📸 Snapshot check (backup if live stream "
                     "cannot connect on your network)"):
        st.caption("Some networks block WebRTC video (a TURN server "
                   "would be needed). This backup takes one photo "
                   "and checks it the same way.")
        shot = st.camera_input("Take a photo")
        if shot is not None:
            img = cv2.imdecode(np.frombuffer(shot.read(), np.uint8),
                               cv2.IMREAD_COLOR)
            if img is not None:
                show_verdict("camera photo", img, "camera", "camera")

with tab_video:
    section("Batch over time", "Video check — frame sampling",
            "Upload a short clip (MP4/MOV/AVI). HelmetCheck samples "
            "frames evenly, checks each one, and reports the "
            "helmet / no-helmet split over time.")
    video = st.file_uploader("Upload a video",
                             type=["mp4", "mov", "avi", "mkv"])
    n_frames = st.slider("Frames to check", 4, 30, 12)
    if video is not None and st.button("▶ Check video",
                                       use_container_width=True):
        with tempfile.NamedTemporaryFile(
                delete=False, suffix=os.path.splitext(video.name)[1]) as tmp:
            tmp.write(video.read())
            tmp_path = tmp.name
        cap = cv2.VideoCapture(tmp_path)
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = cap.get(cv2.CAP_PROP_FPS) or 25
        if total <= 0:
            st.error("Could not read that video. Try MP4.")
        else:
            picks = np.linspace(0, total - 1, min(n_frames, total),
                                dtype=int)
            rows, thumbs = [], []
            bar = st.progress(0)
            for k, idx in enumerate(picks):
                cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
                ok, frame = cap.read()
                if not ok:
                    continue
                label, conf = predict(frame)
                record("video", f"{video.name} @{idx/fps:.1f}s",
                       label, conf)
                rows.append({"second": round(idx / fps, 1),
                             "verdict": label,
                             "confidence_%": round(conf, 1)})
                small = cv2.resize(frame, (320, 200))
                colour = (0, 200, 0) if label == "Helmet" else (0, 0, 230)
                cv2.rectangle(small, (0, 0), (319, 199), colour, 6)
                thumbs.append(cv2.cvtColor(small, cv2.COLOR_BGR2RGB))
                bar.progress((k + 1) / len(picks))
            cap.release()
            os.unlink(tmp_path)
            if rows:
                helmet_n = sum(r["verdict"] == "Helmet" for r in rows)
                pct = helmet_n / len(rows) * 100
                css = "safe" if helmet_n >= len(rows) / 2 else "danger"
                icon = "✅" if css == "safe" else "🚨"
                st.markdown(f"""
                <div class="verdict {css}">
                  <div class="v-icon">{icon}</div>
                  <div class="v-label">{helmet_n}/{len(rows)} frames
                  with helmet</div>
                  <div class="v-note">{pct:.0f}% of sampled frames show
                  a helmet</div>
                  <div class="conf-track" style="margin-top:18px">
                    <div class="conf-fill" style="width:{pct:.0f}%"></div>
                  </div>
                </div>""", unsafe_allow_html=True)
                st.dataframe(rows, use_container_width=True)
                st.image(thumbs, width=220,
                         caption=[f"{r['second']}s {r['verdict']}"
                                  for r in rows])

with tab_dash:
    section("Traffic police · Safety audit",
            "Police dashboard — this session",
            "Every check this session, counted live, with a safety "
            "score for the checkpoint and a timestamped evidence "
            "report (PDF) for every flagged rider — ready for human "
            "verification before any challan.")
    hist = st.session_state.history
    if not hist:
        st.markdown("""
        <div class="empty-verdict">
          <div class="e-icon">📊</div>
          <div class="e-title">No checks yet this session</div>
          <div class="e-sub">Check a photo, camera shot or video and
          compliance numbers, the audit table and a downloadable CSV
          report will appear here.</div>
        </div>""", unsafe_allow_html=True)
    else:
        total = len(hist)
        helmet_n = sum(h["verdict"] == "Helmet" for h in hist)
        danger_n = total - helmet_n
        st.markdown(f"""
        <div class="stats">
          <div class="card"><div class="icon">🏍️</div>
            <div class="big">{total}</div>
            <div class="small">riders checked</div></div>
          <div class="card"><div class="icon">✅</div>
            <div class="big">{helmet_n}</div>
            <div class="small">with helmet</div></div>
          <div class="card"><div class="icon">🚨</div>
            <div class="big">{danger_n}</div>
            <div class="small">no helmet flagged</div></div>
          <div class="card"><div class="icon">📈</div>
            <div class="big">{helmet_n/total*100:.0f}%</div>
            <div class="small">helmet compliance</div></div>
        </div>""", unsafe_allow_html=True)
        score = safety_score(hist)
        st.markdown(f"""
        <div class="verdict {'safe' if (score['score'] or 0) >= 70 else 'danger'}">
          <div class="v-icon">🛡️</div>
          <div class="v-label">Safety score {score['score']}/100 ·
          Grade {score['grade']}</div>
          <div class="v-note">{score['label']} — compliance %
          minus 2 points per flagged violation (cap 20).</div>
          <div class="conf-track" style="margin-top:18px">
            <div class="conf-fill" style="width:{score['score']}%"></div>
          </div>
        </div>""", unsafe_allow_html=True)
        by_source = {}
        for h in hist:
            by_source[h["source"]] = by_source.get(h["source"], 0) + 1
        st.caption("Checks by source: " + " · ".join(
            f"{k} {v}" for k, v in sorted(by_source.items()))
            + f" · 🧾 {len(st.session_state.evidence)} evidence "
              "photo(s) captured")
        st.dataframe(hist, use_container_width=True)
        loc = st.session_state.get("checkpoint_location", "")
        d1, d2, d3 = st.columns(3)
        d1.download_button(
            "🧾 Evidence report (PDF)",
            make_evidence_pdf(st.session_state.evidence, hist, loc),
            "helmetcheck_evidence_report.pdf", "application/pdf",
            use_container_width=True)
        d3.download_button(
            "📲 Shareable report card (PNG)",
            make_share_card(hist, loc),
            "helmetcheck_safety_report.png", "image/png",
            use_container_width=True)
        buf = io.StringIO()
        writer = csv.DictWriter(buf, fieldnames=list(hist[0].keys()))
        writer.writeheader()
        writer.writerows(hist)
        d2.download_button("⬇️ Session report (CSV)",
                           buf.getvalue(), "helmetcheck_report.csv",
                           "text/csv", use_container_width=True)

st.markdown("""
<div style="margin-top:38px">
  <div class="eyebrow">Under the hood</div>
  <div class="sec-title">How it works</div>
  <div class="sec-sub">Transfer learning, honestly evaluated — the same
  method as a production image classifier, small enough to run anywhere.</div>
</div>
<div class="steps">
  <div class="step"><div class="num">1</div><h4>👥 Find every rider</h4>
    <p>YOLO11n (960px) + YOLO11s (640px) person-detection ensemble + YuNet face detection locate each
    head — face-only misses helmeted riders, so we use both.</p></div>
  <div class="step"><div class="num">2</div><h4>🧠 MobileNetV2 features</h4>
    <p>Pretrained on ImageNet and frozen. We take its 1280 pooled
    features — no giant model to retrain.</p></div>
  <div class="step"><div class="num">3</div><h4>🎯 SVM classifier</h4>
    <p>A class-balanced SVM on those features, with threshold and
    confidence calibration chosen by cross-validation.</p></div>
  <div class="step"><div class="num">4</div><h4>🔍 Occlusion heatmap</h4>
    <p>Cover one patch at a time; bright areas changed the decision
    most — so judges can see <i>why</i>.</p></div>
</div>
""", unsafe_allow_html=True)

st.markdown(f"""
<div class="footer">
  <b>HelmetCheck</b> · Road Safety Hackathon 2027<br>
  Held-out test: <b>{ACC:.1f}% accuracy</b> ·
  {METRICS['test_balanced_accuracy']*100:.1f}% balanced accuracy ·
  AUC {METRICS['test_auc']:.3f} on {METRICS['test_images']} crops<br>
  Multi-rider: finds each rider in a group photo and checks every
  head separately (81.0% of annotated heads found in held-out group
  photos, 93.3% classified correctly). Violation evidence PDF, safety score, night-mode and shareable report card included. Next: number-plate reading.<br>
  Dataset: Hugging Face harijawahar/Helmet_Detection (Roboflow export) ·
  Helmets cut death risk by 42% (WHO) — wear one. 🪖
</div>
""", unsafe_allow_html=True)
