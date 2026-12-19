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
from predict import (NO_HELMET_MIN_CONF, UNCERTAIN_BELOW, predict,
                     predict_state)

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
st.set_page_config(page_title="HelmetCheck — AI Helmet Detection",
                   page_icon="HC", layout="wide",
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

/* ---- professional / restrained overrides ---- */
.stApp {background:linear-gradient(180deg,#0b1220 0%,#0d1626 100%);}
h1,h2,h3,h4,.sec-title,.card .big,.verdict .v-label,.step .num {
  font-family:'Inter',system-ui,sans-serif !important; letter-spacing:-.01em;}
.hero {background:#101b2e; border:1px solid #22314d; border-radius:16px;
  box-shadow:none; animation:none;}
.hero::before {display:none;}
.hero h1 {font-weight:700;}
.hero h1 .grad {background:none; -webkit-text-fill-color:#e8a33d; color:#e8a33d;}
.badge {color:#cbd5e1; background:#16233a; border:1px solid #2b3d5c;
  letter-spacing:.1em;}
.badge .dot {background:#4ade80; animation:none; box-shadow:none;}
.pill {background:#16233a; border:1px solid #2b3d5c; border-radius:8px;
  backdrop-filter:none;}
.pill:hover {transform:none; border-color:#41597f;}
.hero-visual {border-radius:12px; border:1px solid #2b3d5c; box-shadow:none;}
.scanline {display:none;}
.hero-chip {background:rgba(10,26,18,.92); border:1px solid #2f5d43;
  border-radius:10px; animation:none; font-weight:600;}
.card,.step {background:#101b2e; border:1px solid #22314d;
  border-radius:12px; box-shadow:none;}
.card:hover,.step:hover {transform:none; border-color:#334a6e; box-shadow:none;}
.card .icon {font-size:.72rem; font-weight:700; letter-spacing:.14em;
  color:#94a3b8; margin-bottom:10px;}
.card .big {background:none; -webkit-text-fill-color:#f1f5f9;
  color:#f1f5f9; font-weight:700; font-size:2rem;}
.eyebrow {color:#e8a33d; letter-spacing:.14em;}
[data-testid="stTabs"] [role="tablist"] {background:#101b2e;
  border:1px solid #22314d; border-radius:12px; box-shadow:none;}
[data-testid="stTab"] {border-radius:8px !important;}
[data-testid="stTab"][aria-selected="true"] {background:#e8a33d !important;
  box-shadow:none;}
.stButton button,.stDownloadButton button {
  background:#e8a33d; border-radius:10px; box-shadow:none; font-weight:600;}
.stButton button:hover,.stDownloadButton button:hover {
  transform:none; filter:brightness(1.05); box-shadow:none;}
[data-testid="stFileUploaderDropzone"] {border:1.5px dashed #41597f !important;
  border-radius:12px !important;}
[data-testid="stFileUploaderDropzone"] button {background:#e8a33d !important;
  border-radius:8px !important; box-shadow:none;}
[data-testid="stImage"] img,[data-testid="stDataFrame"] {border-radius:12px;
  box-shadow:none;}
.verdict {border-radius:14px; animation:none; box-shadow:none !important;}
.verdict::before {display:none;}
.verdict .v-icon {width:52px; height:52px; font-size:1.5rem; font-weight:700;}
.verdict .v-label {font-size:1.8rem; font-weight:700;}
.step .num {background:#e8a33d; border-radius:8px; box-shadow:none;
  width:32px; height:32px;}
.footer {border-radius:12px;}

/* ---- simplified above-the-fold (judge feedback) ---- */
.hero {padding:30px 34px; margin-bottom:16px; gap:24px;}
.hero h1 {font-size:clamp(2.4rem,4.6vw,3.6rem); margin:14px 0 10px;}
.hero .sub {font-size:1.05rem; max-width:520px;}
.pills {margin-top:16px; gap:8px;}
.hero-visual, .hero-visual img {min-height:230px;}
.hero-chip small {color:#c9ecd6;}
.stats-hero {grid-template-columns:repeat(2,1fr); max-width:760px;
  margin:0 auto 10px; gap:14px;}
.stats-hero .card {padding:18px 16px;}
.stats-hero .card .big {font-size:2.1rem;}
.who-line {text-align:center; color:#94a3b8; font-size:.86rem;
  margin:0 auto 22px; max-width:760px; line-height:1.5;}
.who-line b {color:#cbd5e1; font-weight:600;}

/* Tabs must read as buttons, not plain text (mobile screenshot feedback) */
[data-testid="stTabs"] [role="tablist"] {gap:8px; padding:8px;}
[data-testid="stTab"] {
  background:#1a2a44 !important; border:1.5px solid #4a628a !important;
  border-radius:10px !important; min-height:52px; padding:12px 18px !important;
  align-items:center; justify-content:center; box-shadow:0 2px 8px rgba(0,0,0,.35);}
[data-testid="stTab"] p {color:#f1f5f9 !important; font-weight:700 !important;}
[data-testid="stTab"]:hover {background:#22385c !important;
  border-color:#e8a33d !important;}
[data-testid="stTab"][aria-selected="true"] {
  background:#e8a33d !important; border-color:#f5c26b !important;
  box-shadow:0 4px 14px rgba(232,163,61,.35);}
[data-testid="stTab"][aria-selected="true"] p {color:#1a1206 !important;}
[data-testid="stTab"]:focus-visible {outline:3px solid #f5c26b !important;
  outline-offset:2px;}

/* Every action button: visible border, contrast, touch target */
.stButton button,.stDownloadButton button {
  border:1.5px solid #f0b65a !important; min-height:50px;
  box-shadow:0 3px 10px rgba(0,0,0,.35); font-weight:700;}
.stButton button:hover,.stDownloadButton button:hover {
  border-color:#ffd08a !important; box-shadow:0 5px 16px rgba(232,163,61,.35);}
/* Sample buttons: secondary outline style so primary actions pop */
.st-key-samples .stButton button {
  background:#1a2a44 !important; border:1.5px solid #5b7aa8 !important;
  box-shadow:0 2px 8px rgba(0,0,0,.35);}
.st-key-samples .stButton button p {color:#f1f5f9 !important;}
.st-key-samples .stButton button:hover {
  background:#22385c !important; border-color:#e8a33d !important;}
[data-testid="stFileUploaderDropzone"] {
  background:#101b2e !important; border:2px dashed #5b7aa8 !important;}
[data-testid="stFileUploaderDropzone"] button {
  border:1.5px solid #f0b65a !important; min-height:48px;
  padding:12px 24px !important; font-size:1rem !important;}
[data-testid="stCameraInput"] button {
  background:#e8a33d !important; color:#1a1206 !important;
  border:1.5px solid #f0b65a !important; min-height:50px;
  padding:12px 24px !important; font-size:1rem !important;}
@media (max-width: 900px) {
  .hero-visual, .hero-visual img {min-height:190px;}
}
@media (max-width: 560px) {
  .hero {padding:22px 18px;}
  .hero h1 {font-size:2.2rem;}
  .hero-visual, .hero-visual img {min-height:170px;}
  .stats-hero {gap:10px;}
  .stats-hero .card {padding:15px 10px;}
  .stats-hero .card .big {font-size:1.8rem;}
  [data-testid="stTab"] {flex:1 1 44%; min-height:54px;
    padding:12px 8px !important; font-size:.95rem;}
  .who-line {font-size:.82rem; margin-bottom:18px;}
}

/* ---- SQUARE CLICKABLE BOXES: every button/tab/control ----
   User feedback: buttons must look like square boxes you can
   press, not soft pills or plain text. Sharp corners, thick
   border, solid fill, hard bottom shadow; pressing moves the
   box down and collapses the shadow (physical button feel). */
.stButton > button,
.stDownloadButton > button,
[data-testid="stBaseButton-secondary"],
[data-testid="stBaseButton-primary"],
[data-testid="stFileUploaderDropzone"] button,
[data-testid="stCameraInput"] button {
  border-radius:6px !important;
  border:2px solid #f5c26b !important;
  background:#e8a33d !important;
  color:#1a1206 !important;
  min-height:54px !important;
  padding:14px 20px !important;
  font-size:1rem !important; font-weight:800 !important;
  letter-spacing:.01em;
  box-shadow:0 5px 0 #8a5a14, 0 10px 18px rgba(0,0,0,.45) !important;
  cursor:pointer !important;
  transition:transform .08s ease, box-shadow .08s ease,
             background .15s ease !important;}
.stButton > button p, .stDownloadButton > button p,
[data-testid="stFileUploaderDropzone"] button *,
[data-testid="stCameraInput"] button * {
  color:#1a1206 !important; font-weight:800 !important;}
.stButton > button:hover, .stDownloadButton > button:hover,
[data-testid="stFileUploaderDropzone"] button:hover,
[data-testid="stCameraInput"] button:hover {
  background:#f2b04e !important; border-color:#ffd08a !important;
  transform:translateY(-1px);
  box-shadow:0 6px 0 #8a5a14, 0 14px 22px rgba(0,0,0,.5) !important;}
.stButton > button:active, .stDownloadButton > button:active,
[data-testid="stFileUploaderDropzone"] button:active,
[data-testid="stCameraInput"] button:active {
  transform:translateY(4px) !important;
  box-shadow:0 1px 0 #8a5a14, inset 0 2px 6px rgba(0,0,0,.35) !important;}
.stButton > button:focus-visible,
.stDownloadButton > button:focus-visible {
  outline:3px solid #ffffff !important; outline-offset:2px !important;}
/* Sample buttons: same square box, navy fill */
.st-key-samples .stButton > button {
  background:#1d3050 !important; border:2px solid #7d9cc4 !important;
  box-shadow:0 5px 0 #0a1626, 0 10px 18px rgba(0,0,0,.45) !important;}
.st-key-samples .stButton > button p {color:#ffffff !important;}
.st-key-samples .stButton > button:hover {
  background:#274069 !important; border-color:#e8a33d !important;
  box-shadow:0 6px 0 #0a1626, 0 14px 22px rgba(0,0,0,.5) !important;}
.st-key-samples .stButton > button:active {
  box-shadow:0 1px 0 #0a1626, inset 0 2px 6px rgba(0,0,0,.4) !important;}

/* Tabs: equal square boxes filling the bar */
[data-testid="stTabs"] [role="tablist"] {
  gap:10px !important; padding:10px !important;
  border-radius:8px !important; border:2px solid #334a6e !important;
  background:#0d1829 !important;}
[data-testid="stTab"] {
  flex:1 1 0 !important;
  border-radius:6px !important;
  border:2px solid #7d9cc4 !important;
  background:#1d3050 !important;
  min-height:56px !important; padding:14px 10px !important;
  align-items:center; justify-content:center; text-align:center;
  box-shadow:0 5px 0 #0a1626, 0 10px 18px rgba(0,0,0,.45) !important;
  cursor:pointer !important;
  transition:transform .08s ease, box-shadow .08s ease,
             background .15s ease !important;}
[data-testid="stTab"] p {
  color:#ffffff !important; font-weight:800 !important;
  font-size:.98rem !important;}
[data-testid="stTab"]:hover {
  background:#274069 !important; border-color:#e8a33d !important;
  transform:translateY(-1px);
  box-shadow:0 6px 0 #0a1626, 0 14px 22px rgba(0,0,0,.5) !important;}
[data-testid="stTab"]:active {
  transform:translateY(4px) !important;
  box-shadow:0 1px 0 #0a1626, inset 0 2px 6px rgba(0,0,0,.4) !important;}
[data-testid="stTab"][aria-selected="true"] {
  background:#e8a33d !important; border-color:#f5c26b !important;
  box-shadow:0 5px 0 #8a5a14, 0 10px 18px rgba(0,0,0,.45) !important;}
[data-testid="stTab"][aria-selected="true"] p {color:#1a1206 !important;}
[data-testid="stTab"][aria-selected="true"]:active {
  box-shadow:0 1px 0 #8a5a14, inset 0 2px 6px rgba(0,0,0,.35) !important;}

/* Radio / toggle / checkbox options: boxed, clearly tappable */
[data-testid="stRadio"] [role="radiogroup"] label,
[data-testid="stCheckbox"] label {
  background:#16263f !important; border:2px solid #4a628a !important;
  border-radius:6px !important; padding:12px 14px !important;
  margin:0 8px 8px 0 !important; cursor:pointer !important;
  box-shadow:0 4px 0 #0a1626 !important; min-height:50px;
  align-items:center;
  transition:transform .08s ease, box-shadow .08s ease,
             border-color .15s ease !important;}
[data-testid="stRadio"] [role="radiogroup"] label:hover,
[data-testid="stCheckbox"] label:hover {
  border-color:#e8a33d !important; background:#1d3050 !important;}
[data-testid="stRadio"] [role="radiogroup"] label:active,
[data-testid="stCheckbox"] label:active {
  transform:translateY(3px);
  box-shadow:0 1px 0 #0a1626 !important;}
[data-testid="stRadio"] [role="radiogroup"] label:has(input:checked),
[data-testid="stCheckbox"] label:has(input:checked) {
  border-color:#e8a33d !important; background:#2a2113 !important;}

/* Select / text input / expander header: square bordered boxes */
[data-testid="stSelectbox"] [data-baseweb="select"] > div,
[data-testid="stTextInput"] input {
  border-radius:6px !important; border:2px solid #4a628a !important;
  background:#101b2e !important; min-height:52px !important;
  box-shadow:0 4px 0 #0a1626 !important;}
[data-testid="stExpander"] details {
  border:2px solid #4a628a !important; border-radius:6px !important;
  background:#101b2e !important;
  box-shadow:0 4px 0 #0a1626 !important;}
[data-testid="stExpander"] summary {
  min-height:54px; padding:14px 16px !important; cursor:pointer !important;
  font-weight:700 !important;}
[data-testid="stExpander"] summary:active {transform:translateY(2px);}
/* Upload dropzone: square dashed box */
[data-testid="stFileUploaderDropzone"] {
  border-radius:6px !important; border-width:2px !important;}
/* Hero pills are labels, not buttons: flatten so only real
   buttons look pressable */
.pill {border-radius:4px; box-shadow:none; cursor:default;}
@media (max-width: 560px) {
  [data-testid="stTab"] {flex:1 1 42% !important; min-height:58px !important;
    padding:14px 6px !important;}
  [data-testid="stTab"] p {font-size:.95rem !important;}
  .stButton > button, .stDownloadButton > button {
    min-height:56px !important; padding:14px 10px !important;}
  [data-testid="stRadio"] [role="radiogroup"] label,
  [data-testid="stCheckbox"] label {width:100%; margin-right:0 !important;}
}
</style>
""", unsafe_allow_html=True)

st.markdown(f"""
<div class="hero">
  <div>
    <span class="badge"><span class="dot"></span> Road Safety · Live Demo</span>
    <h1>Helmet<span class="grad">Check</span></h1>
    <p class="sub">Is the rider wearing a helmet? Check a <b>photo, video
    or live camera</b> — every rider is checked separately, and uncertain
    cases go to human review, never an automatic violation.</p>
    <div class="pills">
      <span class="pill">Photo check</span>
      <span class="pill">Live camera</span>
      <span class="pill">Evidence report</span>
    </div>
  </div>
  <div class="hero-visual">
    <img src="data:image/jpeg;base64,{HERO_IMG}" alt="Rider wearing a helmet">
    <div class="hero-chip">Helmet detected
      <small>Rider wearing a helmet</small></div>
  </div>
</div>
<div class="stats stats-hero">
  <div class="card"><div class="icon">ACCURACY</div><div class="big">{ACC:.1f}%</div>
    <div class="small">on {METRICS['test_images']} unseen test images</div></div>
  <div class="card"><div class="icon">NO-HELMET CAUGHT</div><div class="big">{RECALL:.1f}%</div>
    <div class="small">of riders without a helmet were flagged</div></div>
</div>
<p class="who-line">Why it matters: helmets reduce the risk of death by
<b>42%</b> and head injury by <b>69%</b> (WHO).</p>
""", unsafe_allow_html=True)

_missing_models = validate_models()
if _missing_models:
    st.error("Model files missing: " + ", ".join(_missing_models)
             + " — detection is unavailable until they are restored.")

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
        "file": name, "verdict": label, "state": label,
        "confidence_%": round(conf, 1)})


def _jpeg(img_bgr):
    ok, buf = cv2.imencode(".jpg", img_bgr,
                           [cv2.IMWRITE_JPEG_QUALITY, 88])
    return buf.tobytes() if ok else None


def capture_evidence(source, name, conf, annotated, location="",
                     original=None, track_id=None, state="No Helmet"):
    """Flagged rider -> auditable evidence event (ID + hashes)."""
    if st.session_state.get("privacy_blur"):
        annotated = privacy_blur(annotated)
        if original is not None:
            original = privacy_blur(original)
    st.session_state.evidence.append(make_event(
        source, state, conf, location=location, file=name,
        original_jpeg=_jpeg(original) if original is not None else None,
        annotated_jpeg=_jpeg(annotated), track_id=track_id))


def section(eyebrow, title, sub=""):
    st.markdown(f'<div class="eyebrow">{eyebrow}</div>'
                f'<div class="sec-title">{title}</div>'
                + (f'<div class="sec-sub">{sub}</div>' if sub else ""),
                unsafe_allow_html=True)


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
        .voice-btn {{background:#e8a33d;color:#1a1206;
          border:2px solid #f5c26b;border-radius:6px;
          padding:14px 22px;font-size:16px;font-weight:800;cursor:pointer;
          width:100%;min-height:54px;
          box-shadow:0 5px 0 #8a5a14,0 10px 18px rgba(0,0,0,.45);
          transition:transform .08s ease,box-shadow .08s ease;}}
        .voice-btn:hover {{background:#f2b04e;transform:translateY(-1px);
          box-shadow:0 6px 0 #8a5a14,0 14px 22px rgba(0,0,0,.5);}}
        .voice-btn:active {{transform:translateY(4px);
          box-shadow:0 1px 0 #8a5a14,inset 0 2px 6px rgba(0,0,0,.35);}}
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
      <div class="conf-track" style="margin-top:18px">
        <div class="conf-fill" style="width:{conf:.1f}%"></div>
      </div>
    </div>"""


def show_verdict(name, img, source, key, location="", mode="auto"):
    """Per-rider verdict. NO unsafe whole-image fallback:

    - riders detected -> each classified, yellow = Needs Review
    - none detected -> Needs Review (never guess from whole photo)
    - mode="closeup" (user-declared single head crop) -> classify
      the crop directly; this is the training distribution.
    """
    start = time.time()
    if mode == "closeup":
        state, conf = predict_state(img)
        secs = time.time() - start
        record(source, name, state, conf, location)
        if state == "No Helmet":
            capture_evidence(source, name, conf, img, location,
                             original=img)
        note = {"Helmet": "Safe rider. Helmet on, good to go.",
                "No Helmet": "Flag this rider: no helmet detected.",
                "Needs Review": "Low confidence — clearer, closer "
                                "photo please."}[state]
        st.markdown(verdict_html(state, conf, secs, note),
                    unsafe_allow_html=True)
        st.caption(f"{html.escape(str(name))} · close-up mode")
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
        return state, conf
    try:
        riders, annotated = check_multi(img)
    except Exception:
        logger.exception("photo inference failed for %s", name)
        st.error("Detection failed for this photo — please retry. "
                 "The failure was logged, not hidden.")
        return "Needs Review", 0.0
    secs = time.time() - start
    if not riders:
        record(source, name, "Needs Review", 0.0, location)
        st.markdown(verdict_html(
            "Needs Review", 0.0, secs,
            "No rider detected — not guessing from the whole photo. "
            "Use a clearer road photo, or Close-up mode for a "
            "single head crop."), unsafe_allow_html=True)
        st.image(cv2.cvtColor(img, cv2.COLOR_BGR2RGB),
                 use_container_width=True, caption=name)
        return "Needs Review", 0.0
    total, helmet_n, danger_n, review_n = summarise(riders)
    for r in riders:
        record(source, f"{name} rider #{r['index']}", r["state"],
               r["confidence"], location)
        if r["state"] == "No Helmet":
            capture_evidence(source, f"{name} rider #{r['index']}",
                             r["confidence"], annotated, location,
                             original=img)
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
      <div class="v-meta"><span class="v-chip">{secs:.2f}s</span>
      <span class="v-chip">Per-rider analysis</span></div>
      <div class="conf-track" style="margin-top:18px">
        <div class="conf-fill" style="width:{helmet_n/max(total,1)*100:.0f}%">
        </div></div>
    </div>""", unsafe_allow_html=True)
    alerts = scene_alerts(riders)
    if alerts:
        annotated = annotate_scene(annotated, alerts)
        for alert in alerts:
            st.warning(alert["message"])
    shown = privacy_blur(annotated) if st.session_state.get(
        "privacy_blur") else annotated
    st.image(cv2.cvtColor(shown, cv2.COLOR_BGR2RGB),
             use_container_width=True,
             caption=f"{name} — green: helmet · red: no helmet · "
                     "yellow: needs review · purple: scene flag")
    st.dataframe([{"rider": r["index"], "verdict": r["state"],
                   "confidence_%": round(r["confidence"], 1),
                   "on_motorcycle": bool(r.get("on_motorcycle"))}
                  for r in riders], use_container_width=True)
    voice_button(riders, alerts, key)
    return riders[0]["state"], riders[0]["confidence"]


tab_judge, tab_photo, tab_cam, tab_video, tab_dash = st.tabs(
    ["Judge demo", "Photo check", "Live camera",
     "Video check", "Impact dashboard"])

with tab_judge:
    section("One tap · 60 seconds", "Judge demo mode",
            "Runs the full story on bundled samples: group riders, "
            "responsible Needs Review and voice alert. "
            "No upload needed.")
    if st.button("Run judge demo", use_container_width=True,
                 key="judge_demo_run"):
        st.session_state.judge_demo = True
    if st.session_state.get("judge_demo"):
        st.markdown("**Step 1 — Group photo, per-rider verdicts**")
        demo_img = cv2.imread(os.path.join(
            BASE, "samples", "multi_riders.jpg"))
        show_verdict("multi_riders.jpg", demo_img, "judge-demo",
                     "judge1", "Miyapur signal, Hyderabad")
        st.markdown("**Step 2 — No motorcycle in frame = "
                    "Needs Review, never a false violation**")
        demo_img2 = cv2.imread(os.path.join(
            BASE, "samples", "multi_mixed.jpg"))
        show_verdict("multi_mixed.jpg", demo_img2, "judge-demo",
                     "judge2", "Miyapur signal, Hyderabad")
        st.markdown("**Step 3 — What judges just saw:** per-rider "
                    "boxes, triple-riding review flag, "
                    "Hindi/Telugu/English voice alert, and "
                    "evidence recorded in the dashboard tab.")

with tab_photo:
    left, right = st.columns([1.05, 1], gap="large")
    with left:
        section("Step 1 · Upload", "Check a rider",
                "Drop one photo — or a whole batch from a gate camera. "
                "Group photos work too: every rider is found and "
                "checked separately, green/red/yellow boxes drawn.")
        uploaded = st.file_uploader(
            "Upload one or more photos (batch works)",
            type=["jpg", "jpeg", "png", "webp"],
            accept_multiple_files=True)
        st.caption("No photo handy? Try a sample:")
        samples = ["sample_helmet.jpg", "sample_no_helmet.jpg",
                   "multi_riders.jpg", "multi_mixed.jpg",
                   "helmet_3.jpg", "no_helmet_3.jpg"]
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
            "Checkpoint / location (goes on the evidence report)",
            placeholder="e.g. Miyapur signal, Hyderabad",
            key="checkpoint_location")
        mode_label = st.radio(
            "Photo type", ["Road / group photo (auto per-rider)",
                           "Close-up single head crop"],
            key="photo_mode",
            help="Road mode never guesses from the whole photo if "
                 "no rider is found — it says Needs Review.")
        privacy = st.toggle(
            "Privacy blur (faces/plates on shown + evidence images)",
            value=False, key="privacy_blur")
        night_mode = st.toggle(
            "Night / low-light enhancement",
            value=False, key="night_mode",
            help="CLAHE + gamma lift before detection. Dark photos "
                 "are auto-detected and suggested below.")
    images = []
    if uploaded:
        for f in uploaded:
            try:
                img = validate_image_bytes(f.read(), f.name)
                images.append((f.name, img))
            except ValueError as exc:
                st.error(f"{f.name}: {exc}")
    if chosen:
        images.append((os.path.basename(chosen), cv2.imread(chosen)))
    with right:
        section("Step 2 · Result", "Verdict")
        if not images:
            st.markdown("""
            <div class="empty-verdict">
              <div class="e-icon">HC</div>
              <div class="e-title">Waiting for a rider photo</div>
              <div class="e-sub">Upload a photo or tap a sample on the
              left. The verdict, confidence and heatmap appear here.</div>
              <div class="legend">
                <span>Green: Helmet</span><span>Red: No helmet</span>
                <span>Yellow: Needs review</span>
              </div>
            </div>""", unsafe_allow_html=True)
        for i, (name, img) in enumerate(images):
            dark = is_low_light(img)
            if dark and not night_mode:
                st.warning(f"{name} looks low-light "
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
                         location=location,
                         mode="closeup" if mode_label.startswith("Close-up")
                         else "auto")

with tab_cam:
    section("Live · Realtime", "Live camera — realtime detection",
            "Tap START, allow camera access, and point the "
            "<b>back camera</b> at riders. No photo to take: every "
            "rider is boxed live on the video — "
            "Green = helmet, red = no helmet, yellow = needs review, with confidence "
            "and a live count banner. A verdict appears only after "
            "the same rider is confirmed across frames, so objects "
            "are not misread as riders. Stable HD (1280×720) is "
            "requested by default — Full HD pixelates over WebRTC; "
            "video stays smooth while detection runs in the "
            "background.")
    if WEBRTC_AVAILABLE:
        cam_choice = st.radio(
            "Camera", ["Back camera (default)", "Front camera"],
            horizontal=True, key="live_cam_choice",
            help="Back camera opens by default on phones "
                 "(facingMode: environment). Laptops with only a "
                 "front camera fall back to it automatically.")
        facing = "environment" if cam_choice.startswith("Back") else "user"
        quality = st.radio(
            "Video quality", list(QUALITY_PROFILES),
            index=list(QUALITY_PROFILES).index(DEFAULT_QUALITY),
            horizontal=True, key="live_quality",
            help="Stable HD is clearest on most networks. Full HD "
                 "is not offered: it pixelates badly over WebRTC. "
                 "If video still blocks/freezes, pick Smooth.")
        st.caption(QUALITY_PROFILES[quality]["help"])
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
                f"{stats['inferences']} detection passes so far. "
                "Counts refresh as you move the camera.")
        else:
            st.caption("Press START above and allow camera permission. "
                       "On a phone the back camera opens by default — "
                       "point it at the road / riders.")
    else:
        st.warning("Live streaming component unavailable in this "
                   "environment — use the snapshot check below.")
    with st.expander("Snapshot check (backup if live stream "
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
    section("Batch over time", "Video check — per-rider tracking",
            "Upload a short clip (MP4/MOV/AVI, max 100 MB). Every "
            "rider is detected per frame, tracked with a persistent "
            "ID, and violations are deduped — one event per rider, "
            "timestamped. Green: helmet · red: no helmet · yellow: needs review.")
    video = st.file_uploader("Upload a video",
                             type=["mp4", "mov", "avi", "mkv"])
    n_frames = st.slider("Frames to check", 4, 60, 24)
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
            stats = result["stats"]
            for t in result["tracks"]:
                record("video",
                       f"{video.name} rider #{t['track_id']}",
                       t["state"], t["confidence"],
                       st.session_state.get("checkpoint_location", ""))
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
            if result["events"]:
                st.dataframe(
                    [{"track": e["track_id"], "state": e["state"],
                      "confidence_%": e["confidence"],
                      "first_seen_s": round(e["first_seen"], 1),
                      "confirmed_s": round(e["confirmed_at"], 1)}
                     for e in result["events"]],
                    use_container_width=True)
            if result["annotated_path"]:
                with open(result["annotated_path"], "rb") as fh:
                    annotated_bytes = fh.read()
                st.video(annotated_bytes)
                st.download_button(
                    "Annotated video (MP4)", annotated_bytes,
                    "helmetcheck_annotated.mp4", "video/mp4",
                    use_container_width=True)
                os.unlink(result["annotated_path"])
        except ValueError as exc:
            st.error(str(exc))
        except Exception:
            logger.exception("video analysis failed")
            st.error("Video analysis failed — the error was logged. "
                     "Try a shorter MP4 clip.")
        finally:
            if tmp_path and os.path.exists(tmp_path):
                os.unlink(tmp_path)

with tab_dash:
    section("Review · Safety audit",
            "Review dashboard — this session",
            "Every check counted live. Needs Review is separate — "
            "never a violation. Safety score (experimental): "
            "compliance % over decided riders minus 2 points per "
            "violation (cap 20). Evidence is for human verification "
            "before any challan.")
    hist_all = st.session_state.history
    if not hist_all:
        st.markdown("""
        <div class="empty-verdict">
          <div class="e-icon">—</div>
          <div class="e-title">No checks yet this session</div>
          <div class="e-sub">Check a photo, camera shot or video and
          compliance, trends, filters and exports appear here.</div>
        </div>""", unsafe_allow_html=True)
    else:
        f1, f2, f3 = st.columns(3)
        src = f1.selectbox("Source", ["All"] + sorted(
            {h["source"] for h in hist_all}), key="dash_src")
        loc_f = f2.selectbox("Checkpoint", ["All"] + sorted(
            {h["location"] for h in hist_all}), key="dash_loc")
        state_f = f3.selectbox(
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
          <div class="card"><div class="icon">RECALL</div>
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
              <div class="conf-track" style="margin-top:18px">
                <div class="conf-fill" style="width:{score['score']}%"></div>
              </div>
            </div>""", unsafe_allow_html=True)
        ch1, ch2 = st.columns(2)
        with ch1:
            st.caption("Compliance % by hour")
            by_hour = compliance_by_hour(hist)
            if by_hour:
                st.bar_chart(by_hour)
            st.caption("Confidence distribution")
            st.bar_chart(confidence_histogram(hist))
        with ch2:
            st.caption("Violations by day")
            by_day = violations_by_day(hist)
            if by_day:
                st.bar_chart(by_day)
            st.caption("Checkpoint comparison")
            st.dataframe(
                [{"checkpoint": k, **v} for k, v in
                 checkpoint_comparison(hist).items()],
                use_container_width=True)
        st.caption(f"{len(st.session_state.evidence)} evidence "
                   f"event(s) · model {MODEL_VERSION}")
        if hist:
            st.dataframe(hist, use_container_width=True)
        loc = st.session_state.get("checkpoint_location", "")
        d1, d2, d3, d4 = st.columns(4)
        d1.download_button(
            "Evidence PDF",
            make_evidence_pdf(st.session_state.evidence, hist, loc),
            "helmetcheck_evidence_report.pdf", "application/pdf",
            use_container_width=True)
        buf = io.StringIO()
        if hist:
            writer = csv.DictWriter(buf, fieldnames=list(hist[0].keys()))
            writer.writeheader(); writer.writerows(hist)
        d2.download_button("Session CSV", buf.getvalue(),
                           "helmetcheck_report.csv", "text/csv",
                           use_container_width=True)
        d3.download_button(
            "Evidence JSON",
            events_to_json(st.session_state.evidence),
            "helmetcheck_evidence.json", "application/json",
            use_container_width=True)
        d4.download_button(
            "Share card PNG", make_share_card(hist, loc),
            "helmetcheck_safety_report.png", "image/png",
            use_container_width=True)
        st.download_button(
            "Evidence CSV (IDs + hashes)",
            events_to_csv(st.session_state.evidence),
            "helmetcheck_evidence.csv", "text/csv",
            use_container_width=True)

st.markdown("""
<div style="margin-top:38px">
  <div class="eyebrow">Under the hood</div>
  <div class="sec-title">How it works</div>
  <div class="sec-sub">Transfer learning, honestly evaluated — the same
  method as a production image classifier, small enough to run anywhere.</div>
</div>
<div class="steps">
  <div class="step"><div class="num">1</div><h4>Find every rider</h4>
    <p>YOLO11n (960px) + YOLO11s (640px) person-detection ensemble + YuNet face detection locate each
    head — face-only misses helmeted riders, so we use both.</p></div>
  <div class="step"><div class="num">2</div><h4>MobileNetV2 features</h4>
    <p>Pretrained on ImageNet and frozen. We take its 1280 pooled
    features — no giant model to retrain.</p></div>
  <div class="step"><div class="num">3</div><h4>SVM classifier</h4>
    <p>A class-balanced SVM on those features, with threshold and
    confidence calibration chosen by cross-validation.</p></div>
  <div class="step"><div class="num">4</div><h4>Occlusion heatmap</h4>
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
  photos, 93.3% classified correctly). Three states: Helmet / No Helmet / Needs Review — uncertain is never a violation. Evidence events carry IDs + SHA-256 hashes for human review.<br>
  Dataset: Hugging Face harijawahar/Helmet_Detection (Roboflow export) ·
  Helmets cut death risk by 42% (WHO).
</div>
""", unsafe_allow_html=True)
