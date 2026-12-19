"""HelmetCheck v2 - Road Safety Hackathon 2027. Run: streamlit run app.py

Tabs: Photo check (batch + samples + heatmap) | Live camera |
Video check (frame sampling) | Impact dashboard (session stats +
downloadable report). Model: frozen MobileNetV2 pooled features +
RBF SVM, 95.4% held-out accuracy, 96.2% no-helmet recall.
"""
import csv
import io
import json
import os
import tempfile
import time
from datetime import datetime

import cv2
import numpy as np
import streamlit as st

from heatmap import occlusion_heatmap
from predict import UNCERTAIN_BELOW, predict

BASE = os.path.dirname(os.path.abspath(__file__))
METRICS = json.load(open(os.path.join(BASE, "model", "metrics.json")))
st.set_page_config(page_title="HelmetCheck", page_icon="🪖", layout="wide")

st.markdown("""
<style>
.stApp {background: linear-gradient(160deg,#0b1220 0%,#12233d 55%,#0e2a2a 100%);}
h1,h2,h3,p,li,label {color:#eef4ff !important;}
.hero {background:linear-gradient(90deg,#ff7a18,#ffb347);border-radius:20px;
 padding:26px 30px;margin-bottom:18px;box-shadow:0 10px 30px rgba(0,0,0,.35);}
.hero h1{color:#141414 !important;margin:0;font-size:2.6rem;}
.hero p{color:#2b2b2b !important;margin:6px 0 0;font-size:1.1rem;font-weight:600;}
.card{background:rgba(255,255,255,.07);border:1px solid rgba(255,255,255,.16);
 border-radius:16px;padding:18px;text-align:center;}
.card .big{font-size:2rem;font-weight:800;color:#ffb347;}
.card .small{font-size:.9rem;color:#c7d6f2;}
.stButton button{background:#ff7a18;color:#141414;font-weight:700;border:none;}
.stButton button p{color:#141414 !important;}
.verdict{border-radius:16px;padding:22px;text-align:center;font-size:1.8rem;font-weight:800;}
.safe{background:#0f5132;color:#d1fae5;}
.danger{background:#842029;color:#ffe3e3;}
.unsure{background:#664d03;color:#fff3cd;}
</style>
<div class="hero"><h1>🪖 HelmetCheck</h1>
<p>One photo. One answer: is the rider wearing a helmet?</p></div>
""", unsafe_allow_html=True)

if "history" not in st.session_state:
    st.session_state.history = []  # session checks for the dashboard


def record(source, name, label, conf):
    st.session_state.history.append({
        "time": datetime.now().strftime("%H:%M:%S"), "source": source,
        "file": name, "verdict": label, "confidence_%": round(conf, 1)})


def show_verdict(name, img, source, key):
    start = time.time()
    label, conf = predict(img)
    secs = time.time() - start
    record(source, name, label, conf)
    if conf < UNCERTAIN_BELOW:
        css, icon = "unsure", "⚠️"
        note = "Low confidence — please use a clearer, closer photo."
    elif label == "Helmet":
        css, icon, note = "safe", "✅", "Safe rider."
    else:
        css, icon, note = "danger", "🚨", "Flag this rider: no helmet."
    st.markdown(f'<div class="verdict {css}">{icon} {label}<br>'
                f'<span style="font-size:1.1rem">{conf:.1f}% confident'
                f' · {secs:.2f}s</span></div>', unsafe_allow_html=True)
    st.progress(conf / 100)
    st.caption(f"{name} — {note}")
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


c1, c2, c3, c4 = st.columns(4)
for col, big, small in [
    (c1, "42%", "lower risk of death with a helmet (WHO)"),
    (c2, "69%", "lower risk of head injury (WHO)"),
    (c3, f"{METRICS['test_accuracy']*100:.1f}%",
     f"held-out accuracy, {METRICS['test_images']} crops"),
    (c4, f"{METRICS['no_helmet_recall']*100:.1f}%",
     "of no-helmet riders caught (recall)"),
]:
    col.markdown(f'<div class="card"><div class="big">{big}</div>'
                 f'<div class="small">{small}</div></div>',
                 unsafe_allow_html=True)
st.write("")

tab_photo, tab_cam, tab_video, tab_dash = st.tabs(
    ["📸 Photo check", "🎥 Live camera", "🎬 Video check",
     "📊 Impact dashboard"])

with tab_photo:
    left, right = st.columns([1.15, 1])
    with left:
        st.subheader("Check a rider")
        uploaded = st.file_uploader(
            "Upload one or more photos (batch works)",
            type=["jpg", "jpeg", "png", "webp"],
            accept_multiple_files=True)
        st.caption("No photo handy? Try a sample:")
        samples = ["helmet_1.jpg", "no_helmet_1.jpg", "helmet_2.jpg",
                   "no_helmet_2.jpg", "helmet_3.jpg", "no_helmet_3.jpg"]
        chosen = None
        cols = st.columns(3)
        for i, name in enumerate(samples):
            if cols[i % 3].button(f"Sample {i+1}"):
                chosen = os.path.join(BASE, "samples", name)
        st.caption("Tip: a closer photo of the rider's head works best. "
                   "Blurry or tiny heads get a low-confidence warning, "
                   "not a fake sure answer.")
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
        st.subheader("🔍 Verdict")
        if not images:
            st.info("Upload a photo or tap a sample. "
                    "Green = helmet, red = no helmet, yellow = unsure.")
        for i, (name, img) in enumerate(images):
            show_verdict(name, img, "photo", f"photo_{i}_{name}")

with tab_cam:
    st.subheader("Live camera check")
    st.caption("Point the camera at a rider (or wear a helmet yourself), "
               "take a photo, get the verdict. Works on phone browsers "
               "with camera permission.")
    shot = st.camera_input("Take a photo")
    if shot is not None:
        img = cv2.imdecode(np.frombuffer(shot.read(), np.uint8),
                           cv2.IMREAD_COLOR)
        if img is not None:
            show_verdict("camera photo", img, "camera", "camera")

with tab_video:
    st.subheader("Video check — frame sampling")
    st.caption("Upload a short clip (MP4/MOV/AVI). HelmetCheck samples "
               "frames evenly, checks each one, and reports the "
               "helmet / no-helmet split over time.")
    video = st.file_uploader("Upload a video",
                             type=["mp4", "mov", "avi", "mkv"])
    n_frames = st.slider("Frames to check", 4, 30, 12)
    if video is not None and st.button("Check video"):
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
                st.markdown(
                    f'<div class="verdict '
                    f'{"safe" if helmet_n >= len(rows)/2 else "danger"}">'
                    f'{helmet_n}/{len(rows)} frames with helmet</div>',
                    unsafe_allow_html=True)
                st.dataframe(rows, use_container_width=True)
                st.image(thumbs, width=220,
                         caption=[f"{r['second']}s {r['verdict']}"
                                  for r in rows])

with tab_dash:
    st.subheader("Impact dashboard — this session")
    hist = st.session_state.history
    if not hist:
        st.info("No checks yet this session. Check a photo, camera shot "
                "or video and the numbers will appear here.")
    else:
        total = len(hist)
        helmet_n = sum(h["verdict"] == "Helmet" for h in hist)
        danger_n = total - helmet_n
        d1, d2, d3, d4 = st.columns(4)
        for col, big, small in [
            (d1, str(total), "riders checked"),
            (d2, str(helmet_n), "with helmet ✅"),
            (d3, str(danger_n), "no helmet 🚨 flagged"),
            (d4, f"{helmet_n/total*100:.0f}%", "helmet compliance"),
        ]:
            col.markdown(f'<div class="card"><div class="big">{big}</div>'
                         f'<div class="small">{small}</div></div>',
                         unsafe_allow_html=True)
        st.write("")
        st.dataframe(hist, use_container_width=True)
        buf = io.StringIO()
        writer = csv.DictWriter(buf, fieldnames=list(hist[0].keys()))
        writer.writeheader()
        writer.writerows(hist)
        st.download_button("⬇️ Download session report (CSV)",
                           buf.getvalue(), "helmetcheck_report.csv",
                           "text/csv")
        st.caption("At a parking gate or fleet depot, this report is the "
                   "daily safety audit: who was flagged, when, and how "
                   "confident the model was.")

st.divider()
st.subheader("How it works")
st.markdown("""
1. **Crop the head** using dataset bounding boxes, so the model learns the head, not the background.
2. **MobileNetV2 transfer learning** — pretrained on ImageNet, frozen; we take its 1280 pooled features.
3. **SVM classifier** on those features, threshold + confidence calibration chosen by cross-validation.
4. **Occlusion heatmap** — cover one patch at a time; bright areas changed the decision most.
""")
st.caption(
    f"Held-out test: {METRICS['test_accuracy']*100:.1f}% accuracy, "
    f"{METRICS['test_balanced_accuracy']*100:.1f}% balanced accuracy, "
    f"AUC {METRICS['test_auc']:.3f} on {METRICS['test_images']} crops. "
    "Version 2 checks one rider / head region per photo or video frame. "
    "Next: detect every rider in a full traffic frame + number-plate "
    "reading. Dataset: Hugging Face harijawahar/Helmet_Detection "
    "(Roboflow export).")
