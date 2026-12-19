"""HelmetCheck - Road Safety Hackathon 2027. Run: streamlit run app.py"""
import os

import cv2
import numpy as np
import streamlit as st

from heatmap import occlusion_heatmap
from predict import predict

BASE = os.path.dirname(os.path.abspath(__file__))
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
</style>
<div class="hero"><h1>🪖 HelmetCheck</h1>
<p>One photo. One answer: is the rider wearing a helmet?</p></div>
""", unsafe_allow_html=True)

c1, c2, c3, c4 = st.columns(4)
for col, big, small in [
    (c1, "42%", "lower risk of death with a helmet (WHO)"),
    (c2, "69%", "lower risk of head injury (WHO)"),
    (c3, "90.9%", "test accuracy, 583 held-out crops"),
    (c4, "1 sec", "photo to verdict, runs on CPU"),
]:
    col.markdown(f'<div class="card"><div class="big">{big}</div>'
                 f'<div class="small">{small}</div></div>',
                 unsafe_allow_html=True)

st.write("")
left, right = st.columns([1.15, 1])

with left:
    st.subheader("📸 Check a rider")
    uploaded = st.file_uploader("Upload one or more photos",
                                type=["jpg", "jpeg", "png"],
                                accept_multiple_files=True)
    st.caption("No photo handy? Try a sample:")
    sample_cols = st.columns(3)
    chosen = None
    for i, name in enumerate(["helmet_1.jpg", "no_helmet_1.jpg", "helmet_2.jpg"]):
        if sample_cols[i].button(f"Sample {i+1}"):
            chosen = os.path.join(BASE, "samples", name)

images = []
if uploaded:
    for f in uploaded:
        img = cv2.imdecode(np.frombuffer(f.read(), np.uint8), cv2.IMREAD_COLOR)
        if img is not None:
            images.append((f.name, img))
if chosen:
    images.append((os.path.basename(chosen), cv2.imread(chosen)))

with right:
    st.subheader("🔍 Verdict")
    if not images:
        st.info("Upload a photo or tap a sample. Green = helmet, red = no helmet.")
    for name, img in images:
        label, conf = predict(img)
        css = "safe" if label == "Helmet" else "danger"
        icon = "✅" if label == "Helmet" else "🚨"
        st.markdown(f'<div class="verdict {css}">{icon} {label}<br>'
                    f'<span style="font-size:1.1rem">{conf:.1f}% confident</span></div>',
                    unsafe_allow_html=True)
        st.progress(conf / 100)
        st.caption(name)
        show_heat = st.checkbox(f"Why? Show heatmap ({name})", key=f"heat_{name}")
        if show_heat:
            with st.spinner("Covering patches one by one..."):
                heat = occlusion_heatmap(img)
            a, b = st.columns(2)
            a.image(cv2.cvtColor(img, cv2.COLOR_BGR2RGB), caption="Photo")
            b.image(cv2.cvtColor(heat, cv2.COLOR_BGR2RGB),
                    caption="Bright = model looked here")
        else:
            st.image(cv2.cvtColor(img, cv2.COLOR_BGR2RGB), use_container_width=True)

st.divider()
st.subheader("How it works")
st.markdown("""
1. **Crop the head** using dataset bounding boxes, so the model learns the head, not the background.
2. **MobileNetV2 transfer learning** — pretrained on ImageNet, frozen; only the final layer is trained.
3. **Occlusion heatmap** — cover one patch at a time; bright areas changed the decision most.
""")
st.caption("Version 1 checks one rider / head region per photo. "
           "Next: video detection for every rider + number-plate reading. "
           "Dataset: Hugging Face harijawahar/Helmet_Detection (Roboflow export).")
