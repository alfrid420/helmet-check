# 🪖 HelmetCheck — Road Safety Hackathon 2027

**One photo. One answer: is the rider wearing a helmet?**

Live demo: https://helmet-check.streamlit.app/

Upload a rider photo, open the **live camera** (true realtime
stream — back camera by default on phones, every rider boxed
green/red/yellow live on the video, no photo to take), or upload a video →
per-rider **Helmet / No Helmet / Needs Review** verdicts with calibrated
confidence. **Group photos work too:** every rider is found and checked
separately, with green/red/yellow boxes and a rider count. Plus a heatmap
showing which part of the photo the model looked at, a review dashboard,
and downloadable evidence reports (PDF/CSV/JSON).


## Submission guide — 8 sections

### 1. Problem and theme
Theme: protecting two-wheeler riders and pedestrians. Helmet
use cuts death risk by about 42% and head-injury risk by about
69% (WHO), but manual checking at signals and gates does not
scale. Full problem statement: `IDEA_DOCUMENT.md`.

### 2. Solution and users
Demo, Photo, Live camera, Video and Report tabs. Every rider
gets Helmet, No Helmet or Needs Review. Users: traffic
checkpoints, colleges, offices and delivery fleets. Uncertain
or unassociated people are never violations, and there is no
automatic challan.

### 3. How it works
YOLO11 ensemble + YuNet find riders and motorcycles; motorcycle
association decides violation eligibility; MobileNetV2 features
+ SVM classify each head crop; precision-first thresholds give
the three states. Photo mode uses a high-recall 1600px + flip
ensemble; live mode uses a separate strict fast profile with
temporal confirmation. Detail: `ARCHITECTURE.md`.

### 4. Dataset and training
Public Hugging Face `harijawahar/Helmet_Detection` dataset
(Roboflow export, 1,518 images, COCO Helmet/NOHelmet boxes),
credited here and in `EVALUATION.md`. Head crops train the
classifier; YOLO11/YuNet/MobileNetV2 are pretrained models used
via ONNX. Held-out splits are never trained on.

### 5. Results and evidence
Single-rider: 95.4% accuracy on 583 held-out crops, 96.2%
no-helmet recall. Multi-rider: final recall, precision proxy,
F1, extras and matched classification on 86 group photos / 311
annotated heads are in `EVALUATION.md` and
`deployment_simulation/report.json`. Simulated checkpoint feed:
`DEPLOYMENT_READINESS.md`. No real roadside pilot yet.

### 6. Demo, video and pitch
Live demo: https://helmet-check.streamlit.app/ · Repository:
https://github.com/alfrid420/helmet-check · Pitch deck:
`HelmetCheck_Pitch_Deck.pdf` · Demo video (≤2 min, 20/70/30):
Drive link in `SUBMISSION_PACK.md`.

### 7. Run it
`pip install -r requirements.txt` then
`streamlit run app.py`. Tests: `pytest -q tests`.
Simulation: `python checkpoint_simulation.py`.
The optional FastAPI service (`api.py`) has no authentication
and is local/demo only — bind `127.0.0.1`.

### 8. Limitations, safety and future
Multi-rider recall is not near-perfect; tiny, distant or
occluded heads are missed and crowded scenes add Needs Review
boxes. Human verification is required before any action.
Future: more Indian traffic data, fine-tuned detector,
supervised gate pilot against the acceptance gates in
`DEPLOYMENT_READINESS.md`, then checkpoint rollout.


## Latest additions — only 3 (Riders / Pedestrians theme)

Deliberately capped at three additions; quality over feature count:

1. **Triple-riding review flag** — when **≥3 associated riders** are
   grouped on one motorcycle, that motorcycle gets a **purple outline**
   labelled “TRIPLE RIDING - REVIEW”. It is a human-review flag only,
   **not an auto-challan**, and it does not change any rider's helmet
   verdict (`differentiators.py`).
2. **Hindi / Telugu / English voice alert** — pick a language and tap
   to play; speech runs in the browser via `speechSynthesis`
   (en-IN / hi-IN / te-IN), no server TTS. Priority: triple-riding →
   no-helmet → Needs Review → all-helmet. A **Needs Review scene never
   says “safe”** — it asks for a manual check.
3. **One-tap Demo tab** — the **first tab** in the app. One tap
   runs the full story on bundled samples with no upload: a group
   sample with per-rider verdicts, then a no-motorcycle sample that
   correctly returns **Needs Review** (never a false violation), with
   the voice alert available on each result.

**Explicitly NOT added** (quality over feature count): helmet strap/quality check, child-age detection, speed / wrong-side detection, impact calculator, map, and offline mode. We have no labels or camera calibration to support those claims honestly, so we did not fake them.

**65 tests passed** (`pytest -q tests`). Headline numbers unchanged:
**95.4%** single-rider accuracy, **96.2%** no-helmet recall,
**82.6%** multi-rider heads found, **91.4%** matched riders correct.

![HelmetCheck Demo tab](screenshots_judge_demo.png)

![HelmetCheck Demo run](screenshots_judge_demo_run.png)

## v7 upgrade — reliability & responsible AI
- **Three states everywhere:** 🟢 Helmet · 🔴 No Helmet · 🟡 Needs
  Review. Low-confidence riders are Needs Review — never counted as
  violations, excluded from compliance/safety-score denominators.
- **No unsafe fallback:** if no rider is detected in a road/group
  photo the answer is Needs Review, not a whole-photo guess.
  Close-up mode exists explicitly for single head crops.
- **Video:** per-rider detection + persistent track IDs + deduped
  timestamped violation events + annotated MP4 playback/download.
- **Evidence events:** unique ID, SHA-256 of original + annotated
  images, timestamp+timezone, checkpoint, model version, human
  review status + audit history; PDF/CSV/JSON exports. AI evidence
  only — never an automatic challan.
- **Dashboard:** source/checkpoint/state filters, compliance by
  hour, violations by day, checkpoint comparison, confidence
  distribution. Safety score is experimental (see formula below).
- **Hardening:** 10 MB photo / 100 MB video limits, corrupted-file
  handling, model-file validation, structured logging, privacy
  blur toggle (faces; experimental plate-region heuristic).
- **Tests + CI:** **65 tests passed** — `pytest -q tests` (suite in `tests/`), GitHub
  Actions in `.github/workflows/tests.yml`. The legacy script-style
  `test_live_camera.py` in the repo root is excluded from CI (it
  writes a screenshot) — run it manually with
  `python test_live_camera.py`; CI only syntax-checks it and
  `benchmark.py`. Performance: `PERFORMANCE.md` (regenerate with
  `python benchmark.py`; not run in CI, timings are
  machine-dependent and it rewrites that file).
- **Optional API — ⚠️ NO AUTHENTICATION, LOCAL/DEMO ONLY:**
  `pip install -r requirements-api.txt` then
  `uvicorn api:app --host 127.0.0.1 --port 8000` (`/health`,
  `/predict`). The FastAPI service has **no auth and no rate
  limiting — do not expose it publicly** (no public host, no
  `--host 0.0.0.0` on an open network) unless proper security
  (auth, rate limiting, TLS) is added first. See `ARCHITECTURE.md`.
- Architecture diagram: `ARCHITECTURE.md` · Pitch: `PITCH.md` ·
  Plan/audit: `UPGRADE_PLAN.md`.

**Winning-impact features (v6):**
- 🧾 **Violation evidence report (PDF)** — every flagged no-helmet
  rider is captured with timestamp, checkpoint/location, confidence
  and the annotated photo; one click downloads a review-ready PDF
  (summary page + one evidence page per violation, with a
  human-verification disclaimer — AI evidence, not auto-challan).
- 🛡️ **Safety score (experimental)** — one 0–100 checkpoint score
  with grade (A+ to E): compliance % over decided riders
  (Helmet + No Helmet; Needs Review excluded) minus 2 points per
  flagged violation, penalty capped at 20, floor 0.
- 🌙 **Night / low-light enhancement** — CLAHE + gamma lift toggle;
  dark photos are auto-detected (brightness check) and suggested.
  Before/after shown side by side, detection runs on the enhanced
  image.
- 📊 **Review dashboard** — compliance, violations, safety
  score, checks by source, evidence count, CSV + evidence PDF +
  📲 shareable PNG report card for WhatsApp/LinkedIn.

![HelmetCheck live camera](screenshots_live.png)

![HelmetCheck multi-rider](screenshots_multi.png)

![HelmetCheck review dashboard](screenshots_police_dashboard.png)

![HelmetCheck night mode](screenshots_night_mode.png)

![HelmetCheck verdict](screenshots_verdict.png)

Premium dark UI, fully responsive — desktop and mobile:

![HelmetCheck home](screenshots_home.png)

![HelmetCheck mobile](screenshots_mobile.png)

## Why it matters
- Wearing a helmet reduces the risk of **death by 42%** and **head injury by 69%** (WHO).
- Manual checking at every signal does not scale. A camera + model can flag
  no-helmet riders automatically — for enforcement, parking-gate checks, and
  fleet/delivery-rider safety audits.

## Result (honest, held-out)
| Metric | v1 | **v2** |
|---|---|---|
| Test accuracy | 90.9% | **95.4%** |
| Balanced accuracy | 91.6% | **95.7%** |
| No-helmet recall | 92.4% (73/79) | **96.2% (76/79)** |
| Helmet recall | 90.7% (457/504) | **95.2% (480/504)** |
| AUC | — | **0.988** |
| Held-out test crops | 583 | 583 (504 helmet, 79 no-helmet) |
| Confusion | TP 457 · TN 73 · FP 6 · FN 47 | TP 480 · TN 76 · FP 3 · FN 24 |
| Speed (CPU, no GPU) | ~1 sec/photo | `predict` 11–15 ms median per head crop; staged photo ensemble a few seconds per group photo on this VM (median 3.6 s under load in simulation; live profile separate and fast); live ~3.7 detection passes/s (see `PERFORMANCE.md`) |

5-fold cross-validation inside the train split: **95.7% accuracy**.
The decision threshold and confidence calibration were chosen on
cross-validation only — the held-out test set was never used for tuning.

## Multi-rider detection (v3)
A face detector alone misses most helmeted riders — the helmet covers
the face. So v3 combines two lightweight CPU detectors:
1. **YOLO11n (960px) + YOLO11s (640px) person-detection ensemble** (Ultralytics ONNX, COCO-pretrained) —
   head region = top-centre square of each person box.
2. **YuNet face detection** (OpenCV Zoo ONNX, 228 KB) — face box
   expanded upward to include where a helmet would sit.
Boxes are merged/de-duplicated, each head crop is classified by the
95.4% model, and the app draws green/red/yellow boxes with confidence and
counts riders. No rider found → Needs Review (v7: never a whole-photo guess).

**Honest multi-rider evaluation** (`eval_multi.py`, held-out
valid+test group photos, 86 images, 311 annotated heads):
- **82.6%** of annotated heads found (257/311)
- **91.4%** of matched riders classified correctly
  (helmet 210/226, no-helmet 25/26)
- Extra detections happen in crowded scenes (background people,
  unlabelled riders — dataset annotations are incomplete there).
Single-rider accuracy stays **95.4%** as before.

## What improved in v2
1. **Pooled features, not logits** — v1 classified on MobileNetV2's 1000
   ImageNet class scores. v2 uses the 1280-d pooled features from just
   before that layer: richer visual features, far better separation.
2. **SVM classifier** (RBF kernel, class-balanced) instead of logistic
   regression — it won cross-validation against logistic regression,
   augmentation-trained variants, and flip test-time augmentation.
3. **Calibrated confidence + uncertainty band** — confidence is
   Platt-calibrated and capped at 99.9% (a calibrated estimate, not
   certainty); below 65% confidence the app asks for a clearer
   photo instead of faking a sure answer.
4. **Live camera tab (v5, realtime; hardened after phone
   testing)** — WebRTC stream (`streamlit-webrtc`), **Stable HD
   back camera by default** (`facingMode: environment`,
   1280×720 @ 24 fps with hard constraint maximums; front camera
   selectable, laptops fall back automatically). Full HD is
   deliberately not offered: on a real phone 1920×1080@30
   collapsed into grey pixelation because the WebRTC return
   encoder cannot carry it. A **Video quality** selector offers
   Stable HD (default), Smooth 960×540@20 for weak networks, and
   High detail 1600×900@24 for strong Wi-Fi; returned frames are
   downscaled to the profile width and encoder bitrate defaults
   are raised per profile (aiortc VP8 otherwise starts at
   500 kbps). Every rider is boxed live on the video —
   green = helmet, red = no helmet — with confidence and a live
   count banner. No shutter/photo step. Live uses a strict,
   fast profile (single YOLO11n pass, high person/face gates,
   plausibility + person/face corroboration) instead of the
   photo ensemble, plus **temporal confirmation**: the same
   rider must be seen consistently across detection passes
   before any verdict is shown, so objects are not misread as
   riders. Inference runs in a background thread on the
   freshest frame (frame skipping, adaptive input size) while
   the video plays smoothly — measured ~3.7 detection passes/s
   (live profile, `PERFORMANCE.md`; was ~1). A snapshot check is
   kept as backup for networks that block WebRTC (some need a
   TURN relay — set `TURN_URLS`/`TURN_USERNAME`/`TURN_CREDENTIAL`
   in Streamlit secrets and it is used automatically).
5. **Video (v7)** — upload a clip; riders are detected per
   sampled frame, tracked with persistent IDs, and collapsed into
   deduped timestamped violation events, with annotated MP4
   playback/download.
6. **Review dashboard + evidence report (v6)** — session compliance,
   experimental safety score (0–100, graded; compliance % over
   decided riders − 2/violation, penalty capped at 20, floor 0), timestamped violation evidence PDF
   with annotated photos, CSV audit, shareable PNG report card.
7. **Night-mode enhancement (v6)** — CLAHE + gamma for low-light
   photos, auto-suggested when brightness is low.
8. **Finer heatmap** — 9×9 occlusion grid, smoothed, overlay only
   where the model actually looked.

## How it works
1. **Crop the head** — dataset COCO bounding boxes crop each head, so the
   model learns the head region, not the background. (`prepare_data.py`)
2. **MobileNetV2 transfer learning** — pretrained on ImageNet, frozen.
   It turns each crop into 1280 pooled features. (`features.py`,
   OpenCV DNN + ONNX, no TensorFlow needed)
3. **SVM on those features** — threshold + Platt calibration from
   5-fold CV, exported to plain NumPy arrays so the app needs no
   scikit-learn at run time. (`train.py`, `predict.py`)
4. **Occlusion heatmap** — cover one patch at a time and re-predict;
   bright areas changed the decision most. (`heatmap.py`)

## Run it
```bash
pip install -r requirements.txt
streamlit run app.py
```
Tabs: 🏆 Demo (first tab, one tap, no upload) ·
📸 Photo (batch + samples) · 🎥 Live camera
(realtime WebRTC, back camera default) · 🎬 Video ·
📊 Impact / review dashboard + evidence PDF/CSV/JSON exports.

Live-camera test (simulated stream, no webcam needed):
```bash
python test_live_camera.py   # feeds sample frames through the
                             # exact per-frame live code path
```

Retrain from scratch:
```bash
pip install scikit-learn onnx   # training-time only
python make_features_model.py   # expose pooled features in the ONNX
python prepare_data.py          # crop heads from data/raw COCO boxes
python train.py                 # CV threshold/calibration, train SVM,
                                # print held-out metrics
```

## Dataset
Hugging Face `harijawahar/Helmet_Detection` — Roboflow export, 1,518 images,
COCO boxes (Helmet / NOHelmet). The originally planned Kaggle dataset
(`andrewmvd`) requires Kaggle login, so this public alternative was used and
is credited here. Train split (1,292 crops) trains the model;
valid+test (583 crops) are held out.

## Honest limitation
Multi-rider detection finds about **81% of annotated heads** in
held-out group photos — tiny, distant or heavily occluded riders can
be missed, and crowded scenes may add extra boxes. Very blurry/tiny
heads return a low-confidence warning by design.

## Future work
- Improve multi-rider recall (fine-tuned head detector)
- Number-plate reading for automatic challan / gate entry
- Rain augmentation, Indian traffic fine-tuning (night enhancement shipped in v6)

## Project structure
```
app.py                    Streamlit UI (photo/live camera/video/dashboard)
core.py                   Three states, upload validation, privacy blur
tracking.py               IoU tracker, persistent rider IDs, deduped events
events.py                 Evidence events: ID, SHA-256, review status, export
dashboard.py              Dashboard aggregation (filters, charts data)
differentiators.py        Triple-riding review flag (purple outline),
                          Hindi/Telugu/English voice-alert text/logic
video_analysis.py         Per-rider video detection + annotated MP4
api.py                    FastAPI demo API (NO AUTH - local/demo only)
evidence.py               Evidence PDF, safety score, night enhancement,
                          shareable report card
live_camera.py            Realtime WebRTC processor (Stable HD default,
                          background inference, green/red/yellow overlay)
test_live_camera.py       Simulated-stream test for the live path
multi_rider.py            YOLO11n+s ensemble + YuNet face -> per-rider verdicts
eval_multi.py             Honest multi-rider evaluation (valid+test)
predict.py                Helmet / No Helmet + calibrated confidence
heatmap.py                Occlusion heatmap (explainability)
features.py               Frozen MobileNetV2 pooled features (OpenCV DNN)
make_features_model.py    Expose pooled features in the ONNX model
prepare_data.py           COCO boxes -> helmet / no_helmet head crops
train.py                  CV + SVM training, held-out metrics
benchmark.py              Measured performance report (PERFORMANCE.md)
tests/                    pytest suite, 65 tests passed (run: pytest -q tests)
.github/workflows/        CI (tests.yml; legacy test_live_camera.py
                          excluded, benchmark.py syntax-checked only)
model/                    mobilenetv2_features.onnx, head.npz, metrics.json,
                          yolo11n.onnx, yolo11s_fp16.onnx,
                          face_detection_yunet_2023mar.onnx
samples/                  Demo photos + heatmaps
```
## Real-world test
Before demoing, run `REAL_WORLD_TEST_CHECKLIST.md` (Android, laptop, weak network) and record pass/fail honestly.
