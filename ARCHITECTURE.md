# HelmetCheck — Architecture

HelmetCheck answers one question per rider — **Helmet, No Helmet, or
Needs Review** — from a photo, a live camera stream, or a video. It is
a CPU-only, ONNX-everywhere design: no GPU, no TensorFlow, and no
scikit-learn at run time. The Streamlit app is the primary demo; a
lightweight FastAPI service (`api.py`) exposes the same models over
HTTP for integration demos.

Honest headline numbers (held-out data, never used for tuning):
single-rider classifier **95.4%** accuracy on 583 held-out head crops;
multi-rider detection finds **81.0%** of annotated heads (252/311) in
held-out group photos, and **93.3%** of matched riders are classified
correctly; no-helmet recall is **96.2%** (76/79). **65 tests passed**
(`pytest -q tests`). Details and caveats are in
[Limitations](#limitations).

**Latest additions — only 3** (Riders / Pedestrians theme, quality
over feature count): (1) triple-riding review flag, (2)
Hindi/Telugu/English voice alert, (3) one-tap Judge Demo tab — see
`differentiators.py` and the Judge Demo tab in `app.py`.
**Explicitly NOT added** (quality over feature count): helmet strap/quality check, child-age detection, speed / wrong-side detection, impact calculator, map, and offline mode. We have no labels or camera calibration to support those claims honestly, so we did not fake them.

## System diagram

```mermaid
flowchart TD
    subgraph Inputs
        PHOTO["Photo upload<br/>(batch + samples)"]
        LIVE["Live camera<br/>WebRTC, back camera default"]
        VIDEO["Video upload<br/>(sampled frames)"]
        APIIN["HTTP client<br/>POST /predict"]
    end

    subgraph UI["Streamlit app (app.py) — primary demo"]
        TABS["Tabs: Judge demo (first) · Photo · Live · Video · Dashboard"]
        DASH["Impact / review dashboard<br/>compliance, safety score (experimental),<br/>CSV + shareable report card"]
    end

    subgraph API["FastAPI service (api.py) — demo-only, no auth"]
        HEALTH["GET /health<br/>model files present?"]
        PREDICT["POST /predict<br/>10 MB limit, structured errors"]
    end

    subgraph Core["Shared core"]
        CORE["core.py<br/>classify_state · validate_image_bytes<br/>MODEL_VERSION"]
        TRACK["tracking.py<br/>IoU tracker, rider IDs"]
        EVENTS["events.py<br/>deduped, timestamped events"]
        DIFF["differentiators.py<br/>triple-riding review flag<br/>voice-alert text/logic"]
    end

    subgraph Vision["Vision pipeline (CPU, ONNX)"]
        NIGHT["Night enhancement (evidence.py)<br/>CLAHE + gamma, auto-suggested"]
        DETECT["multi_rider.py<br/>YOLO11n@960 + YOLO11s-fp16@640<br/>person ensemble + YuNet faces<br/>merge / de-duplicate head boxes"]
        FEAT["features.py<br/>frozen MobileNetV2 ONNX<br/>1280-d pooled features"]
        SVM["predict.py<br/>RBF SVM (NumPy export)<br/>Platt-calibrated confidence"]
        HEAT["heatmap.py<br/>9x9 occlusion explainability"]
    end

    subgraph Outputs
        VERDICT["Per-rider verdicts<br/>green / red / yellow boxes<br/>+ calibrated confidence"]
        EVIDENCE["Evidence PDF (evidence.py)<br/>timestamp, location, photo<br/>human-verification disclaimer"]
        SCORE["Safety score 0-100 (A+ to E, experimental)<br/>compliance % over decided riders<br/>- 2/violation, penalty cap 20, floor 0"]
    end

    PHOTO --> TABS
    LIVE --> TABS
    VIDEO --> TABS
    TABS --> NIGHT
    APIIN --> PREDICT
    PREDICT --> CORE
    TABS --> CORE
    NIGHT --> DETECT
    DETECT --> FEAT
    FEAT --> SVM
    SVM --> CORE
    CORE --> VERDICT
    VERDICT --> DIFF
    DIFF --> TABS
    VERDICT --> DASH
    VERDICT --> EVIDENCE
    VERDICT --> SCORE
    VIDEO --> TRACK
    LIVE --> TRACK
    TRACK --> EVENTS
    EVENTS --> DASH
    SVM -.-> HEAT
    HEAT -.-> TABS
```

## Components

| Component | File(s) | Role |
|---|---|---|
| Streamlit UI | `app.py` | Photo check (batch + samples), live camera, video check, impact/review dashboard. Premium dark UI, responsive on desktop and mobile. |
| Judge Demo + differentiators | `app.py` (first tab), `differentiators.py` | One-tap demo on bundled samples: group sample → no-motorcycle sample (Needs Review, never a false violation) → voice alert. `scene_alerts` groups associated riders by overlapping motorcycle box (IoU ≥ 0.35); ≥3 riders on one motorcycle = triple-riding **review flag** drawn as a purple outline — not an auto-challan, helmet verdicts unchanged. Voice alert: Hindi/Telugu/English text + BCP-47 lang (`hi-IN`/`te-IN`/`en-IN`) spoken in-browser via `speechSynthesis` on tap (no server TTS); priority triple → no-helmet → Needs Review → safe, so Needs Review never says “safe”. Screenshots: `screenshots_judge_demo.png`, `screenshots_judge_demo_run.png`. |
| Live camera | `live_camera.py` | Realtime WebRTC processor (`streamlit-webrtc`): **Stable HD 1280×720@24fps back camera by default** on phones (`facingMode: environment`, hard constraint maximums; Full HD deliberately not offered — it pixelates over WebRTC), quality selector (Smooth 960×540@20 weak network / High detail 1600×900@24 strong Wi-Fi), front camera selectable, laptop fallback. Returned frames are downscaled to the profile width and aiortc encoder bitrate defaults are raised per profile. Inference runs in a background thread on the freshest frame (frame skipping, adaptive input size); temporal confirmation requires the same rider across detection passes before a verdict is shown. Snapshot check is the backup when WebRTC is blocked (optional TURN relay via Streamlit secrets). |
| Multi-rider detection | `multi_rider.py` | Finds every rider's head. Photo profile: YOLO11n @960px + YOLO11s-fp16 @640px person ensemble (head = top-centre square of the person box) merged with YuNet face boxes (expanded upward to include a possible helmet), de-duplicated by IoU/containment. Live profile: one fast YOLO11n pass with strict confidence gates, plausibility filters, and person/face corroboration, so chairs/doors/posters do not become "riders". |
| Feature extraction | `features.py` | Frozen ImageNet MobileNetV2 (ONNX, OpenCV DNN) → 1280-d pooled features per head crop. Thread-locked; the ONNX exposes the pooled tensor as a second output (`make_features_model.py`). |
| Classifier | `predict.py` | RBF-kernel SVM trained on the pooled features, exported to plain NumPy arrays (`model/head.npz`) with Platt calibration. Decision threshold and calibration chosen by 5-fold cross-validation inside the training split only. Confidence is capped at 99.9% (calibrated estimate, not certainty). Below 65% confidence the state is **Needs Review**, not a forced verdict. |
| Explainability | `heatmap.py` | 9×9 occlusion grid: cover one patch at a time, re-predict, show which regions changed the decision. |
| Evidence & impact | `evidence.py` | Violation evidence PDF (summary page + one page per flagged rider: timestamp, checkpoint/location, confidence, annotated photo, human-verification disclaimer), safety score, night/low-light enhancement (CLAHE + gamma, auto-suggested from a brightness check, before/after shown), shareable PNG report card. No new dependencies (OpenCV + PIL). |
| Shared core | `core.py` | Single source of truth used by both the app and the API: `classify_state` (Helmet / No Helmet / Needs Review), `validate_image_bytes` (upload validation), `MODEL_VERSION`. |
| Tracking & events | `tracking.py`, `events.py` | Two-stage IoU association (ByteTrack-style: confident detections match first, then remaining tracks may match low-confidence ones) with stable track IDs; a violation event is emitted once per track, only after the no-helmet label is confirmed across multiple observations — one rider in 30 frames is one event, not 30 dashboard rows. Each event (`events.py`) carries a unique ID, SHA-256 of the original and annotated images, timezone-aware timestamp, checkpoint, model version, confidence, human-review status (`pending_human_review` → verified / rejected / needs clearer evidence), and an audit trail, with JSON/CSV export. The tracker interface allows swapping in full ByteTrack later. |
| HTTP API | `api.py`, `requirements-api.txt` | Lightweight FastAPI wrapper over the same models — see [API](#http-api-phase-6). |
| Training / evaluation | `prepare_data.py`, `train.py`, `eval_multi.py` | COCO head crops → CV threshold/calibration + SVM training with held-out metrics; honest multi-rider evaluation on held-out group photos. Training-time only (scikit-learn/onnx not needed to serve). |

### Models (`model/`)

| File | What it is | Source / licence |
|---|---|---|
| `mobilenetv2_features.onnx` | MobileNetV2 with pooled-feature output exposed | Standard ONNX model, modified by `make_features_model.py` |
| `head.npz` | SVM support vectors/coefficients, scaler, Platt calibration, CV threshold | Trained here (`train.py`) |
| `yolo11n.onnx`, `yolo11s_fp16.onnx` | YOLO11 person detection (COCO-pretrained) | Ultralytics (AGPL-3.0); yolo11s via Hugging Face mirror |
| `face_detection_yunet_2023mar.onnx` | YuNet face detection (228 KB) | OpenCV Zoo (MIT) |
| `metrics.json` | Held-out metrics for the shipped classifier | Generated by `train.py` |

Dataset: Hugging Face `harijawahar/Helmet_Detection` (Roboflow export,
1,518 images, COCO Helmet/NOHelmet boxes). Train split: 1,292 head
crops. Held-out valid+test: 583 crops (504 helmet, 79 no-helmet) for
the classifier, and 86 group photos / 311 annotated heads for
multi-rider evaluation.

## Data flow

**Photo check.** Upload → optional night enhancement → multi-rider
detection (ensemble + YuNet) → each head crop → MobileNetV2 features →
SVM → calibrated confidence → `classify_state` → annotated image with
green (Helmet) / red (No Helmet) / yellow (Needs Review) boxes, rider
count, and dashboard/evidence recording. If no rider is detected, the
app says so instead of silently classifying the whole photo — a single
confident whole-image verdict on a group photo can be confidently
wrong. Whole-image classification is available only as an explicit
close-up mode for a single head crop.

**Judge Demo / scene flags / voice.** The Judge Demo tab (first tab)
runs bundled samples through the same photo pipeline — group sample,
then a no-motorcycle sample that returns Needs Review — so judges
see per-rider verdicts, any purple triple-riding outline, and the
tap-to-play Hindi/Telugu/English voice alert with no upload. Scene
flags are computed from rider→motorcycle association only; they add
a review flag, never a violation or challan by themselves.

**Live camera.** WebRTC frames → background inference thread (freshest
frame only, older frames skipped) → strict/fast detection profile →
temporal confirmation across passes → boxes and count banner drawn on
the video. Measured ~3.7 detection passes/s for the live profile
(`PERFORMANCE.md`, via `benchmark.py`); the photo ensemble
(~880 ms median per group photo) is deliberately not used live.
Single-crop `predict` is 11–15 ms median.

**Video check.** Frames are sampled, riders detected per frame,
tracked with stable IDs, and collapsed into de-duplicated events with
timestamps instead of one dashboard row per sampled frame.

**Dashboard / evidence.** Session results aggregate into compliance %,
violation count, experimental safety score (compliance % over
decided riders − 2 points per flagged violation, penalty capped
at 20, floor 0; graded A+ to E), checks by
source, CSV audit export, shareable PNG report card, and the evidence
PDF. Needs Review riders are not counted as violations.

## HTTP API (Phase 6)

`api.py` is a thin, optional wrapper for integration demos. The
Streamlit app stays the primary demo and does not depend on it.

```bash
pip install -r requirements-api.txt
uvicorn api:app --host 127.0.0.1 --port 8000

curl localhost:8000/health
curl -F "file=@samples/multi_riders.jpg" localhost:8000/predict
curl -F "file=@samples/helmet_1.jpg" "localhost:8000/predict?mode=closeup"
```

- `GET /health` — `200 {"status": "ok", "model_version": ...,
  "models": {...}}` when all model files exist, otherwise `503` with
  `status: "degraded"` and the missing model names.
- `POST /predict` — multipart field `file`, **10 MB limit** enforced
  while reading. `mode=auto` (default) runs multi-rider detection and
  returns an empty `riders` list plus a `warning` when no rider is
  found (no unsafe whole-image fallback). `mode=closeup` explicitly
  classifies the whole image as one head crop.
- Response: `model_version`, `image` dimensions, `riders[]` each with
  `index`, `state` (Helmet / No Helmet / Needs Review), `label`,
  `confidence` (calibrated %), `box` as `[x, y, width, height]` in
  pixels, `source` (person/face/closeup), and `detection_score`; plus
  a `summary` count block and `processing_ms`.
- Errors are structured JSON —
  `{"error": {"code": ..., "message": ...}, "model_version": ...}` —
  with `400` empty/invalid image, `413` file/image too large, `415`
  undecodable upload, `422` validation/too small, `503` model
  unavailable. Stack traces are never returned.
- Inference runs in a threadpool so the event loop stays responsive;
  the underlying OpenCV nets are lock-guarded in
  `features.py`/`multi_rider.py`.
- The API imports `core.py` defensively: if it is present,
  `classify_state`, `validate_image_bytes`, and `MODEL_VERSION` come
  from there; otherwise equivalent local fallbacks apply.

## Deployment

**Streamlit app (primary demo).**

```bash
pip install -r requirements.txt
streamlit run app.py
```

Deployed on Streamlit Community Cloud
(https://helmet-check.streamlit.app/). Runtime deps are only
`streamlit`, `streamlit-webrtc`, `opencv-python-headless`, and
`numpy`. For networks that block WebRTC, set
`TURN_URLS`/`TURN_USERNAME`/`TURN_CREDENTIAL` in Streamlit secrets and
the relay is used automatically; the snapshot check remains as backup.

**API (local / demo integration).**

```bash
pip install -r requirements-api.txt   # fastapi, uvicorn,
                                      # python-multipart + cv2/numpy
uvicorn api:app --host 127.0.0.1 --port 8000
```

Bind to localhost by default. CORS is off unless
`HELMETCHECK_CORS_ORIGINS` is set (comma-separated allow-list).
Everything runs on CPU (`predict` 11–15 ms median per head crop;
photo ensemble ~880 ms median per group photo; live profile
~3.7 detection passes/s — `PERFORMANCE.md`), so a small VM or a
laptop at a checkpoint is enough — no GPU instance required.

## Security & privacy

- **⚠️ Demo-only API, NO AUTHENTICATION.** `api.py` has no auth, rate
  limiting, or database. **Keep it a local/demo service — do not
  expose it publicly** (bind `127.0.0.1`; no public host or open
  `--host 0.0.0.0`) unless proper security (auth/API keys, rate
  limiting, TLS) is added first. Anyone who can reach it can submit
  images and consume CPU.
  Auth, rate limiting, and Postgres-backed event storage are deferred
  future work, not silently implied.
- **Upload hardening (API).** 10 MB cap enforced while streaming the
  body, decode via OpenCV (content-type is never trusted), minimum /
  maximum dimension and megapixel caps as a decompression-bomb guard,
  structured errors with no internal details.
- **Images stay local to the session.** The app processes uploads and
  camera frames in memory for the session dashboard/evidence export;
  there is no account system and no server-side photo archive in this
  build. Evidence PDFs are generated on demand for the operator to
  download and handle under their own retention policy.
- **Human verification, always.** Evidence output carries an explicit
  disclaimer: this is AI-flagged evidence for a human to verify, not
  an automatic challan/fine. Needs Review exists precisely so
  low-confidence detections are never presented as violations.
- **Faces and plates.** Photos of riders necessarily contain faces.
  `core.privacy_blur` blurs faces (YuNet) and plate-like regions for
  public/evidence images — face blur is reliable, plate-region blur
  is an experimental contour heuristic that can miss plates and
  occasionally blur signs, and is documented as such. Detection always
  runs on the original image. Treat unblurred evidence files as
  personal data. Number-plate reading is not implemented.
- **Model provenance.** Pretrained detectors are credited above with
  licences (YOLO11 AGPL-3.0, YuNet MIT); the classifier is trained on
  the credited public dataset. No model was fine-tuned on private or
  scraped personal data.

## Limitations

- **Multi-rider recall is 81.0%, not 100%.** Tiny, distant, or heavily
  occluded riders in group photos can be missed (252/311 annotated
  heads found). Crowded scenes can also produce extra boxes
  (background people, unlabelled riders — dataset annotations are
  incomplete there). Matched-rider classification is 93.3%.
- **Single-rider accuracy is 95.4%** on 583 held-out crops
  (balanced accuracy 95.7%, AUC 0.988; no-helmet recall 96.2%,
  76/79; helmet recall 95.2%, 480/504). The held-out set is
  helmet-heavy, so per-class numbers matter more than the headline.
- **Domain shift is real.** The dataset is a public Roboflow export,
  not Indian traffic at night in the rain. Night enhancement helps
  low-light photos, but accuracy on a new city/camera/angle is
  unmeasured until evaluated there.
- **Blurry or tiny heads** return Needs Review by design (below 65%
  calibrated confidence) instead of a forced answer.
- **Live mode trades recall for precision and speed:** strict gates
  plus temporal confirmation stop objects becoming riders, but a
  briefly-visible rider may not be confirmed.
- **Explicitly NOT added** (quality over feature count): helmet strap/quality check, child-age detection, speed / wrong-side detection, impact calculator, map, and offline mode. We have no labels or camera calibration to support those claims honestly, so we did not fake them.
- **No plate reading, no identity, no auto-enforcement.** The system
  flags; a human decides.
- **API is unauthenticated and stateless** (see Security). Session
  state in the Streamlit app is per-session, not a shared database.

## Future work

### Phase 2 — dedicated helmet detector (deferred, honestly)

Train/fine-tune a dedicated YOLO helmet/no-helmet head detector to
lift multi-rider recall beyond the current person+face ensemble
(81.0%). Deferred because it needs a suitable labelled dataset and
training compute beyond this hackathon build; no mAP is claimed for a
model that does not exist yet. The current pipeline's components are
benchmarked instead (`eval_multi.py`). Rain augmentation and
Indian-traffic fine-tuning belong to this phase.

### Phase 6 — API hardening (started, deliberately small)

Shipped: the lightweight FastAPI service above (health, predict,
upload limits, structured errors) with its own
`requirements-api.txt`, keeping Streamlit as the demo. Deferred until
there is a real deployment need: authentication/API keys, rate
limiting, Postgres event storage with audit history, and a review
queue UI for Needs Review events. Adding that complexity before a
pilot user exists would slow the demo without making detection
better.

### Other next steps

- Number-plate reading for gate entry / challan workflows (with the
  privacy controls above); a real plate detector to replace the
  experimental plate-region blur heuristic.
- Measured performance report: latency, FPS, memory, cold start on
  the target deployment.
- Field evaluation on local traffic footage before any enforcement
  pilot, with per-class metrics reported the same honest way.
## Real-world test
Before demoing, run `REAL_WORLD_TEST_CHECKLIST.md` (Android, laptop, weak network) and record pass/fail honestly.
