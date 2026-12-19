# HelmetCheck — Hackathon Pitch

**One photo. One answer per rider: Helmet, No Helmet, or Needs Review.**

Live demo: https://helmet-check.streamlit.app/

## The problem

Helmet non-use is one of the most preventable causes of two-wheeler
deaths. Wearing a helmet reduces the risk of **death by 42%** and
**head injury by 69%** (WHO). Yet checking compliance today is manual:
a traffic officer, gate guard, or fleet manager has to eyeball every
rider, at every signal, gate, and delivery hub. That does not scale —
and inconsistent checking means inconsistent enforcement.

The users are concrete: traffic police at a checkpoint, security at a
college/office parking gate, and delivery-fleet safety teams auditing
whether their riders actually wear helmets.

## What we built

HelmetCheck turns any camera into a helmet checkpoint:

- **Photo check** — upload a photo (or a batch) and every rider is
  found and checked separately, with green/red/yellow boxes and a
  calibrated confidence per rider. Group photos work.
- **Live camera** — a true realtime WebRTC stream, back camera by
  default on phones. Point the phone at riders and each one is boxed
  live on the video — no photo to take. A snapshot mode backs it up
  where WebRTC is blocked.
- **Video check** — upload a clip; riders are detected per sampled
  frame, tracked, and collapsed into de-duplicated events.
- **Violation evidence PDF** — every flagged no-helmet rider becomes
  an event with a unique ID, SHA-256 image hashes, timestamp,
  checkpoint/location, confidence, model version, and a human-review
  status. One click downloads a review-ready PDF (plus JSON/CSV
  export) with a human-verification disclaimer: AI evidence, never
  an auto-challan. Optional privacy blur covers faces (and,
  experimentally, plate-like regions) in shared images.
- **Safety score + review dashboard** — one experimental 0–100
  checkpoint score with a grade (A+ to E): compliance % over
  decided riders (Needs Review excluded) − 2 points per flagged
  violation, penalty capped at 20, floor 0; plus compliance %,
  violations, CSV audit export, and a
  shareable PNG report card for WhatsApp/LinkedIn.
- **Night mode** — CLAHE + gamma low-light enhancement, auto-suggested
  when a photo is dark, with before/after shown side by side.
- **Explainability** — an occlusion heatmap shows which part of the
  photo the model actually looked at.
- **Triple-riding review flag** — ≥3 associated riders grouped on
  one motorcycle draws a purple outline (“TRIPLE RIDING - REVIEW”):
  a human-review flag, not an auto-challan, and it never changes a
  rider's helmet verdict.
- **Hindi / Telugu / English voice alert** — tap to play, spoken by
  the browser (`speechSynthesis`, en-IN / hi-IN / te-IN). A Needs
  Review scene never says “safe”; it asks for a manual check.
- **One-tap Judge Demo tab** — first tab, no upload: group sample
  with per-rider verdicts → no-motorcycle sample returning Needs
  Review → voice alert. The whole story in about 60 seconds.
- **HTTP API** — a lightweight FastAPI service (`GET /health`,
  `POST /predict`) so a gate system or dashboard can integrate the
  same models. ⚠️ It has **no authentication — local/demo only,
  not to be exposed publicly** until auth/rate limiting are added,
  and we say so out loud.

## The innovation

1. **Two detectors, because one is not enough.** A face detector alone
   misses most helmeted riders — the helmet covers the face. So we
   combine a YOLO11 person-detection ensemble (nano @960px for small
   riders + small @640px for strength; head = top-centre of the person
   box) with YuNet face detection (box expanded upward to where a
   helmet would sit), then merge and de-duplicate. This lifted
   held-out multi-rider recall from 71.7% to **81.0%**.
2. **Pooled features, not logits.** Instead of classifying on
   MobileNetV2's 1,000 ImageNet class scores, we take the 1,280-d
   pooled features just before that layer and train an RBF SVM on
   them. That single change took held-out accuracy from 90.9% to
   **95.4%**.
3. **Honest uncertainty.** Confidence is Platt-calibrated and
   capped at 99.9% (an estimate, not certainty), and below
   65% the answer is **Needs Review** (yellow) — the system asks for a
   clearer photo instead of faking certainty, and uncertain riders are
   never counted as violations. If no rider is detected, it says so
   rather than classifying the whole group photo as one verdict.
4. **Live mode that does not hallucinate riders.** Live uses a strict,
   fast profile — high confidence gates, plausibility filters,
   person/face corroboration, and temporal confirmation across frames
   — so chairs, doors, and posters do not become "riders", while
   inference runs in a background thread so the video stays smooth.
5. **Only 3 additions, chosen for the Riders / Pedestrians theme.**
   Triple-riding flag, local-language voice alert, and a one-tap
   Judge Demo — each built only on signals we already have
   (motorcycle association, per-rider states, bundled samples).
   Quality over feature count.
6. **Runs anywhere.** Everything is ONNX on CPU: no GPU, no
   TensorFlow, no scikit-learn at run time (the SVM is exported to
   plain NumPy). A laptop or phone at a checkpoint is enough.

## Approach

1. **Data** — public Hugging Face `harijawahar/Helmet_Detection`
   dataset (Roboflow export, 1,518 images, COCO Helmet/NOHelmet
   boxes), credited in the README. Head crops from the boxes, so the
   model learns the head region, not the background.
2. **Train** — frozen MobileNetV2 features → class-balanced RBF SVM.
   Threshold and calibration chosen by 5-fold cross-validation inside
   the training split only; the held-out test set was never used for
   tuning.
3. **Detect** — YOLO11 ensemble + YuNet for multi-rider head boxes;
   each crop classified by the same 95.4% model.
4. **Serve** — Streamlit app (photo / live / video / dashboard) plus
   the FastAPI wrapper, sharing one core for state classification,
   upload validation, and model versioning.
5. **Evaluate honestly** — held-out classifier metrics and a separate
   held-out multi-rider evaluation (`eval_multi.py`), reported with
   denominators, including where it fails.

## Results (held-out, honest)

| Metric | Result |
|---|---|
| Single-rider accuracy | **95.4%** (583 held-out crops) |
| Balanced accuracy | 95.7% |
| AUC | 0.988 |
| No-helmet recall | 96.2% (76/79) |
| Helmet recall | 95.2% (480/504) |
| 5-fold CV accuracy (train split) | 95.7% |
| Multi-rider head recall | **81.0%** (252/311 annotated heads, 86 group photos) |
| Matched-rider classification | **93.3%** (helmet 210/226, no-helmet 25/26) |
| Tests | **65 tests passed** (`pytest -q tests`) |
| Speed (CPU, no GPU) | `predict` 11–15 ms median per head crop; photo ensemble ~880 ms median per group photo; live ~3.7 detection passes/s (`PERFORMANCE.md`) |

## Impact

- **Enforcement support:** an officer reviews flagged evidence
  instead of scanning every rider — the PDF is the artefact they
  actually act on.
- **Gate checks:** colleges, offices, and housing societies can make
  "no helmet, no entry" consistent instead of guard-dependent.
- **Fleet safety:** delivery and logistics teams get an auditable
  compliance number (safety score + CSV), not anecdotes.
- **Awareness:** the shareable report card turns a checkpoint session
  into a public safety-score post.
- **Low barrier:** CPU-only and browser-based — no special hardware
  beyond a camera the user already has.

We do not claim a measured reduction in accidents; that needs a field
pilot. What we claim is a working, evaluated detection pipeline with
the evidence workflow around it.

## Limitations (said out loud)

- Multi-rider recall is **81.0%** — tiny, distant, or occluded riders
  can be missed, and crowded scenes may add extra boxes.
- The training data is a public dataset, not Indian traffic at night
  in the rain; accuracy on a new city/camera is unmeasured until
  evaluated there. Night enhancement helps, it does not erase domain
  shift.
- Blurry/tiny heads return Needs Review by design.
- **Explicitly NOT added** (quality over feature count): helmet strap/quality check, child-age detection, speed / wrong-side detection, impact calculator, map, and offline mode. We have no labels or camera calibration to support those claims honestly, so we did not fake them.
- No number-plate reading, no identity recognition, no automatic
  fines — a human always verifies before any action.
- The API has **no authentication — it is a local/demo service
  only and must not be exposed publicly** as-is. Auth, rate
  limiting, TLS, and database-backed event storage are required
  before any public deployment, deliberately deferred rather than
  half-built.

## What's next

1. **Phase 2:** fine-tune a dedicated helmet/no-helmet head detector
   (plus rain augmentation and Indian-traffic data) to push
   multi-rider recall past 81% — no mAP claimed until it exists.
2. **Phase 6 hardening:** API auth, rate limiting, Postgres event
   storage with audit history, and a Needs Review queue.
3. Number-plate reading for gate entry, privacy blur for shared
   evidence images, and a field evaluation with a real checkpoint
   partner.

## Demo flow (2 minutes)

1. **Judge Demo tab (first tab), one tap** → group sample with
   per-rider verdicts (purple triple-riding outline if ≥3 riders
   share one motorcycle), then the no-motorcycle sample returning
   Needs Review, then tap the Hindi/Telugu/English voice alert.
2. Open live camera on a phone → back camera, riders boxed in realtime.
3. Show a dark photo → night mode before/after.
4. Open the dashboard → safety score, compliance, download the
   evidence PDF and the shareable report card.
5. Close on the honest numbers: 95.4% single-rider, 96.2% no-helmet
   recall, 81.0% multi-rider recall, 93.3% matched riders correct,
   65 tests passed, Needs Review instead of fake certainty.
## Real-world test
Before demoing, run `REAL_WORLD_TEST_CHECKLIST.md` (Android, laptop, weak network) and record pass/fail honestly.
