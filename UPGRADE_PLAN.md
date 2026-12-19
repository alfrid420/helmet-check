# HelmetCheck upgrade plan (inspected 2026-12-19)

## Existing architecture (preserved)
- `features.py`: frozen MobileNetV2 ONNX, 1280-d pooled features, thread lock.
- `predict.py`: RBF SVM exported to NumPy + Platt calibration; 95.4% held-out.
- `multi_rider.py`: YOLO11n@960 + YOLO11s-fp16@640 person ensemble + YuNet
  faces; strict/fast live profile; 81.0% head recall, 93.3% matched accuracy.
- `live_camera.py`: WebRTC, background inference, temporal confirmation,
  adaptive size, back-camera constraints in `app.py`.
- `evidence.py`: night enhancement, safety score, evidence PDF, share card.
- `app.py`: premium Streamlit UI: photo / live / video / dashboard.

## Bugs / weaknesses found
1. Photo: 0-1 detected riders falls back to whole-image classification —
   unsafe for group photos (a group can get one confident wrong verdict).
2. Low confidence is displayed "Unsure" but recorded/counted as its raw
   label; dashboard + safety score count uncertain as violations.
3. Video classifies the whole frame, records every sampled frame (dupes).
4. Live inference exceptions silently become empty detections.
5. No upload size/type/dimension validation; video temp file not cleaned
   on error; model files not validated at startup.
6. Evidence has no event ID, hash, model version, timezone, review status,
   original image, JSON export, or audit history.
7. No pytest suite / CI; only a script-style live test.
8. Dashboard: no uncertain count, trends, filters, confidence distribution.

## Prioritized implementation (today, CPU + Streamlit Cloud safe)
P0 Phase 1+3: three states (Helmet / No Helmet / Needs Review, yellow),
   no unsafe fallback (explicit close-up mode for single-head crops),
   per-rider video + IoU tracker with IDs + deduped timestamped events,
   validation, structured logging, model validation, correct counting.
P1 Phase 4+5: dashboard filters/charts/confidence histogram; evidence
   event IDs, SHA-256, model version, timezone, original+annotated,
   review status, audit, JSON/CSV/PDF.
P1 Phase 7: upload limits, safe temp cleanup, privacy blur option
   (faces; experimental plate-region blur) for public/evidence images.
P1 Phase 8: pytest suite + GitHub Actions.
P2 Phase 9: measured performance report (latency/FPS/memory/cold start).
P2 Phase 10: README architecture diagram, honest metrics, pitch update.
P2 Phase 6: optional lightweight FastAPI (`api.py`, separate requirements)
   — Streamlit stays the demo; no Postgres/auth complexity today.
Deferred honestly: Phase 2 dedicated YOLO helmet-detector training
   (CPU/time + no external dataset today) — benchmark existing pipeline
   components instead, never fabricate mAP. Full ByteTrack replaced by a
   documented two-stage IoU tracker (ByteTrack-style association) to avoid
   a heavy dependency; interface allows swapping later.

## Status (shipped 2026-12-19, v7 + Stable HD)
- P0/P1/P2 above: SHIPPED and live (three states, no unsafe fallback,
  per-rider video + tracker + deduped events, dashboard filters/charts,
  evidence IDs/SHA-256/JSON, privacy blur, 48 pytest tests + CI,
  PERFORMANCE.md, architecture/pitch docs, lightweight FastAPI).
- Live camera hardened after real phone testing: strict live profile +
  temporal confirmation (objects no longer become riders), then
  Stable HD 1280x720@24 default with hard maximums + quality selector
  (Smooth 960x540@20 / High detail 1600x900@24) + raised encoder
  bitrate — Full HD deliberately not offered (WebRTC pixelation).
- FastAPI: NO AUTHENTICATION — local/demo service only. Do not expose
  publicly unless auth, rate limiting and TLS are added first.
- Still deferred honestly: Phase 2 dedicated YOLO helmet-detector
  training, Postgres/auth/roles, full ByteTrack, plate reading.
