# HelmetCheck — 2-minute demo script (Judge Demo + v7 + Stable HD live camera)

## Start here — one-tap Judge Demo (first tab, ~60 seconds)
Open the app: the **🏆 Judge demo** tab is first. Tap
**▶️ Run judge demo** — no upload needed.
1. **Group sample:** per-rider green/red/yellow boxes and counts.
   If ≥3 associated riders sit on one motorcycle, say: “That purple
   outline is our triple-riding review flag — a flag for a human,
   never an auto-challan.”
2. **No-motorcycle sample:** “No motorcycle in frame, so the honest
   answer is Needs Review — never a false violation.”
3. **Voice alert:** pick Hindi, Telugu or English and tap
   🔊 Play voice alert. “It speaks in the rider's language, in the
   browser. And notice: a Needs Review scene never says ‘safe’ —
   it asks for a manual check.”

Only three additions were made, on purpose — quality over feature
count. **Explicitly NOT added** (quality over feature count): helmet strap/quality check, child-age detection, speed / wrong-side detection, impact calculator, map, and offline mode. We have no labels or camera calibration to support those claims honestly, so we did not fake them.

Then continue with the 2-minute flow below if time allows.

**0:00–0:15 Problem**
"Every day riders die from head injuries that a helmet could prevent.
WHO says a helmet cuts death risk by 42% and head injury by 69%.
But checking every rider manually does not scale. So I built HelmetCheck."

**0:15–0:40 Helmet photo**
Open app. Tap Sample 1 (helmet).
"One photo, one answer — Helmet, about 96% calibrated confidence
(capped at 99.9, never claimed as certainty). Green means safe,
and the photo check answers in under a second — about 880
milliseconds for the group-photo ensemble — on CPU, no GPU."

**0:40–1:05 No-helmet photo + heatmap**
Tap Sample 2 (no helmet). For heatmap: switch Photo type to Close-up, tap Sample 2 again, tick "Why? Show heatmap".
"Now a rider without a helmet — red alert. And this heatmap proves the
model is not guessing: we cover one patch at a time, and the bright
area is the head. The model looks at the right place."

**1:05–1:30 Multi-rider group photo**
Tap Sample 3 (three riders), then Sample 4 (mixed).
"Group photo? It finds every rider — three riders, three helmets,
green boxes. Here one helmet, one no-helmet, red box flags him.
Face detection alone misses helmeted riders, so we combine YOLO
person detection with YuNet face detection."

**1:30–1:45 Live camera (show, don't just say)**
Open Live camera tab, tap START (back camera opens by default),
point at a rider / helmet.
"And this is live — no photo needed. The back camera streams, and
every rider is boxed on the video itself, green for helmet, red
for no helmet. A verdict appears only after the same rider is
confirmed across frames, so objects are not misread as riders,
and the video stays smooth."

**1:45–1:55 Evidence + safety score (the winning part)**
Open Review dashboard tab.
"And detection becomes action: every flagged rider is saved as
timestamped photo evidence. One click gives a review-ready PDF
report, the checkpoint gets an experimental safety score out of 100, and a
shareable report card for WhatsApp. Night photos? Night-mode
enhancement lifts the shadows before checking."

**1:55–2:00 Result + closing**
"On 583 held-out photos the model never trained on, accuracy is 95.4%,
and it catches 96.2% of no-helmet riders — that is the number that
saves lives. If confidence is low, it honestly asks for a clearer
photo instead of faking an answer. In group photos it finds about
81.0% of annotated heads and classifies 93.3% of matched riders
correctly — honest numbers, measured on held-out data. Next is
number-plate reading. HelmetCheck — every rider, one answer,
safer roads. Thank you."

## If judges ask
- Transfer learning? "MobileNetV2 already knows shapes from ImageNet;
  I froze it and trained only a small SVM on its 1280 pooled features."
- Why pooled features? "The final ImageNet layer compresses everything
  into 1000 class scores. The pooled features before it keep richer
  visual detail — switching to them took accuracy from 90.9% to 95.4%."
- Why crop? "Boxes crop the head, so the model learns the head, not background."
- Threshold/confidence? "Chosen by 5-fold cross-validation inside the
  training data only. The test set was never used for tuning.
  Confidence is Platt-calibrated and capped at 99.9% — an estimate,
  not certainty; below 65% it says Needs Review."
- Heatmap type? "Occlusion heatmap — patch covering, simple and honest."
- Edge cases? "Blurry or tiny heads get a low-confidence warning, and
  batch upload, camera and video are all in the same app."
- Multi-rider how? "YOLO11n and YOLO11s ensemble finds people, YuNet finds faces; head
  boxes are merged, de-duplicated, and each crop goes through the
  same 95.4% classifier. No rider found means Needs Review —
  we never guess from the whole group photo."
- Live how? "WebRTC streams the Stable HD (1280×720) back camera
  by default — Full HD pixelates over WebRTC, so we deliberately
  cap it, with a Smooth mode for weak networks. Live
  uses a strict fast detector profile plus temporal confirmation —
  the same rider must be seen consistently across frames before a
  verdict shows, so chairs and doors do not become riders.
  Inference runs in a background thread on the freshest frame,
  frame skipping, about 3.7 detection passes a second for the
  live profile in our benchmark, while the video stays smooth."
- Live fails on some network? "Some networks block WebRTC without
  a TURN relay; the app supports TURN via secrets and keeps a
  snapshot backup check in the same tab."

- Evidence report? "Every no-helmet flag stores the annotated photo,
  timestamp, location and confidence. The PDF has a summary page
  plus one evidence page per violation — with a clear note that a
  human must verify before any challan. AI assists, human decides."
- Safety score formula? "Experimental: compliance percent over
  decided riders (Needs Review excluded) minus two points per
  flagged violation, penalty capped at twenty, floor zero.
  Transparent, auditable, grade A+ to E."
- Night? "CLAHE contrast plus gamma lift before detection; the app
  auto-detects dark photos by brightness and suggests it. Full
  night training data is future work — enhancement is honest help,
  not a fake claim."


- Triple-riding? "We group associated riders by motorcycle box;
  three or more on one bike draws a purple outline and a review
  flag. It does not change helmet verdicts and it is not an
  auto-challan — a human reviews it."
- Voice alert? "Hindi, Telugu and English, spoken by the browser's
  speechSynthesis after a tap — no server audio. Triple-riding
  first, then no-helmet, then Needs Review; Needs Review never
  says safe."
- Why only three additions? "Quality over feature count.
  **Explicitly NOT added** (quality over feature count): helmet strap/quality check, child-age detection, speed / wrong-side detection, impact calculator, map, and offline mode. We have no labels or camera calibration to support those claims honestly, so we did not fake them."
- Tests? "65 tests passed, and the suite runs in CI."

## v7 judge lines (use these)
- "Three states: Helmet, No Helmet, Needs Review. Uncertain is
  never counted as a violation — responsible AI."
- "No rider detected means Needs Review. We never guess from the
  whole group photo."
- "Video tracks each rider with an ID; one deduped event per
  violating rider, timestamped."
- "Every evidence event has an ID and SHA-256 hashes, model
  version and human-review status. No automatic challan."
- "65 tests passed; tests run in CI; performance numbers are measured, in
  PERFORMANCE.md."
## Real-world test
Before demoing, run `REAL_WORLD_TEST_CHECKLIST.md` (Android, laptop, weak network) and record pass/fail honestly.
- API? "The FastAPI endpoint has no authentication — it is a
  local/demo service only and must not be exposed publicly until
  auth and rate limiting are added."
