# Deployment readiness — HelmetCheck

## Honest status (read this first)

**HelmetCheck has NOT been deployed on a real road, and no real
roadside pilot has happened yet.** What exists today is:

1. A working demo (Streamlit photo / live-camera / video modes and a
   local-only FastAPI service), and
2. A **simulated checkpoint feed** (`checkpoint_simulation.py`):
   held-out dataset still images replayed one by one through the
   final `multi_rider.check_multi` detector, scored against the
   dataset's ground-truth head boxes.

The simulation is deployment *proof-of-pipeline*, not proof of
road performance. Dataset stills are not checkpoint-camera frames:
there is no fixed camera geometry, no motion blur at traffic speed,
no tracking across frames, no real-world helmet-use prevalence,
and the dataset annotations are incomplete in crowded scenes.
Anyone quoting numbers from this package must quote them as
"simulated checkpoint feed over held-out stills", never as
roadside accuracy. The real pilot protocol in §9 is still to do,
and the acceptance gates in §10 are **not yet met** (see the
snapshot table — that is expected at this stage, and it is exactly
why the system is human-review-only).

## 1. Simulated checkpoint feed — what was run

```bash
python checkpoint_simulation.py            # writes deployment_simulation/
python checkpoint_simulation.py --no-samples --contact-sheet-count 12
```

- **Image set:** every held-out `valid` + `test` image with ≥ 2
  ground-truth heads — the identical set scored by `eval_multi.py`.
- **Detector:** the final `multi_rider.check_multi` (photo ensemble),
  imported at run time. `report.json` records the model version and
  the SHA-256 of `multi_rider.py` for the exact detector that
  produced the numbers, so a rerun after a detector change is
  provably a different version.
- **Matching:** identical to `eval_multi.py` — greedy per-GT-head,
  IoU > 0.08, each GT head matched by at most one detected rider.
- **Latency:** wall-clock `check_multi` per image after one untimed
  warm-up call (a running checkpoint process is already warm); the
  cold first-call time including model load is reported separately
  in `report.json` (`methodology.cold_first_call_ms`).
- **Outputs:** `deployment_simulation/report.json` (summary,
  per-split, per-image, samples section), `report.csv` (one row per
  image), `contact_sheet.png` (annotated tiles: thick box =
  detected rider state, thin cyan box = ground truth, under a
  "SIMULATED" banner).

### Metric definitions (so nobody over-reads them)

- **Recall** = matched GT heads / all GT heads.
- **Extras** = detected riders matched to no GT head. Because
  dataset annotations are incomplete in crowded scenes, some
  extras are real riders the dataset never labelled.
- **Precision proxy** = matched / detected. It *understates* true
  precision for the reason above, which is why it is always
  labelled "proxy". **F1 proxy** is the harmonic mean of recall
  and precision proxy — same caveat.
- **Matched classification accuracy** = raw Helmet/No Helmet label
  correct, over matched riders only. It says nothing about missed
  heads.
- **States** are the precision-first output layer: `Helmet`
  (≥65% confidence), `No Helmet` (≥85% **and** associated with a
  detected motorcycle), otherwise `Needs Review`. A pedestrian or
  cyclist, or a rider whose motorcycle is out of frame, is
  `Needs Review` — never a violation.
- **No-Helmet-state precision/recall (matched)** measures the
  violation flag itself: of matched riders flagged `No Helmet`,
  how many truly had no helmet; and of all GT no-helmet heads,
  how many end up flagged. This is the number that matters for
  enforcement-adjacent use, and it is lower than raw label
  accuracy because uncertain cases deliberately fall to
  `Needs Review`.

### Snapshot of the latest run

> Source of truth is `deployment_simulation/report.json` — this
> table is a snapshot of one run and is superseded the moment the
> script is rerun (e.g. after a detector recall change). Check
> `generated_at_utc` and `detector_source_sha256` in the JSON
> before quoting anything.

Run: 2026-12-19T11:39:55Z, model
`helmetcheck-v7 mobilenetv2-svm + yolo11/yunet`,
`multi_rider.py` SHA-256 `5ceb2fb5edf9…` (full hash in
`report.json`). These counts cross-check against `EVALUATION.md`
(257/311 matched, 115 extras, No-Helmet TP 16 / FP 4).

| Metric | Total (valid+test) |
|---|---:|
| Images (≥2 GT heads) | 86 |
| GT heads (helmet / no-helmet) | 311 (284 / 27) |
| Detected riders | 372 |
| Matched / missed GT heads | 257 / 54 |
| **Recall** | **257/311 = 82.6%** (helmet 231/284 = 81.3%, no-helmet 26/27 = 96.3%) |
| Extra detections | 115 |
| **Precision proxy** (matched/detected) | **257/372 = 69.1%** |
| **F1 proxy** | **0.753** |
| Matched classification accuracy | 235/257 = 91.4% (helmet GT 210/231, no-helmet GT 25/26) |
| No-Helmet state, matched | TP 16, FP 4 → precision 80.0%, recall 61.5% of matched GT, **59.3% of all GT no-helmet**; 5 extras also flagged |
| Matched riders on a motorcycle | 230/257 = 89.5% |
| Latency per image | median **3,642 ms**, p95 **6,412 ms**, mean 3,972 ms (cold first call 5,524 ms, excluded; shared VM under load) |

Latency caveat: this run shared a small VM with other work
(wall-clock ≈ 2× CPU time), so it is slower than the ~880 ms
median in `PERFORMANCE.md`. Treat both as machine-specific;
re-measure on the actual checkpoint hardware before planning
throughput. Either way, the photo ensemble is a ~1–3 s/frame
batch check, not a 30 fps video detector — live mode uses the
separate fast profile.

| Split | Images | GT heads | Matched | Recall | Extras | Precision proxy | F1 proxy | Latency median / p95 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| valid | 39 | 203 | 170 | 83.7% | 80 | 68.0% | 0.750 | 4,078 / 6,915 ms |
| test | 47 | 108 | 87 | 80.6% | 35 | 71.3% | 0.756 | 3,502 / 3,883 ms |

States over all 372 detected riders: **Helmet 247, No Helmet 25,
Needs Review 100**. By ground truth (matched only): helmet GT →
Helmet 179 / No Helmet 4 / Needs Review 48; no-helmet GT →
Helmet 1 / No Helmet 16 / Needs Review 9. Extra detections by
state: Helmet 67 / No Helmet 5 / Needs Review 43. Read plainly:
the violation flag is fairly precise when it fires (80.0% on
matched riders) but conservative — about 40% of true no-helmet
heads end as `Needs Review` or missed, which is the safe failure
mode for human review and the wrong profile for any automated
enforcement.

## 2. Sample road images (`samples/`)

The `samples/` photos are run through the same detector and
reported **separately** (`sample_road_images` in `report.json`,
`record_type=sample_road_image` rows in `report.csv`). They have
**no ground-truth boxes**, so they are never scored and never
mixed into the held-out metrics; the filename only hints at the
expected content. Already-annotated/heatmap derivatives in
`samples/` are excluded. This section is a qualitative smoke
check that ordinary road photos produce sane per-rider states —
including the designed behaviour that head crops with no
motorcycle in frame return `Needs Review`
(`reason="not_on_motorcycle"`), not a violation.

Snapshot from the same run (10 sample photos, unscored;
H/NH/R = Helmet / No Helmet / Needs Review states):

| Sample | Riders detected | States H/NH/R | What happened |
|---|---:|---:|---|
| `helmet_1.jpg` | 0 | 0/0/0 | No rider detected — empty result, no whole-photo guess |
| `helmet_2.jpg` | 1 | 0/0/1 | Label Helmet 87.8%, but no motorcycle in frame → Needs Review |
| `helmet_3.jpg` | 2 | 0/0/2 | Labels Helmet 98.5% + 96.2% → Needs Review (`not_on_motorcycle`) |
| `multi_mixed.jpg` | 2 | 0/0/2 | Labels No Helmet 99.9% + Helmet 99.9%, both Needs Review (head crops, no motorcycle) |
| `multi_riders.jpg` | 5 | 4/0/1 | 4× Helmet confirmed on motorcycles; 1× Helmet 64.0% → Needs Review (low confidence) |
| `no_helmet_1.jpg` | 1 | 0/0/1 | Label No Helmet 98.4% → Needs Review (`not_on_motorcycle`) |
| `no_helmet_2.jpg` | 1 | 0/0/1 | Label Helmet 63.6% → Needs Review (`not_on_motorcycle`) |
| `no_helmet_3.jpg` | 1 | 0/0/1 | Label No Helmet 58.2% → Needs Review (`not_on_motorcycle`) |
| `sample_helmet.jpg` | 1 | 0/0/1 | Label Helmet 97.8% → Needs Review (`not_on_motorcycle`) |
| `sample_no_helmet.jpg` | 1 | 0/0/1 | Label No Helmet 99.6% → Needs Review (`not_on_motorcycle`) |

Honest reading: most `samples/` photos are close crops, so the
motorcycle-association layer correctly refuses to issue verdicts
on them in multi-rider mode (close-up mode exists for a declared
single head crop). The one true group road photo,
`multi_riders.jpg`, produces confirmed per-rider Helmet states.
Zero sample photos produced a `No Helmet` state — the flag only
fires with a motorcycle association plus ≥85% confidence, which
is the intended precision-first behaviour, at the cost of the
conservative recall in §1.

## 3. Camera placement (for the future pilot)

The detector was built and measured on still photos, so pilot
geometry should make frames look like good stills:

- **Position:** fixed mount (pole/gantry/tripod), roughly
  **3–5 m high**, looking slightly down at one lane's approach so
  rider, head and motorcycle are all in frame. The motorcycle must
  be visible: without it the rider is `Needs Review` by design,
  which is safe but wastes the frame.
- **Angle:** front three-quarter or side view of approaching
  riders at a slow point (signal stop line, toll/checkpoint lane,
  gate entry). Avoid near-top-down views (heads merge with
  shoulders) and pure rear views until measured.
- **Head size:** aim for heads ≥ ~40–60 px in the captured frame;
  below that, detection and classification both degrade (tiny /
  distant heads are the known recall loss). Verify with a test
  rider at the far edge of the capture zone before recording.
- **Capture settings:** ≥ 1080p stills or video frames, fast
  shutter (≥ 1/500 s in daylight) to avoid motion blur, locked
  exposure/focus if the camera allows, no digital zoom.
- **Lighting:** avoid shooting into low sun / headlight glare;
  note that night, rain and backlight are unmeasured conditions
  (§11) and need their own pilot cells, not assumptions.
- **Calibration record:** photograph a known-size target / test
  rider at near, middle and far positions; log camera height,
  angle, lane distance and settings with every session so results
  are reproducible and comparable across sites.
- **One rider, one event:** in video mode, tracking must dedupe a
  rider across frames into a single event before anything reaches
  a human queue — per-frame flags would flood reviewers and
  inflate counts.

## 4. Human review — no auto-challan, ever

- The system's output is a **flag for a human**, not a challan,
  fine, or any enforcement action. No output of this system may
  be sent to a rider, an authority, or a payment system
  automatically.
- Every `No Helmet` flag goes to a review queue with the evidence
  frame/crop, confidence, state, model version and timestamp. A
  trained reviewer confirms or rejects it; anything ambiguous is
  rejected (the precision-first thresholds already push doubt
  into `Needs Review`, and reviewers apply the same bias).
- Before any real-world consequence (even a warning letter), a
  **second reviewer** independently confirms, and the evidence
  pack (original frame, annotated frame, model version, reviewer
  IDs, decision) is retained for appeal/audit (§5).
- `Needs Review` volume is a staffing input, not a failure to
  hide: if reviewers cannot clear the queue, the correct response
  is fewer camera hours or a narrower capture zone — never
  lowering the No Helmet bar to convert reviews into flags.
- Reviewer decisions are logged and sampled for agreement; a
  rising overturn rate is a stop-and-investigate signal (§8).

## 5. Privacy and retention

Helmet photos necessarily contain faces and often number plates.
Treat every frame as personal data (in India, handle under the
DPDP Act and the site owner's / authority's rules; this document
is engineering guidance, not legal advice).

- **Minimise:** capture only the lane/zone needed; process at the
  edge where possible; do not record audio; no facial
  recognition, no identity matching, no plate OCR in this system
  — and do not bolt them on without a separate review.
- **Blur by default for sharing:** `core.privacy_blur` blurs faces
  (YuNet — reliable) and plate-like regions (contour heuristic —
  experimental, can miss plates) on displayed/exported copies.
  Detection runs on the original; unblurred evidence is
  access-controlled personal data.
- **Retention (proposed pilot defaults, to be confirmed with the
  site owner/authority before recording):** raw pilot footage
  deleted within **7–14 days** of annotation; flagged evidence
  crops kept **30 days** for review/audit, then deleted;
  anonymised metrics and double-annotation labels (no images)
  may be kept for model evaluation. Deletion is logged.
- **Access & security:** named accounts only, least-privilege,
  encryption in transit (TLS) and at rest, access log on evidence
  views/exports, no evidence on personal phones/USB sticks.
- **Notice & consent:** signage at the capture zone stating
  recording for a helmet-safety pilot, purpose, retention and a
  contact; written permission from the site owner / competent
  authority before any roadside recording (§9). Staged riders in
  closed-course phases give explicit informed consent.
- **Current demo behaviour (honest baseline):** the Streamlit app
  processes uploads/camera frames in memory for the session; there
  is no account system and no server-side photo archive in this
  build. Evidence files are generated on demand for the operator,
  who owns their retention. A pilot must add the controls above —
  the demo's informality does not carry over.

## 6. FastAPI service — no auth, local only

`api.py` has **no authentication, no rate limiting and no
database** (stated in its own docstring). It is a local /
hackathon-demo service:

```bash
uvicorn api:app --host 127.0.0.1 --port 8000   # localhost only
```

- Never bind `0.0.0.0`, never put it on a public host or an open
  LAN: anyone who can reach it can submit images and burn CPU.
- CORS is off unless `HELMETCHECK_CORS_ORIGINS` is set to an
  explicit allow-list.
- Upload hardening that does exist: 10 MB streaming cap, decode
  via OpenCV (content-type never trusted), dimension/megapixel
  caps, structured errors without internals, `GET /health`
  reporting model-file presence.
- Before any networked pilot use, the missing pieces are
  mandatory, not optional: authentication/API keys, TLS, rate
  limiting, request audit logging, and event storage with review
  history (deferred future work in `ARCHITECTURE.md`).

## 7. Network / TURN (live camera)

- Live mode is WebRTC (`streamlit-webrtc`): phone back camera at
  Stable HD 1280×720 by default (Full HD deliberately not offered
  — it pixelates over WebRTC), inference server-side on the
  freshest frame with temporal confirmation before a verdict.
- STUN (Google public STUN) is enough on most networks. Some
  networks (corporate Wi-Fi, some mobile carriers, sometimes
  Streamlit Cloud) block peer-to-peer WebRTC; those need a
  **TURN relay**: set `TURN_URLS` / `TURN_USERNAME` /
  `TURN_CREDENTIAL` in Streamlit secrets (or environment) and the
  app uses it automatically. TURN credentials are secrets —
  rotate them, never commit them, and budget for relay bandwidth
  (all video transits the TURN server).
- Fallbacks, in order: Smooth profile (960×540) on weak links;
  snapshot/photo check when WebRTC cannot connect at all. A pilot
  site survey must test the actual network at the actual camera
  position before promising live mode there.
- For a fixed checkpoint camera, prefer wired Ethernet + local
  (edge) inference with store-and-forward of flagged events over
  depending on a live public-internet stream; the photo-ensemble
  latency in §1 is the per-frame budget to plan around, and it
  must be re-measured on the target hardware.

## 8. Monitoring and rollback

- **Version everything:** every report/event carries model
  version; simulation reports also carry the detector source
  hash. A number without a version is not quotable.
- **Health:** `GET /health` (API) / app load + a known sample
  image through `check_multi` as a smoke test after every deploy;
  alert if model files are missing or the smoke verdict changes.
- **Drift signals (daily during a pilot):** state distribution
  (Helmet / No Helmet / Needs Review shares), extras per image,
  review-queue volume and overturn rate, latency median/p95,
  camera uptime and frame quality (blur/exposure rejects). A
  sudden shift usually means camera moved, lighting changed, or
  a bad deploy — investigate before trusting flags.
- **Human audit sample:** reviewers re-check a random sample of
  decided *and* `Needs Review` events daily; audit disagreement
  above the gate in §10 pauses flagging (shadow mode) until
  understood.
- **Rollback:** keep the previous model files + thresholds +
  detector source as a tagged bundle; rollback = restore bundle,
  rerun `checkpoint_simulation.py` + smoke sample, confirm
  metrics match the bundle's recorded report, then resume.
  Threshold changes are deploys too — never tune thresholds on
  pilot data and report the same data as validation.
- **Kill switch:** one switch that drops the system to
  shadow/`Needs Review`-only (records, flags nothing) without
  stopping capture, for use on any safety, privacy or accuracy
  incident.

## 9. Real pilot protocol (still to do)

**Phase 0 — simulated (done, this package).** Held-out stills,
no road, no people affected.

**Phase 1 — closed course, consenting riders.** Private ground /
closed lot, written consent from every rider, staged passes with
and without helmets (including pillion, half-helmet, helmet
carried not worn, cap/turban/hood cases) at the §3 geometry.
Nobody rides without a helmet in live traffic for this project —
staged no-helmet passes happen only where it is safe and legal.

**Phase 2 — shadow roadside.** Only with written permission from
the site owner / competent authority, signage (§5), and a
data-handling agreement. The system records and flags into a
review queue that **no enforcement action ever reads**; results
are compared against double annotation (§ below) to measure true
road performance. Locations/times matrix, each cell measured
separately, never pooled into one headline:

- *Locations:* signal junction stop line, toll/checkpoint-style
  slow lane, college/office gate (private, with owner consent),
  one ordinary arterial segment if permitted.
- *Times:* morning peak, midday, evening peak, dusk; night only
  as its own cell with its own gate.
- *Conditions:* clear first; rain/glare/backlight as separate
  cells when they occur naturally — do not extrapolate clear-day
  numbers to them.

**Phase 3 — assisted review (only if §10 gates pass).** Flags
assist human reviewers in an existing, authorised process, with
§4 double-confirmation. Auto-challan remains out of scope at
every phase.

**Double annotation (the ground truth the pilot is judged by):**

- Two annotators independently label every rider in the pilot
  sample (helmet worn properly / helmet not worn properly / no
  helmet / cannot tell), blind to model output and to each other,
  using a written annotation guide with edge-case examples
  (helmet on elbow, unstrapped, half-helmet, pillion child,
  turban/cap).
- Disagreements go to a third adjudicator; "cannot tell" is a
  valid label and is excluded from precision denominators, not
  forced.
- Report inter-annotator agreement (e.g. Cohen's κ; target
  ≥ 0.85 before trusting the labels) and per-cell counts.
- Minimum sample before any gate is judged: **≥ 1,000 riders and
  ≥ 200 true no-helmet riders overall, ≥ 100 riders per
  location/time cell** — below that, report counts with
  confidence intervals and call it exploratory.

## 10. Acceptance gates (proposed; not yet met)

Gates are for *assisted human review* (Phase 3), judged on
Phase 2 shadow data with double annotation. Failing any gate =
stay in shadow, fix, re-measure on fresh data.

| Gate | Proposed bar | Why |
|---|---|---|
| No-Helmet-state precision (double-annotated) | ≥ 95% over ≥ 200 flags | A false flag accuses a compliant rider |
| No-Helmet-state recall vs all true no-helmet | ≥ 70% | Below this the system misses too much to assist |
| Detection recall (all riders) | ≥ 90% per cell | Missed riders are invisible to reviewers |
| Matched classification accuracy | ≥ 95% | Raw label quality under the state layer |
| Extra No-Helmet flags | ≤ 2% of frames | Queue flooding / false-accusation risk |
| Pedestrian/cyclist false flags | 0 in pilot sample | Association layer's core promise |
| Latency p95 per frame (target hardware) | ≤ 2 s stills / live verdict ≤ 3 s | Review queue must keep up with capture |
| Reviewer overturn rate | ≤ 5% of flags | End-to-end trust check |
| Inter-annotator agreement | κ ≥ 0.85 | Labels must be trustworthy first |
| Privacy/security checklist (§5–§6) | all items verified | No accuracy number excuses a data incident |

Against the §1 simulated snapshot (dataset stills, **not** pilot
data — shown only to size the gap): No-Helmet-state precision
80.0% (gate 95%), No-Helmet-state recall vs all GT 59.3% (gate
70%), detection recall 82.6% (gate 90%), matched classification
91.4% (gate 95%). **None of the accuracy gates are met yet**, and
the pilot-only gates (pedestrian/cyclist flags, overturn rate,
annotator agreement, privacy checklist) are unmeasured. That is
the honest starting point for Phase 1, not a reason to lower the
gates.

## 11. Failure modes (known and expected)

| Failure mode | Effect | Mitigation / honest note |
|---|---|---|
| Tiny / distant / occluded heads | Missed riders (main recall loss) | §3 geometry, head-size check; recall gate per cell |
| Motorcycle out of frame (close crop) | Rider → `Needs Review`, no flag | By design (precision-first); frame wider |
| Pedestrian/cyclist beside a motorcycle | Possible false association | Bicycle class excluded; association tiers; pilot must measure this — dataset has no pedestrian GT, so it is **unmeasured** today |
| Incomplete dataset annotations | Extras overstate false detections | Precision reported as proxy only |
| Helmet carried / unstrapped / half-helmet | Label ambiguity | Annotation guide + adjudication; classifier not trained for these sub-cases |
| Turban / cap / hood / headscarf | Possible misclassification | Include in Phase 1 staged cases; measure per-group, do not assume |
| Night, rain, glare, backlight, motion blur | Unmeasured degradation | Separate pilot cells; fast shutter; no extrapolation |
| Crowded multi-rider frames | Merged/duplicate boxes, extras | Dedup in detector; contact sheet shows real examples |
| Prevalence shift (road vs dataset) | Precision moves even if model is identical | Judge precision on pilot prevalence, not dataset prevalence (see `EVALUATION.md`) |
| Camera moved / dirty lens / wrong exposure | Silent quality collapse | Daily drift signals + audit sample (§8) |
| Network blocks WebRTC | Live mode fails | TURN relay, Smooth profile, snapshot fallback (§7) |
| Unauthenticated API exposed | Abuse / CPU exhaustion / data risk | Localhost only until auth+TLS+rate limiting (§6) |
| Reviewer fatigue / queue overload | Rubber-stamping | Queue caps, double-confirm, overturn monitoring (§4) |

## 12. What would change this status

This document's "not deployed / not yet met" status changes only
when: (1) Phase 1 and Phase 2 have actually run with permissions
and consent on record, (2) double-annotated results are published
with per-cell counts, and (3) the §10 gates are judged on that
data. Until then, the correct one-line summary is:

> **Simulated checkpoint feed over held-out stills only; no real
> road pilot yet; human-review-only; no auto-challan.**
