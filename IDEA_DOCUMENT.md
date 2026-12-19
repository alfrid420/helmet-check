# HelmetCheck — Idea Document

**Road Safety Hackathon 2027 · Monu Mishra**

## 1. Theme

**Protecting two-wheeler riders and pedestrians.**

HelmetCheck focuses on the rider side of this theme: detecting
riders who are not wearing a helmet, and flagging triple-riding
for human review. Pedestrians and cyclists are deliberately
protected from false violations — a person who is not associated
with a detected motorcycle is never counted as a helmet
violation.

## 2. Problem definition

Head injury is a leading killer in two-wheeler crashes. Wearing a
helmet reduces the risk of death by about 42% and head injury by
about 69% (WHO), yet checking every rider manually at signals,
gates and checkpoints does not scale, and enforcement is
inconsistent. Existing cameras already watch the road, but they
record video for humans to review later instead of checking
riders as they pass.

## 3. Road users and place

- **Who gets hurt:** two-wheeler riders and pillion passengers,
  especially those riding without a helmet or triple-riding.
- **Where:** traffic signals and checkpoints, college and office
  parking gates, delivery-fleet exit gates, and residential or
  campus entry points in Indian cities.
- **When:** peak-hour traffic, when manual checking is hardest
  and a camera-based first check helps most. Night and low-light
  photos are supported with an enhancement toggle, with honest
  limits stated below.

## 4. Proposed solution

HelmetCheck checks every rider separately and gives one of three
answers per rider: **Helmet**, **No Helmet**, or **Needs Review**.

- **Live camera:** a phone's back camera streams live; every
  rider is boxed on the video itself — green for helmet, red for
  no helmet, yellow for needs review. A verdict appears only
  after the same rider is confirmed across frames, so objects
  are not misread as riders.
- **Photo check:** upload one photo or a batch, including group
  photos. Every rider is found and checked separately.
- **Video check:** riders are tracked across sampled frames and
  collapsed into one deduped, timestamped event per rider.
- **Report:** flagged riders become timestamped evidence events
  (photo, checkpoint, confidence, event ID, image hashes) that a
  human verifies before any action. There is no automatic
  challan.
- **Local-language voice alert:** Hindi, Telugu or English,
  spoken in the browser. A Needs Review scene never says "safe".
- **Triple-riding review flag:** three or more riders grouped on
  one motorcycle are outlined for human review.

Uncertain cases are never forced into a verdict. If no rider is
detected, or confidence is low, or no motorcycle is in frame, the
answer is Needs Review.

## 5. Novelty

Helmet detection itself is a known problem; the novelty here is
the responsible, review-ready workflow around it:

1. **Three states, not two.** Uncertain or unassociated people
   become Needs Review — never a violation and never a silent
   pass. A pedestrian next to a motorcycle cannot become a
   helmet violation.
2. **Motorcycle association.** A rider is violation-eligible
   only if they overlap a detected motorcycle. This directly
   targets the false-accusation failure mode of person-only
   helmet detectors.
3. **Precision-first violation flag.** "No Helmet" needs higher
   confidence (85%) than "Helmet" (65%), chosen on training
   cross-validation to protect riders from false flags.
4. **Evidence, not auto-punishment.** Every flag carries an
   event ID, timestamp, checkpoint, confidence and SHA-256
   image hashes for human verification.
5. **Honest evaluation.** Recall, precision proxy, F1, extras
   and failure modes are reported on held-out data, including
   where the system is weak (tiny, distant, occluded heads).

## 6. Impact

- **Safety:** consistent checking at gates and checkpoints can
  change rider behaviour where manual checking is sporadic.
  Even a review queue helps: humans look only at flagged and
  uncertain riders instead of every frame.
- **Scale of the problem:** two-wheelers dominate Indian
  traffic, and helmet non-use is common. A CPU-only system that
  runs from a phone camera or an existing gate camera is cheap
  enough for colleges, fleets and small checkpoints — not only
  large traffic departments.
- **Trust:** because uncertain cases go to review and evidence
  is auditable, the system supports enforcement without
  automating punishment. That makes adoption by institutions
  and acceptance by riders more realistic.
- **What we do not claim:** no lives-saved number is claimed.
  Impact must be measured in a real pilot (compliance before
  vs after), and the deployment document states exactly that.

## 7. Evidence

Measured on held-out data the model never trained on:

- **Single-rider classifier:** 95.4% accuracy on 583 held-out
  head crops; 96.2% of no-helmet riders caught (76/79);
  balanced accuracy 95.7%; AUC 0.988.
- **Multi-rider group photos:** see `EVALUATION.md` and
  `deployment_simulation/report.json` for the final measured
  recall, precision proxy, F1, extras and matched-rider
  classification on 86 held-out group photos with 311
  annotated heads. Numbers are quoted from those files, not
  rounded up.
- **No-Helmet flag precision:** the precision-first threshold
  and motorcycle association raised matched No-Helmet-state
  precision from 65.7% to 80.0% in the final evaluation (88.9% before the high-recall ensemble; see tradeoff in EVALUATION.md);
  final figures are in `EVALUATION.md`.
- **Working proof of concept:** live demo, public repository,
  automated test suite, simulated checkpoint feed over held-out
  stills (`DEPLOYMENT_READINESS.md`), and a demo video showing
  the product working, not slides.
- **Honest limits:** multi-rider recall is not near-perfect;
  tiny, distant or heavily occluded heads are missed, crowded
  scenes produce extra Needs Review boxes, and there has been
  no real roadside pilot yet.

## 8. Feasibility

- **Runs today:** Python + OpenCV DNN (ONNX) on CPU, no GPU.
  Photo, live-camera and video modes work in the live demo;
  live mode uses a strict fast profile separate from the
  high-recall photo ensemble.
- **Cheap to deploy:** a phone on a tripod at a gate, or an
  existing camera feeding stills/video, is enough for a pilot.
  Models are small ONNX files; no cloud GPU is required.
- **Human in the loop:** operators review flagged and uncertain
  riders. The system never issues a challan by itself, which
  keeps the first deployment legally and ethically simple.
- **Privacy:** optional face/plate blur, short retention
  proposal, and evidence access control are specified in
  `DEPLOYMENT_READINESS.md`. The optional FastAPI service has
  no authentication and is local/demo only.
- **Pilot path:** simulated checkpoint feed (done) → supervised
  gate pilot with consent and double-annotated ground truth →
  checkpoint pilot only if acceptance gates on recall,
  false-flag precision, latency and uptime are met.
- **Scalability:** the same per-rider pipeline scales from one
  gate to many checkpoints; each site needs only a camera and
  a CPU device, and reports aggregate by checkpoint and hour.
