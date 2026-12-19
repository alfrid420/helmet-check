# Evaluation — motorcycle association + precision-first No Helmet state

Two changes, evaluated separately and together:

1. **Motorcycle association** — a person/head is violation-eligible
   only if it overlaps an expanded motorcycle box (COCO class 3,
   read from the same YOLO forwards as person class 0; bicycle
   class 1 deliberately excluded). Unassociated people stay in the
   output as `Needs Review` with `reason="not_on_motorcycle"` —
   never a violation, never dropped. Applies to photo, live and
   video (all route through `multi_rider.check_multi`). Close-up
   mode (user-declared single head crop, `predict.predict_state`)
   requires no motorcycle, as before.
2. **Precision-first state thresholds** — `Helmet` state needs
   ≥65% confidence, `No Helmet` state needs ≥85%
   (`core.HELMET_MIN_CONF` / `core.NO_HELMET_MIN_CONF`, used by
   core/predict/multi/live/api/app).

Machine-readable numbers: `evaluation.json`
(regenerate classifier part with `python eval_classifier.py`;
multi-rider part from `python eval_multi.py`).

## 1. Classifier threshold derivation (train only)

Note on the label threshold: `model/head.npz` `prob_threshold` is
**0.536** (the 0.04 in `model/metrics.json` is the SVM decision-score
threshold before Platt calibration). Raw-label confusion on test was
TP=480, TN=76, FP=3, FN=24 → raw no-helmet precision 76/100 = 76%.
With the old symmetric 65% state bar, no-helmet-state precision on
test was already 79.8%; the bar below pushes it further.

Rule, fixed before looking at test: **smallest round-5 No Helmet
confidence bar reaching ≥99% no-helmet precision on train 5-fold
out-of-fold (OOF) probabilities** (replicating `train.py`: stratified
5-fold, seed 42, scaler + RBF SVM, Platt on OOF scores). That bar is
**85%** (80% gives 98.59% OOF precision; 85% gives 99.09%).

| Split | Bar | TP | FP | FN | Precision | Recall | F1 | Helmet FPR |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Train OOF (n=1292, 48.5% no-helmet) | 65% | 577 | 21 | 49 | 96.49% | 92.17% | 0.943 | 3.15% |
| Train OOF | **85%** | 547 | 5 | 79 | **99.09%** | 87.38% | 0.929 | 0.75% |
| Test held-out (n=583, 13.6% no-helmet) | 65% | 71 | 18 | 8 | 79.78% | 89.87% | 0.845 | 3.57% |
| Test held-out | **85%** | 64 | 8 | 15 | **88.89%** | 81.01% | 0.848 | 1.59% |

No-helmet average precision (score = 1 − p_helmet): train OOF
**0.985**, test **0.921**. The test precision at 85% (88.9%) is well
below the OOF precision (99.1%) mainly because precision depends on
prevalence: the test split is 13.6% no-helmet vs 48.5% in train, and
real road prevalence will differ again. The prevalence-independent
helmet false-positive rate improves 3.57% → 1.59% on test. F1 is
essentially unchanged (0.845 → 0.848): the bar trades recall for
precision, as intended — missed violations become Needs Review,
not silent passes.

## 2. Association geometry

Expanded motorcycle box: ±35% of width sideways, +85% of height
upward (where the rider sits), +15% downward. Two tiers:

- motorcycle score ≥0.20 (live ≥0.25): associates if ≥5% of the
  person box (head box for face-only candidates) is covered;
- weaker motorcycle (≥0.05): associates only if ≥80% of the person
  box lies inside the expanded box (geometric corroboration —
  close-up riders often have only a weak motorcycle detection).

Geometry/tier chosen on the valid split for association recall,
verified on test. Widening the expansion further (e.g. ±60%/+120%)
gained ≤1 matched rider while associating more extras, so it was
not adopted. Including bicycle class 1 was rejected by design
(cyclists/pedestrians must not become violations), even though it
would have associated 2 more matched riders on valid.

## 3. Multi-rider before/after (`eval_multi.py`, valid+test)

86 images with ≥2 GT heads, 311 GT heads. "Before" state numbers are
the counterfactual old rule (65% both labels, no association)
applied to the same detections.

| Metric | Before | After |
|---|---:|---:|
| Detection recall | 252/311 = 81.0% | 252/311 = 81.0% (unchanged) |
| Classification acc. on matched (raw label) | 93.3% | 93.3% (unchanged) |
| Extra detections | 116 | 116 (kept, as Needs Review if unassociated) |
| Matched riders on a motorcycle | n/a | 218/252 = 86.5% (valid 157/165 = 95.2%, test 61/87 = 70.1%) |
| No-Helmet state, matched: TP / FP | 23 / 12 | 16 / 2 |
| No-Helmet state precision (matched) | 65.7% | **88.9%** |
| No-Helmet state recall vs matched GT (26) | 88.5% | 61.5% (59.3% vs all 27 GT) |
| Extra detections flagged No Helmet | 18 | **5** |

States by ground truth after: helmet GT → Helmet 174 / No Helmet 2 /
Review 50; no-helmet GT → Helmet 1 / No Helmet 16 / Review 9.

Honest limitations:

- Association recall is much lower on the test split (70.1%) than
  valid (95.2%): many test images are close crops where the
  motorcycle is barely in frame — in 20 of 36 initially
  unassociated matched test riders, no motorcycle was detected at
  any score ≥0.05. Those riders become Needs Review, which is the
  safe failure mode, but it is a real recall cost: end-to-end
  no-helmet-state recall vs all GT is 59.3% on this set.
- There is no pedestrian/cyclist ground truth in this dataset, so
  the false-association rate (pedestrian next to a motorcycle) is
  **not measured** here; extras are mostly unlabelled real riders.
  The 18 → 5 drop in extra No-Helmet flags is suggestive, not proof.
- `samples/multi_mixed.jpg` (two head crops, no motorcycle in frame)
  now yields 2× Needs Review/`not_on_motorcycle` in photo/live mode
  instead of one Helmet + one No Helmet verdict. That is the
  intended behaviour; close-up mode still classifies single crops.

## 4. Tests

`tests/test_motorcycle_association.py` (thresholds, geometry tiers,
unassociated-never-violation, live unsure votes, close-up preserved,
sample end-to-end) plus updated `tests/test_multi_rider.py`.
Full suite: **61 passed**.

## Dataset dedupe / leakage check (2026-12-19)

- Exact SHA-256 duplicates across splits: none in `data/crops`
  (1,875 unique) or `data/raw` (1,518 unique).
- Near-duplicates by 64-bit dHash (Hamming distance <= 4) across
  raw splits: 3 pairs total (train/valid 1, valid/test 2), from
  same-source photo series. This is small but real leakage risk;
  headline metrics should be read with that caveat.
- No independent external dataset was available locally today, so
  no external-set claim is made. Next step: evaluate on a
  separately sourced road dataset before any deployment claim.

## 5. High-recall staged photo ensemble (2026-12-19, final)

Photo mode now runs staged passes, base first so well-localised
boxes win de-duplication: base YOLO11n@960 + YOLO11s@640, then
flip passes, then a YOLO11n@1600 (+flip) rescue pass kept only
for small heads (<=6.25% of frame width) — the tiny/distant
riders the base ensemble misses. Person-box containment >0.6
de-duplicates re-detected bodies; large low-score person boxes
in rescue stages are filtered. Tiling and larger single-pass
ensembles were tried and rejected (more extras, worse F1).
Video keeps the faster base ensemble; live keeps its strict
single-pass profile. Same held-out set as section 3:

| Metric | Before | Final staged |
|---|---:|---:|
| Detection recall | 252/311 = 81.0% | **257/311 = 82.6%** |
| Detected / extras | 368 / 116 | 372 / 115 |
| Precision proxy | 68.5% | **69.1%** |
| F1 proxy | 0.742 | **0.753** |
| Classification acc. on matched | 93.3% | 91.4% |
| Matched on motorcycle | 218/252 = 86.5% | 230/257 = 89.5% |
| No-Helmet state TP / FP (matched) | 16 / 2 | 16 / 4 |
| No-Helmet state precision | 88.9% | 80.0% |
| Extra detections flagged No Helmet | 5 | 5 |

Per split: valid 170/203 = 83.7% recall (detected 250, extras
80, precision proxy 68.0%, F1 0.751); test 87/108 = 80.6%
(detected 122, extras 35, precision proxy 71.3%, F1 0.757).
States by GT: helmet -> Helmet 179 / No Helmet 4 / Review 48;
no-helmet -> Helmet 1 / No Helmet 16 / Review 9.

Honest tradeoff: recall, precision proxy and F1 improved, but
matched classification (93.3% -> 91.4%) and No-Helmet-state
precision (88.9% -> 80.0%, two extra false flags) got worse.
Recall is still not near-perfect: 54 of 311 annotated heads are
missed, mostly tiny, distant or occluded. Human review of every
flag remains required. Configuration was selected mainly on the
valid split; test is reported, not tuned on, apart from the
final comparison above.
