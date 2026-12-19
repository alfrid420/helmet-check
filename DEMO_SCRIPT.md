# HelmetCheck — 2-minute demo script (v2)

**0:00–0:15 Problem**
"Every day riders die from head injuries that a helmet could prevent.
WHO says a helmet cuts death risk by 42% and head injury by 69%.
But checking every rider manually does not scale. So I built HelmetCheck."

**0:15–0:40 Helmet photo**
Open app. Tap Sample 1 (helmet).
"One photo, one answer — Helmet, about 96% confident. Green means safe,
and it answers in a fraction of a second on CPU, no GPU."

**0:40–1:05 No-helmet photo + heatmap**
Tap Sample 2 (no helmet), tick "Why? Show heatmap".
"Now a rider without a helmet — red alert. And this heatmap proves the
model is not guessing: we cover one patch at a time, and the bright
area is the head. The model looks at the right place."

**1:05–1:30 Camera / video / dashboard**
Show Live camera tab, then Impact dashboard.
"It also works live from a phone camera and on video — frames are
sampled and checked. Every check lands in this impact dashboard:
compliance percentage, flagged riders, and a downloadable CSV report.
At a parking gate or delivery fleet, that is the daily safety audit."

**1:30–2:00 Result + closing**
"On 583 held-out photos the model never trained on, accuracy is 95.4%,
and it catches 96.2% of no-helmet riders — that is the number that
saves lives. If confidence is low, it honestly asks for a clearer
photo instead of faking an answer. Version 2 checks one rider per
photo or frame; next is detecting every rider plus number-plate
reading. HelmetCheck — one photo, one answer, safer roads. Thank you."

## If judges ask
- Transfer learning? "MobileNetV2 already knows shapes from ImageNet;
  I froze it and trained only a small SVM on its 1280 pooled features."
- Why pooled features? "The final ImageNet layer compresses everything
  into 1000 class scores. The pooled features before it keep richer
  visual detail — switching to them took accuracy from 90.9% to 95.4%."
- Why crop? "Boxes crop the head, so the model learns the head, not background."
- Threshold/confidence? "Chosen by 5-fold cross-validation inside the
  training data only. The test set was never used for tuning."
- Heatmap type? "Occlusion heatmap — patch covering, simple and honest."
- Edge cases? "Blurry or tiny heads get a low-confidence warning, and
  batch upload, camera and video are all in the same app."
