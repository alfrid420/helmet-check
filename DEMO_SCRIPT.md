# HelmetCheck — 2-minute demo script

**0:00–0:15 Problem**
"Every day riders die from head injuries that a helmet could prevent.
WHO says a helmet cuts death risk by 42% and head injury by 69%.
But checking every rider manually does not scale. So I built HelmetCheck."

**0:15–0:45 Helmet photo**
Open app. Tap Sample 1 (helmet).
"One photo, one answer — Helmet, 99.9% confident. Green means safe."

**0:45–1:15 No-helmet photo**
Tap Sample 2 (no helmet).
"Now a rider without a helmet — red alert, No Helmet, 99.9% confident.
This is the case enforcement needs to catch."

**1:15–1:40 Heatmap**
Tick "Why? Show heatmap".
"Judges may ask: is the model guessing? We cover one patch at a time.
Bright areas changed the decision most — the model is looking at the head."

**1:40–2:00 Result + closing**
"On 583 held-out photos the model never trained on, accuracy is 90.9%,
and it catches 92.4% of no-helmet riders. Version 1 checks one rider;
next is video for every rider plus number-plate reading.
HelmetCheck — one photo, one answer, safer roads. Thank you."

## If judges ask
- Transfer learning? "MobileNetV2 already knows shapes from ImageNet;
  I froze it and trained only the final layer on helmet head crops."
- Why crop? "Boxes crop the head, so the model learns the head, not background."
- Heatmap type? "Occlusion heatmap — patch covering, simple and honest."
