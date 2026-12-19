# 🪖 HelmetCheck — Road Safety Hackathon 2027

**One photo. One answer: is the rider wearing a helmet?**

Upload a rider photo → instant **Helmet / No Helmet** verdict with confidence,
plus a heatmap showing which part of the photo the model looked at.

![HelmetCheck verdict](screenshots_verdict.png)

## Why it matters
- Wearing a helmet reduces the risk of **death by 42%** and **head injury by 69%** (WHO).
- Manual checking at every signal does not scale. A camera + model can flag
  no-helmet riders automatically — for enforcement, parking-gate checks, and
  fleet/delivery-rider safety audits.

## Result (honest, held-out)
| Metric | Value |
|---|---|
| Test accuracy | **90.9%** |
| Held-out test crops | 583 (504 helmet, 79 no-helmet) |
| No-helmet recall | 73/79 = **92.4%** |
| Helmet recall | 457/504 = **90.7%** |
| Confusion | TP 457 · TN 73 · FP 6 · FN 47 |
| Speed | ~1 sec/photo on CPU, no GPU |

## How it works
1. **Crop the head** — dataset COCO bounding boxes crop each head, so the
   model learns the head region, not the background. (`prepare_data.py`)
2. **MobileNetV2 transfer learning** — pretrained on ImageNet, frozen.
   It turns each crop into 1000 features. (`features.py`, OpenCV DNN + ONNX,
   no TensorFlow needed)
3. **Train only the final layer** — logistic regression on those features,
   with horizontal-flip augmentation (1,292 crops → 2,584). (`train.py`)
4. **Occlusion heatmap** — cover one patch at a time and re-predict;
   bright areas changed the decision most. (`heatmap.py`)

## Run it
```bash
pip install -r requirements.txt
streamlit run app.py
```
Then upload a photo, upload many at once (batch), or tap a sample.

Retrain from scratch:
```bash
python prepare_data.py   # crop heads from data/raw COCO boxes
python train.py          # extract features, train head, print test metrics
```

## Dataset
Hugging Face `harijawahar/Helmet_Detection` — Roboflow export, 1,518 images,
COCO boxes (Helmet / NOHelmet). The originally planned Kaggle dataset
(`andrewmvd`) requires Kaggle login, so this public alternative was used and
is credited here. Train split trains the model; valid+test are held out.

## Honest limitation
Version 1 checks **one rider / head region per photo**. It does not yet find
every rider in a full traffic frame.

## Future work
- Video detection for every rider in frame (YOLO + this classifier)
- Number-plate reading for automatic challan / gate entry
- Night and rain augmentation, Indian traffic fine-tuning

## Project structure
```
app.py            Streamlit UI (upload, batch, samples, gauge, heatmap)
predict.py        Helmet / No Helmet + confidence for one image
heatmap.py        Occlusion heatmap (explainability)
features.py       Frozen MobileNetV2 feature extractor (OpenCV DNN)
prepare_data.py   COCO boxes -> helmet / no_helmet head crops
train.py          Train final layer, report held-out metrics
model/            mobilenetv2-12.onnx, head.npz, metrics.json
samples/          Demo photos + heatmaps
```
