"""Crop helmet / no-helmet heads from COCO boxes.

Dataset: Hugging Face harijawahar/Helmet_Detection (Roboflow export,
1,518 images, COCO boxes: Helmet / NOHelmet). Kaggle andrewmvd needed
login, so this public mirror-style alternative was used instead.
"""
import json
import os

import cv2

BASE = os.path.dirname(os.path.abspath(__file__))
RAW = os.path.join(BASE, "data", "raw")
OUT = os.path.join(BASE, "data", "crops")
# train split trains the model; valid+test are held out for honest testing
SPLITS = {"train": "train", "valid": "test", "test": "test"}
NAMES = {1: "helmet", 2: "no_helmet"}


def main():
    counts = {}
    for split, target in SPLITS.items():
        folder = os.path.join(RAW, split)
        data = json.load(open(os.path.join(folder, "_annotations.coco.json")))
        images = {im["id"]: im for im in data["images"]}
        for i, ann in enumerate(data["annotations"]):
            if ann["category_id"] not in NAMES:
                continue
            im = images[ann["image_id"]]
            img = cv2.imread(os.path.join(folder, im["file_name"]))
            if img is None:
                continue
            x, y, w, h = ann["bbox"]
            pad_x, pad_y = w * 0.20, h * 0.20  # a little context around head
            x1 = max(0, int(x - pad_x)); y1 = max(0, int(y - pad_y))
            x2 = min(img.shape[1], int(x + w + pad_x))
            y2 = min(img.shape[0], int(y + h + pad_y))
            if x2 - x1 < 20 or y2 - y1 < 20:
                continue
            crop = img[y1:y2, x1:x2]
            label = NAMES[ann["category_id"]]
            out_dir = os.path.join(OUT, target, label)
            os.makedirs(out_dir, exist_ok=True)
            cv2.imwrite(os.path.join(out_dir, f"{split}_{i}.jpg"), crop)
            counts[(target, label)] = counts.get((target, label), 0) + 1
    for key in sorted(counts):
        print(key, counts[key])


if __name__ == "__main__":
    main()
