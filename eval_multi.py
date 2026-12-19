"""Honest multi-rider evaluation on held-out valid+test images.

Ground truth: COCO Helmet/NOHelmet boxes in data/raw/{valid,test}.
Only images with >=2 annotated heads are scored. A detected rider
matches a ground-truth head if IoU > 0.08 (head boxes from person
detection are approximate); each GT head matches at most one rider.
Reports detection recall, classification accuracy on matched riders,
and extra (unmatched) detections. Note: dataset annotations are
incomplete in crowded scenes, so some "extra" detections are real
riders the dataset never labelled -- recall/accuracy are the honest
headline numbers, extras are reported for transparency.

Run: python eval_multi.py
"""
import collections
import json
import os

import cv2

from multi_rider import check_multi, _iou

BASE = os.path.dirname(os.path.abspath(__file__))


def evaluate(split):
    with open(os.path.join(BASE, "data", "raw", split,
                           "_annotations.coco.json")) as fh:
        data = json.load(fh)
    images = {i["id"]: i for i in data["images"]}
    anns = collections.defaultdict(list)
    for a in data["annotations"]:
        if a["category_id"] in (1, 2):  # 1=Helmet 2=NOHelmet
            anns[a["image_id"]].append(a)
    s = collections.Counter()
    for iid, aa in anns.items():
        if len(aa) < 2:
            continue
        img = cv2.imread(os.path.join(BASE, "data", "raw", split,
                                      images[iid]["file_name"]))
        if img is None:
            continue
        riders, _ = check_multi(img)
        s["images"] += 1
        s["detected"] += len(riders)
        used = set()
        for a in aa:
            cat = "helmet" if a["category_id"] == 1 else "no_helmet"
            s[cat + "_gt"] += 1
            best, best_i = 0.08, -1
            for i, r in enumerate(riders):
                if i in used:
                    continue
                v = _iou(a["bbox"], r["box"])
                if v > best:
                    best, best_i = v, i
            if best_i >= 0:
                used.add(best_i)
                s[cat + "_matched"] += 1
                s["matched"] += 1
                correct = (riders[best_i]["label"] == "Helmet") == \
                    (cat == "helmet")
                s[cat + "_correct"] += correct
                s["correct"] += correct
        s["extra"] += len(riders) - len(used)
    return s


if __name__ == "__main__":
    total = collections.Counter()
    for split in ("valid", "test"):
        s = evaluate(split)
        total.update(s)
        gt = s["helmet_gt"] + s["no_helmet_gt"]
        print(f"{split}: images={s['images']} GT heads={gt} "
              f"detected={s['detected']} matched={s['matched']} "
              f"recall={s['matched']/gt:.1%} "
              f"cls_acc_matched={s['correct']/max(1,s['matched']):.1%} "
              f"helmet_recall={s['helmet_matched']/s['helmet_gt']:.1%} "
              f"no_helmet_recall={s['no_helmet_matched']/max(1,s['no_helmet_gt']):.1%} "
              f"extra={s['extra']}")
    gt = total["helmet_gt"] + total["no_helmet_gt"]
    print(f"TOTAL: images={total['images']} GT heads={gt} "
          f"detected={total['detected']} matched={total['matched']} "
          f"recall={total['matched']/gt:.1%} "
          f"cls_acc_matched={total['correct']/total['matched']:.1%} "
          f"helmet {total['helmet_correct']}/{total['helmet_matched']} "
          f"no-helmet {total['no_helmet_correct']}/{total['no_helmet_matched']} "
          f"extra={total['extra']}")
