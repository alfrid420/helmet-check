"""Train the helmet classifier on frozen MobileNetV2 pooled features.

v2 recipe (chosen by 5-fold cross-validation INSIDE the train split;
the held-out test split is only reported, never used for tuning):
1. Frozen MobileNetV2 turns each head crop into 1280 pooled features.
2. StandardScaler + RBF-kernel SVM (C=1, class_weight='balanced').
   It beat logistic regression, logit features, augmentation-trained
   variants and flip test-time augmentation in cross-validation.
3. Decision threshold + Platt calibration are fitted on out-of-fold
   CV scores, so confidence % means something real.
4. The SVM is exported to plain NumPy arrays (model/head.npz);
   the app runs it with NumPy only, no scikit-learn needed.

Training-time dependency: pip install scikit-learn
"""
import glob
import json
import os
import warnings

warnings.filterwarnings("ignore")

import cv2
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, balanced_accuracy_score,
                             confusion_matrix, roc_auc_score)
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from features import extract

BASE = os.path.dirname(os.path.abspath(__file__))
CROPS = os.path.join(BASE, "data", "crops")


def load(split):
    X, y = [], []
    for label, name in [(1, "helmet"), (0, "no_helmet")]:
        for path in sorted(glob.glob(os.path.join(CROPS, split, name, "*.jpg"))):
            img = cv2.imread(path)
            if img is None:
                continue
            X.append(extract(img))
            y.append(label)
    return np.array(X), np.array(y)


def make_model():
    return make_pipeline(StandardScaler(),
                         SVC(C=1, class_weight="balanced"))


def main():
    print("Extracting train features...")
    X_train, y_train = load("train")
    print("Extracting test features...")
    X_test, y_test = load("test")
    print("train", X_train.shape, "helmet", int(y_train.sum()))
    print("test ", X_test.shape, "helmet", int(y_test.sum()))

    # --- cross-validation inside train only: threshold + calibration ---
    cv = StratifiedKFold(5, shuffle=True, random_state=42)
    cv_scores = cross_val_predict(make_model(), X_train, y_train, cv=cv,
                                  method="decision_function")
    grid = np.linspace(-0.3, 0.3, 121)
    balanced = [balanced_accuracy_score(y_train, cv_scores > t) for t in grid]
    threshold = float(grid[int(np.argmax(balanced))])
    cv_acc = float(accuracy_score(y_train, cv_scores > threshold))
    cv_bal = float(max(balanced))
    print(f"CV threshold {threshold:.3f}  CV acc {cv_acc:.4f}  "
          f"CV balanced {cv_bal:.4f}")

    platt = LogisticRegression(C=1000).fit(cv_scores.reshape(-1, 1), y_train)
    platt_a = float(platt.coef_[0][0])
    platt_b = float(platt.intercept_[0])
    prob_threshold = 1.0 / (1.0 + np.exp(-(platt_a * threshold + platt_b)))

    # --- final model on all train data, report held-out test once ---
    model = make_model()
    model.fit(X_train, y_train)
    test_scores = model.decision_function(X_test)
    pred = (test_scores > threshold).astype(int)
    acc = float(accuracy_score(y_test, pred))
    bal = float(balanced_accuracy_score(y_test, pred))
    auc = float(roc_auc_score(y_test, test_scores))
    tn, fp, fn, tp = confusion_matrix(y_test, pred).ravel()
    print(f"TEST accuracy {acc:.4f} balanced {bal:.4f} AUC {auc:.4f}")
    print(f"confusion: TP={tp} TN={tn} FP={fp} FN={fn}")

    scaler, svc = model[0], model[1]
    np.savez(os.path.join(BASE, "model", "head.npz"),
             support=svc.support_vectors_.astype(np.float32),
             coef=svc.dual_coef_[0].astype(np.float32),
             intercept=np.float32(svc.intercept_[0]),
             gamma=np.float32(svc._gamma),
             mean=scaler.mean_.astype(np.float32),
             std=scaler.scale_.astype(np.float32),
             platt_a=np.float32(platt_a), platt_b=np.float32(platt_b),
             prob_threshold=np.float32(prob_threshold))
    metrics = {
        "version": "v2 pooled-features SVM",
        "test_accuracy": round(acc, 4),
        "test_balanced_accuracy": round(bal, 4),
        "test_auc": round(auc, 4),
        "test_images": int(len(y_test)),
        "helmet_recall": round(tp / (tp + fn), 4),
        "no_helmet_recall": round(tn / (tn + fp), 4),
        "confusion": {"tp": int(tp), "tn": int(tn),
                      "fp": int(fp), "fn": int(fn)},
        "cv_accuracy": round(cv_acc, 4),
        "cv_balanced_accuracy": round(cv_bal, 4),
        "train_crops": int(len(y_train)),
        "decision_threshold_cv": round(threshold, 3),
    }
    with open(os.path.join(BASE, "model", "metrics.json"), "w") as f:
        json.dump(metrics, f, indent=2)
    print(metrics)


if __name__ == "__main__":
    main()
