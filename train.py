"""Train the final layer (logistic regression) on MobileNetV2 features.

Steps Monu can explain:
1. Frozen MobileNetV2 turns each head crop into 1000 numbers (features).
2. We train only a small logistic-regression layer on those numbers.
3. Flip augmentation: every train crop is also used mirrored.
4. Test on held-out valid+test crops the model never trained on.
"""
import glob
import json
import os

import cv2
import numpy as np

from features import extract

BASE = os.path.dirname(os.path.abspath(__file__))
CROPS = os.path.join(BASE, "data", "crops")


def load(split, augment=False):
    X, y = [], []
    for label, name in [(1, "helmet"), (0, "no_helmet")]:
        for path in sorted(glob.glob(os.path.join(CROPS, split, name, "*.jpg"))):
            img = cv2.imread(path)
            if img is None:
                continue
            X.append(extract(img)); y.append(label)
            if augment:  # horizontal flip = free extra training image
                X.append(extract(cv2.flip(img, 1))); y.append(label)
    return np.array(X), np.array(y, dtype=np.float32)


def sigmoid(z):
    return 1 / (1 + np.exp(-z))


def main():
    print("Extracting train features...")
    X_train, y_train = load("train", augment=True)
    print("Extracting test features...")
    X_test, y_test = load("test")
    print("train", X_train.shape, "helmet", int(y_train.sum()))
    print("test ", X_test.shape, "helmet", int(y_test.sum()))

    mean, std = X_train.mean(0), X_train.std(0) + 1e-6
    Xtr = (X_train - mean) / std
    Xte = (X_test - mean) / std

    # logistic regression, plain gradient descent, class-balanced
    rng = np.random.default_rng(42)
    w = rng.normal(0, 0.01, Xtr.shape[1]).astype(np.float32)
    b = 0.0
    pos = y_train.mean()
    sample_w = np.where(y_train == 1, 0.5 / pos, 0.5 / (1 - pos)).astype(np.float32)
    for epoch in range(300):
        p = sigmoid(Xtr @ w + b)
        err = (p - y_train) * sample_w
        grad_w = Xtr.T @ err / len(y_train) + 0.001 * w  # L2
        grad_b = err.mean()
        w -= 0.5 * grad_w
        b -= 0.5 * grad_b
        if epoch % 100 == 0:
            acc = ((p > 0.5) == y_train).mean()
            print(f"epoch {epoch} train acc {acc:.3f}")

    prob = sigmoid(Xte @ w + b)
    pred = (prob > 0.5).astype(int)
    acc = float((pred == y_test).mean())
    tp = int(((pred == 1) & (y_test == 1)).sum())
    tn = int(((pred == 0) & (y_test == 0)).sum())
    fp = int(((pred == 1) & (y_test == 0)).sum())
    fn = int(((pred == 0) & (y_test == 1)).sum())
    print(f"TEST accuracy {acc:.4f}")
    print(f"confusion: TP={tp} TN={tn} FP={fp} FN={fn}")

    np.savez(os.path.join(BASE, "model", "head.npz"),
             w=w, b=np.float32(b), mean=mean, std=std)
    metrics = {"test_accuracy": round(acc, 4), "test_images": int(len(y_test)),
               "train_crops_with_flip": int(len(y_train)),
               "confusion": {"tp": tp, "tn": tn, "fp": fp, "fn": fn}}
    json.dump(metrics, open(os.path.join(BASE, "model", "metrics.json"), "w"),
              indent=2)
    print(metrics)


if __name__ == "__main__":
    main()
