"""Predict Helmet / No Helmet for one image. Used by the Streamlit app.

Classifier: RBF-kernel SVM trained on frozen MobileNetV2 pooled
features (train.py). The SVM is exported to plain NumPy arrays in
model/head.npz, so the app needs no scikit-learn at run time:

    score = sum_i coef_i * exp(-gamma * ||x - support_i||^2) + intercept
    prob_helmet = sigmoid(platt_a * score + platt_b)   (calibration)

The decision threshold was chosen on 5-fold cross-validation inside
the training set only (never on the held-out test set).
"""
import os

import numpy as np

from features import extract

BASE = os.path.dirname(os.path.abspath(__file__))
_head = np.load(os.path.join(BASE, "model", "head.npz"))

# Below this confidence the app asks for a clearer photo instead of
# pretending to be sure (honest uncertainty band).
UNCERTAIN_BELOW = 65.0


def prob_helmet(img_bgr):
    """Calibrated probability (0-1) that the rider wears a helmet."""
    feat = extract(img_bgr)
    x = (feat - _head["mean"]) / _head["std"]
    diff = _head["support"] - x
    kernel = np.exp(-float(_head["gamma"]) * np.sum(diff * diff, axis=1))
    score = float(_head["coef"] @ kernel + float(_head["intercept"]))
    z = float(_head["platt_a"]) * score + float(_head["platt_b"])
    return 1.0 / (1.0 + np.exp(-z))


def predict(img_bgr):
    """Returns (label, confidence_percent)."""
    p = prob_helmet(img_bgr)
    threshold = float(_head["prob_threshold"])
    if p >= threshold:
        return "Helmet", float(p * 100)
    return "No Helmet", float((1 - p) * 100)
