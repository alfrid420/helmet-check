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

from core import (HELMET_MIN_CONF, MODEL_VERSION, NO_HELMET_MIN_CONF,
                  classify_state, logger, validate_models)
from features import extract

BASE = os.path.dirname(os.path.abspath(__file__))
_missing = validate_models()
if _missing:
    logger.error("missing model files: %s", _missing)
_head = np.load(os.path.join(BASE, "model", "head.npz"))

# Below these confidences the app asks for a clearer photo instead
# of pretending to be sure (honest uncertainty band). Precision-
# first: the No Helmet (violation) state needs >= 85%, Helmet
# >= 65% -- see core.py / EVALUATION.md for the derivation.
UNCERTAIN_BELOW = HELMET_MIN_CONF
__all__ = ["prob_helmet", "predict", "predict_state",
           "UNCERTAIN_BELOW", "NO_HELMET_MIN_CONF"]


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
        return "Helmet", float(min(p * 100, 99.9))
    return "No Helmet", float(min((1 - p) * 100, 99.9))


def predict_state(img_bgr):
    """(state, confidence) with Needs Review below the honest band."""
    label, conf = predict(img_bgr)
    return classify_state(label, conf), conf
