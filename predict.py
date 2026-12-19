"""Predict Helmet / No Helmet for one image. Used by the Streamlit app."""
import os

import numpy as np

from features import extract

BASE = os.path.dirname(os.path.abspath(__file__))
_head = np.load(os.path.join(BASE, "model", "head.npz"))


def predict(img_bgr):
    """Returns (label, confidence_percent)."""
    feat = extract(img_bgr)
    x = (feat - _head["mean"]) / _head["std"]
    prob_helmet = 1 / (1 + np.exp(-(x @ _head["w"] + float(_head["b"]))))
    if prob_helmet >= 0.5:
        return "Helmet", float(prob_helmet * 100)
    return "No Helmet", float((1 - prob_helmet) * 100)
