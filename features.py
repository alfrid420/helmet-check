"""MobileNetV2 pooled-feature extraction with OpenCV DNN (no TensorFlow).

v2 improvement: v1 used the 1000 ImageNet class scores (logits) as
features. v2 uses the 1280-d pooled features from just before that final
ImageNet layer -- richer visual features, so the helmet classifier on
top separates the two classes much better (see README metrics).

The shipped ONNX (model/mobilenetv2_features.onnx) is the standard
MobileNetV2 with that pooled tensor exposed as a second output named
"472". Regenerate it with make_features_model.py.
"""
import os
import threading

import cv2
import numpy as np

BASE = os.path.dirname(os.path.abspath(__file__))
ONNX = os.path.join(BASE, "model", "mobilenetv2_features.onnx")
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)

_net = None
# OpenCV DNN nets are not thread-safe; the live-camera inference
# thread and the main Streamlit thread may classify concurrently.
_lock = threading.Lock()


def _get_net():
    global _net
    if _net is None:
        _net = cv2.dnn.readNetFromONNX(ONNX)
    return _net


def extract(img_bgr):
    """One BGR image -> 1280-d MobileNetV2 pooled feature vector."""
    img = cv2.resize(img_bgr, (224, 224))
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    img = (img - MEAN) / STD
    blob = img.transpose(2, 0, 1)[None]  # NCHW
    with _lock:
        net = _get_net()
        net.setInput(blob)
        return net.forward(["472"])[0][0].astype(np.float32)
