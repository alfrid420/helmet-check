"""MobileNetV2 feature extraction with OpenCV DNN (no TensorFlow needed).

MobileNetV2 is pretrained on ImageNet and frozen. We take its 1000-d
output as image features, then train only a small final layer on top.
That is transfer learning: same idea as the retinopathy project.
"""
import os

import cv2
import numpy as np

BASE = os.path.dirname(os.path.abspath(__file__))
ONNX = os.path.join(BASE, "model", "mobilenetv2-12.onnx")
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)

_net = None


def _get_net():
    global _net
    if _net is None:
        _net = cv2.dnn.readNetFromONNX(ONNX)
    return _net


def extract(img_bgr):
    """One BGR image -> 1000-d MobileNetV2 feature vector."""
    img = cv2.resize(img_bgr, (224, 224))
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    img = (img - MEAN) / STD
    blob = img.transpose(2, 0, 1)[None]  # NCHW
    net = _get_net()
    net.setInput(blob)
    return net.forward()[0].astype(np.float32)
