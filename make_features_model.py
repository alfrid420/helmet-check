"""Expose MobileNetV2's 1280-d pooled features as an ONNX output.

Input : model/mobilenetv2-12.onnx   (standard ONNX Model Zoo MobileNetV2)
Output: model/mobilenetv2_features.onnx  (same weights, extra output "472")

Needs the `onnx` package (training-time only, not needed to run the app):
    pip install onnx && python make_features_model.py
"""
import os

import onnx
from onnx import TensorProto, helper

BASE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(BASE, "model", "mobilenetv2-12.onnx")
DST = os.path.join(BASE, "model", "mobilenetv2_features.onnx")

model = onnx.load(SRC)
if "472" not in [o.name for o in model.graph.output]:
    model.graph.output.append(
        helper.make_tensor_value_info("472", TensorProto.FLOAT, [None, 1280]))
onnx.save(model, DST)
print("saved", DST)
