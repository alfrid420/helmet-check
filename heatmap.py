"""Occlusion heatmap: which part of the photo changed the decision?

We cover one small patch at a time with grey and re-run the model.
If confidence drops a lot, that patch was important -> bright in map.
Simple to explain, no gradients needed (honest Grad-CAM alternative).
"""
import cv2
import numpy as np

from predict import predict


def occlusion_heatmap(img_bgr, grid=7):
    label, base_conf = predict(img_bgr)
    h, w = img_bgr.shape[:2]
    heat = np.zeros((grid, grid), dtype=np.float32)
    for i in range(grid):
        for j in range(grid):
            masked = img_bgr.copy()
            y1, y2 = i * h // grid, (i + 1) * h // grid
            x1, x2 = j * w // grid, (j + 1) * w // grid
            masked[y1:y2, x1:x2] = 128  # grey patch
            lab2, conf2 = predict(masked)
            # confidence in the ORIGINAL label after masking
            conf_original = conf2 if lab2 == label else 100 - conf2
            heat[i, j] = max(0.0, base_conf - conf_original)
    if heat.max() > 0:
        heat = heat / heat.max()
    heat_big = cv2.resize(heat, (w, h), interpolation=cv2.INTER_CUBIC)
    heat_color = cv2.applyColorMap((heat_big * 255).astype(np.uint8),
                                   cv2.COLORMAP_JET)
    overlay = cv2.addWeighted(img_bgr, 0.55, heat_color, 0.45, 0)
    return overlay
