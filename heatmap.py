"""Occlusion heatmap: which part of the photo changed the decision?

We cover one small patch at a time with grey and re-run the model.
If helmet probability moves a lot, that patch mattered -> bright.
Simple to explain, no gradients needed (honest Grad-CAM alternative).
v2: finer 9x9 grid, blurred map, overlay only where it matters.
"""
import cv2
import numpy as np

from predict import prob_helmet


def occlusion_heatmap(img_bgr, grid=9):
    base = prob_helmet(img_bgr)
    h, w = img_bgr.shape[:2]
    heat = np.zeros((grid, grid), dtype=np.float32)
    for i in range(grid):
        for j in range(grid):
            masked = img_bgr.copy()
            y1, y2 = i * h // grid, (i + 1) * h // grid
            x1, x2 = j * w // grid, (j + 1) * w // grid
            masked[y1:y2, x1:x2] = 128  # grey patch
            heat[i, j] = abs(base - prob_helmet(masked))
    if heat.max() > 0:
        heat = heat / heat.max()
    heat_big = cv2.resize(heat, (w, h), interpolation=cv2.INTER_CUBIC)
    heat_big = cv2.GaussianBlur(heat_big, (0, 0), sigmaX=w / 25)
    if heat_big.max() > 0:
        heat_big = heat_big / heat_big.max()
    heat_color = cv2.applyColorMap((heat_big * 255).astype(np.uint8),
                                   cv2.COLORMAP_JET)
    alpha = (heat_big * 0.55)[..., None]  # strong only where it matters
    overlay = (img_bgr * (1 - alpha) + heat_color * alpha).astype(np.uint8)
    return overlay
