# HelmetCheck — Performance

Measured 2026-12-19 09:13 UTC by `benchmark.py` (real runs, no estimates).

## Machine

- Linux 7.0.0-58-generic (x86_64), 4 CPUs, 7.8 GiB RAM — shared VM, so treat absolute numbers as indicative; relative costs (predict vs ensemble vs overlay) are the robust part.
- Python 3.12.3, OpenCV 5.1.0, NumPy 2.5.5, CPU-only inference (ONNX via OpenCV DNN).

## Cold start

- Import pipeline modules (core/predict/multi_rider/evidence/tracking/events), fresh interpreter: median 0.96 s (min 0.83 s, max 1.19 s, n=3).
- Import `live_camera` (pulls av + streamlit-webrtc): median 2.85 s (min 1.18 s, max 6.68 s, n=3).
- In-process import of predict + multi_rider: 19.5 ms (models load lazily on first use).
- First `predict()` call (loads MobileNetV2 features + SVM head): 0.12 s -> Helmet 100.0%.
- First `check_multi()` call (loads YOLO11n + YOLO11s-fp16 + YuNet): 1.71 s, 2 riders on multi_mixed.jpg.

## Warm latency

| Operation | Median | Mean | p95 | n |
|---|---|---|---|---|
| `predict` sample_helmet.jpg 313x454 | 14.9 ms | 30.9 ms | 76.1 ms | 30 |
| `predict` sample_no_helmet.jpg 313x254 | 11.0 ms | 23.0 ms | 61.7 ms | 30 |
| `check_multi` photo ensemble, multi_mixed.jpg (2 riders) | 895.8 ms | 880.2 ms | 1082.5 ms | 5 |
| `check_multi` photo ensemble, multi_riders.jpg (4 riders) | 877.9 ms | 892.7 ms | 1084.3 ms | 5 |
| `check_multi` live profile (YOLO11n@640, no annotate), multi_mixed.jpg | 273.0 ms | 276.3 ms | 311.1 ms | 5 |

Live-profile throughput equivalent: ~3.7 inference passes/s on this machine (the live UI additionally skips frames and adapts input size, so displayed video stays smoother than the inference rate). Photo mode deliberately trades speed for recall (two YOLO passes + YuNet + per-rider classify).

## Per-frame overlay + tracking

- `draw_live_overlay`: median 0.5 ms (mean 0.5 ms, p95 0.5 ms, n=100) at 1280x720 with 2 riders, incl. frame copy.
- `IoUTracker.update` (4 detections): median 0.03 ms (p95 0.04 ms, n=200) — negligible next to inference.

## Memory (this benchmark process)

- RSS at start (cv2/numpy imported): 42 MiB
- RSS after first predict (classifier loaded): 101 MiB
- RSS after first check_multi (all detectors loaded): 391 MiB
- Peak RSS (ru_maxrss) at end: 441 MiB

## Model files

| File | Size | Loaded at runtime |
|---|---|---|
| `model/face_detection_yunet_2023mar.onnx` | 0.22 MiB | yes |
| `model/head.npz` | 2.93 MiB | yes |
| `model/metrics.json` | 0.00 MiB | yes |
| `model/mobilenetv2-12.onnx` | 13.32 MiB | no (spare / training artefact) |
| `model/mobilenetv2_features.onnx` | 13.32 MiB | yes |
| `model/yolo11n.onnx` | 10.42 MiB | yes |
| `model/yolo11s.onnx` | 36.27 MiB | no (spare / training artefact) |
| `model/yolo11s_fp16.onnx` | 18.18 MiB | yes |
| **Total on disk** | **94.7 MiB** | runtime-required subset: 45.1 MiB |

Reproduce: `./venv/bin/python benchmark.py` (rewrites this file).
