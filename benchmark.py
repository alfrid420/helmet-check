"""HelmetCheck performance benchmark -> PERFORMANCE.md.

Measures, on this machine, with real runs (no estimates):
  * cold import time (fresh subprocess, pipeline vs live-camera)
  * first-call latency (includes lazy model loading)
  * warm predict() latency on the single-rider samples
  * warm check_multi() latency, photo ensemble + live profile
  * draw_live_overlay() per-frame cost and IoUTracker update cost
  * process memory (RSS now / peak) before and after model load
  * model file sizes on disk (loaded at runtime vs spare files)

Usage:  ./venv/bin/python benchmark.py [--quick]
Writes PERFORMANCE.md next to this file and prints it.
"""
import argparse
import os
import platform
import resource
import statistics
import subprocess
import sys
import time
from datetime import datetime, timezone

BASE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BASE)


def rss_mb():
    """Current resident set size in MiB (Linux /proc, ru_maxrss peak)."""
    try:
        with open("/proc/self/status") as fh:
            for line in fh:
                if line.startswith("VmRSS:"):
                    return int(line.split()[1]) / 1024.0
    except OSError:
        pass
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0


def peak_rss_mb():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0


def stats(times):
    times = sorted(times)
    p95 = times[min(len(times) - 1, int(round(0.95 * len(times))) - 1)]
    return {"n": len(times), "mean": statistics.mean(times),
            "median": statistics.median(times), "p95": p95,
            "min": times[0], "max": times[-1]}


def timed(fn, n):
    out = []
    for _ in range(n):
        t0 = time.perf_counter()
        fn()
        out.append(time.perf_counter() - t0)
    return stats(out)


def ms(s):
    return f"{s * 1000:.1f} ms"


def cold_import(modules, repeats=3):
    code = "import " + ", ".join(modules)
    times = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        subprocess.run([sys.executable, "-c", code], cwd=BASE,
                       check=True, capture_output=True)
        times.append(time.perf_counter() - t0)
    return stats(times)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true",
                    help="fewer repetitions")
    args = ap.parse_args()
    n_predict = 10 if args.quick else 30
    n_multi = 3 if args.quick else 5

    import cv2
    import numpy as np

    rss_start = rss_mb()
    lines = []
    add = lines.append

    # ---- cold imports (fresh interpreter each time) ----
    pipe = cold_import(["core", "predict", "multi_rider", "evidence",
                        "tracking", "events"])
    try:
        live_imp = cold_import(["live_camera"])
        live_imp_txt = (f"median {live_imp['median']:.2f} s "
                        f"(min {live_imp['min']:.2f} s, "
                        f"max {live_imp['max']:.2f} s, "
                        f"n={live_imp['n']})")
    except subprocess.CalledProcessError:
        live_imp_txt = "unavailable (av/streamlit_webrtc import failed)"

    # ---- in-process imports + first calls (lazy model load) ----
    t0 = time.perf_counter()
    from predict import predict
    from multi_rider import check_multi
    import_s = time.perf_counter() - t0

    helmet = cv2.imread(os.path.join(BASE, "samples/sample_helmet.jpg"))
    no_helmet = cv2.imread(
        os.path.join(BASE, "samples/sample_no_helmet.jpg"))
    multi_mixed = cv2.imread(os.path.join(BASE, "samples/multi_mixed.jpg"))
    multi_riders = cv2.imread(
        os.path.join(BASE, "samples/multi_riders.jpg"))
    for name, img in [("sample_helmet", helmet),
                      ("sample_no_helmet", no_helmet),
                      ("multi_mixed", multi_mixed),
                      ("multi_riders", multi_riders)]:
        assert img is not None, f"missing sample {name}"

    t0 = time.perf_counter()
    label, conf = predict(helmet)
    first_predict = time.perf_counter() - t0
    rss_after_predict = rss_mb()

    t0 = time.perf_counter()
    riders_mixed, _ = check_multi(multi_mixed)
    first_multi = time.perf_counter() - t0
    rss_after_multi = rss_mb()

    # ---- warm latencies ----
    for _ in range(2):
        predict(helmet)
        predict(no_helmet)
    pred_helmet = timed(lambda: predict(helmet), n_predict)
    pred_no = timed(lambda: predict(no_helmet), n_predict)

    check_multi(multi_riders)  # warm the second sample's path too
    multi_mixed_t = timed(lambda: check_multi(multi_mixed), n_multi)
    riders_all, _ = check_multi(multi_riders)
    multi_riders_t = timed(lambda: check_multi(multi_riders), n_multi)

    check_multi(multi_mixed, live=True, annotate=False)
    live_t = timed(
        lambda: check_multi(multi_mixed, live=True, annotate=False),
        n_multi)

    # ---- overlay + tracker (per-frame costs) ----
    overlay_txt = "unavailable (av/streamlit_webrtc import failed)"
    try:
        from live_camera import draw_live_overlay
        frame = np.zeros((720, 1280, 3), np.uint8)
        riders = [
            {"box": [100, 100, 160, 160], "label": "Helmet",
             "state": "Helmet", "confidence": 96.0,
             "frame_shape": frame.shape},
            {"box": [500, 100, 160, 160], "label": "No Helmet",
             "state": "No Helmet", "confidence": 97.0,
             "frame_shape": frame.shape},
        ]
        ov = timed(lambda: draw_live_overlay(frame.copy(), riders,
                                            infer_fps=5.0,
                                            video_fps=30.0), 100)
        overlay_txt = (f"median {ms(ov['median'])} "
                       f"(mean {ms(ov['mean'])}, p95 {ms(ov['p95'])}, "
                       f"n={ov['n']}) at 1280x720 with 2 riders, "
                       f"incl. frame copy")
    except ImportError:
        pass

    from tracking import IoUTracker
    tracker = IoUTracker()
    det = [{"box": [100 + 200 * i, 100, 80, 80],
            "state": "No Helmet", "confidence": 95.0}
           for i in range(4)]
    tick = [2000.0]

    def tracker_step():
        tick[0] += 0.1
        tracker.update(det, timestamp=tick[0])

    trk = timed(tracker_step, 200)

    # ---- model files ----
    try:
        from core import REQUIRED_MODELS
        required = set(REQUIRED_MODELS)
    except Exception:
        required = set()
    model_rows, total_bytes, required_bytes = [], 0, 0
    model_dir = os.path.join(BASE, "model")
    for name in sorted(os.listdir(model_dir)):
        path = os.path.join(model_dir, name)
        if not os.path.isfile(path):
            continue
        size = os.path.getsize(path)
        total_bytes += size
        rel = f"model/{name}"
        used = rel in required
        if used:
            required_bytes += size
        model_rows.append((rel, size, used))

    mem_total = ""
    try:
        with open("/proc/meminfo") as fh:
            for line in fh:
                if line.startswith("MemTotal:"):
                    mem_total = f", {int(line.split()[1]) / 1048576:.1f} GiB RAM"
    except OSError:
        pass

    now = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    add("# HelmetCheck — Performance")
    add("")
    add(f"Measured {now} by `benchmark.py` (real runs, no estimates).")
    add("")
    add("## Machine")
    add("")
    add(f"- {platform.system()} {platform.release()} "
        f"({platform.machine()}), {os.cpu_count()} CPUs{mem_total} "
        f"— shared VM, so treat absolute numbers as indicative; "
        f"relative costs (predict vs ensemble vs overlay) are the "
        f"robust part.")
    add(f"- Python {platform.python_version()}, "
        f"OpenCV {cv2.__version__}, NumPy {np.__version__}, CPU-only "
        f"inference (ONNX via OpenCV DNN).")
    add("")
    add("## Cold start")
    add("")
    add(f"- Import pipeline modules (core/predict/multi_rider/evidence/"
        f"tracking/events), fresh interpreter: median "
        f"{pipe['median']:.2f} s (min {pipe['min']:.2f} s, "
        f"max {pipe['max']:.2f} s, n={pipe['n']}).")
    add(f"- Import `live_camera` (pulls av + streamlit-webrtc): "
        f"{live_imp_txt}.")
    add(f"- In-process import of predict + multi_rider: "
        f"{ms(import_s)} (models load lazily on first use).")
    add(f"- First `predict()` call (loads MobileNetV2 features + SVM "
        f"head): {first_predict:.2f} s -> {label} {conf:.1f}%.")
    add(f"- First `check_multi()` call (loads YOLO11n + YOLO11s-fp16 "
        f"+ YuNet): {first_multi:.2f} s, "
        f"{len(riders_mixed)} riders on multi_mixed.jpg.")
    add("")
    add("## Warm latency")
    add("")
    add("| Operation | Median | Mean | p95 | n |")
    add("|---|---|---|---|---|")
    add(f"| `predict` sample_helmet.jpg {helmet.shape[1]}x"
        f"{helmet.shape[0]} | {ms(pred_helmet['median'])} | "
        f"{ms(pred_helmet['mean'])} | {ms(pred_helmet['p95'])} | "
        f"{pred_helmet['n']} |")
    add(f"| `predict` sample_no_helmet.jpg {no_helmet.shape[1]}x"
        f"{no_helmet.shape[0]} | {ms(pred_no['median'])} | "
        f"{ms(pred_no['mean'])} | {ms(pred_no['p95'])} | "
        f"{pred_no['n']} |")
    add(f"| `check_multi` photo ensemble, multi_mixed.jpg "
        f"({len(riders_mixed)} riders) | {ms(multi_mixed_t['median'])} "
        f"| {ms(multi_mixed_t['mean'])} | {ms(multi_mixed_t['p95'])} "
        f"| {multi_mixed_t['n']} |")
    add(f"| `check_multi` photo ensemble, multi_riders.jpg "
        f"({len(riders_all)} riders) | "
        f"{ms(multi_riders_t['median'])} | "
        f"{ms(multi_riders_t['mean'])} | {ms(multi_riders_t['p95'])} "
        f"| {multi_riders_t['n']} |")
    add(f"| `check_multi` live profile (YOLO11n@640, no annotate), "
        f"multi_mixed.jpg | {ms(live_t['median'])} | "
        f"{ms(live_t['mean'])} | {ms(live_t['p95'])} | "
        f"{live_t['n']} |")
    add("")
    add(f"Live-profile throughput equivalent: "
        f"~{1.0 / live_t['median']:.1f} inference passes/s on this "
        f"machine (the live UI additionally skips frames and adapts "
        f"input size, so displayed video stays smoother than the "
        f"inference rate). Photo mode deliberately trades speed for "
        f"recall (two YOLO passes + YuNet + per-rider classify).")
    add("")
    add("## Per-frame overlay + tracking")
    add("")
    add(f"- `draw_live_overlay`: {overlay_txt}.")
    add(f"- `IoUTracker.update` (4 detections): median "
        f"{trk['median'] * 1000:.2f} ms (p95 {trk['p95'] * 1000:.2f} "
        f"ms, n={trk['n']}) — negligible next to inference.")
    add("")
    add("## Memory (this benchmark process)")
    add("")
    add(f"- RSS at start (cv2/numpy imported): {rss_start:.0f} MiB")
    add(f"- RSS after first predict (classifier loaded): "
        f"{rss_after_predict:.0f} MiB")
    add(f"- RSS after first check_multi (all detectors loaded): "
        f"{rss_after_multi:.0f} MiB")
    add(f"- Peak RSS (ru_maxrss) at end: {peak_rss_mb():.0f} MiB")
    add("")
    add("## Model files")
    add("")
    add("| File | Size | Loaded at runtime |")
    add("|---|---|---|")
    for rel, size, used in model_rows:
        add(f"| `{rel}` | {size / 1048576:.2f} MiB | "
            f"{'yes' if used else 'no (spare / training artefact)'} |")
    add(f"| **Total on disk** | **{total_bytes / 1048576:.1f} MiB** | "
        f"runtime-required subset: {required_bytes / 1048576:.1f} MiB |")
    add("")
    add("Reproduce: `./venv/bin/python benchmark.py` "
        "(rewrites this file).")
    add("")

    text = "\n".join(lines)
    out_path = os.path.join(BASE, "PERFORMANCE.md")
    with open(out_path, "w") as fh:
        fh.write(text)
    print(text)
    print(f"[written to {out_path}]")


if __name__ == "__main__":
    main()
