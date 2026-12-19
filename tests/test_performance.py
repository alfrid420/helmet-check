"""Performance smoke: warm single-image predict must stay snappy.

Full numbers live in PERFORMANCE.md (benchmark.py); this only
guards against a gross regression (e.g. reloading models per call).
"""
import time

from predict import predict


def test_predict_latency_under_2s(helmet_img):
    predict(helmet_img)  # warm: model load is not per-call cost
    start = time.perf_counter()
    label, _conf = predict(helmet_img)
    elapsed = time.perf_counter() - start
    assert label == "Helmet"
    assert elapsed < 2.0, f"warm predict took {elapsed:.2f}s"
