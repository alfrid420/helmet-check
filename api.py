"""HelmetCheck lightweight FastAPI service (Phase 6, demo-only).

Run locally:
    pip install -r requirements-api.txt
    uvicorn api:app --host 127.0.0.1 --port 8000

Endpoints:
    GET  /health   -- liveness + whether the model files are present
    POST /predict  -- multipart image upload -> per-rider verdicts

    curl -F "file=@samples/multi_riders.jpg" localhost:8000/predict
    curl -F "file=@samples/helmet_1.jpg" \
        "localhost:8000/predict?mode=closeup"

``mode=auto`` (default) runs multi-rider detection and returns an
empty ``riders`` list when no rider is found -- it deliberately does
NOT fall back to classifying the whole photo, because one confident
whole-image verdict on a group photo can be confidently wrong.
``mode=closeup`` is the explicit opt-in for a single head crop that
fills the frame; it classifies the whole image as one rider.

SECURITY: there is NO authentication, rate limiting, or database.
This is a local / hackathon-demo service only. Do not expose it to
the public internet as-is. Auth, Postgres event storage, and rate
limiting are deferred (see ARCHITECTURE.md, "Future work").

The Streamlit app (app.py) remains the primary demo; this API is a
thin HTTP wrapper over the same predict.py / multi_rider.py models.
If core.py is present (shared classify_state / validate_image_bytes /
MODEL_VERSION), it is used; otherwise equivalent local fallbacks
apply, so the API works either way.
"""
import inspect
import os
import time
from typing import Optional

import cv2
import numpy as np
from fastapi import FastAPI, File, Query, Request, UploadFile
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.concurrency import run_in_threadpool
from starlette.exceptions import HTTPException as StarletteHTTPException

BASE = os.path.dirname(os.path.abspath(__file__))

MAX_UPLOAD_BYTES = 10 * 1024 * 1024  # 10 MB hard limit
MAX_IMAGE_PIXELS = 40_000_000        # decompression-bomb guard
MAX_IMAGE_DIMENSION = 8000
MIN_IMAGE_DIMENSION = 16
# Below these calibrated confidences a rider is "Needs Review",
# never counted as a violation (same precision-first bars as
# core.classify_state: Helmet 65%, No Helmet 85%).
UNCERTAIN_BELOW = 65.0
NO_HELMET_MIN_CONF = 85.0

MODEL_FILES = {
    "mobilenetv2_features": "model/mobilenetv2_features.onnx",
    "svm_head": "model/head.npz",
    "yolo11n": "model/yolo11n.onnx",
    "yolo11s_fp16": "model/yolo11s_fp16.onnx",
    "yunet_face": "model/face_detection_yunet_2023mar.onnx",
}

# ------------------------------------------------------------------
# Optional shared core (added in parallel); fall back gracefully.
# ------------------------------------------------------------------
try:  # pragma: no cover - depends on sibling module presence
    from core import MODEL_VERSION as _CORE_MODEL_VERSION
    from core import classify_state as _core_classify_state
    from core import validate_image_bytes as _core_validate_image_bytes
except Exception:  # core.py absent or partial: use local fallbacks
    _CORE_MODEL_VERSION = None
    _core_classify_state = None
    _core_validate_image_bytes = None

MODEL_VERSION = _CORE_MODEL_VERSION or "mobilenetv2-svm-v2+yolo11-yunet-v3"

app = FastAPI(
    title="HelmetCheck API",
    version="0.1.0",
    description=(
        "Demo-only helmet detection API. No auth -- do not expose "
        "publicly. POST /predict returns per-rider Helmet / "
        "No Helmet / Needs Review states with calibrated confidence."
    ),
)

# CORS is off by default. For a local web demo, set e.g.
# HELMETCHECK_CORS_ORIGINS=http://localhost:3000 (comma-separated).
_cors_origins = [
    o.strip() for o in os.environ.get("HELMETCHECK_CORS_ORIGINS", "").split(",")
    if o.strip()
]
if _cors_origins:
    from fastapi.middleware.cors import CORSMiddleware

    app.add_middleware(
        CORSMiddleware,
        allow_origins=_cors_origins,
        allow_methods=["GET", "POST"],
        allow_headers=["*"],
    )


# ------------------------------------------------------------------
# Structured errors: {"error": {"code": ..., "message": ...}}
# ------------------------------------------------------------------
class ApiError(Exception):
    def __init__(self, status_code: int, code: str, message: str):
        super().__init__(message)
        self.status_code = status_code
        self.code = code
        self.message = message


def _error_response(status_code: int, code: str, message: str) -> JSONResponse:
    return JSONResponse(
        status_code=status_code,
        content={"error": {"code": code, "message": message},
                 "model_version": MODEL_VERSION},
    )


@app.exception_handler(ApiError)
async def _api_error_handler(_request: Request, exc: ApiError):
    return _error_response(exc.status_code, exc.code, exc.message)


@app.exception_handler(RequestValidationError)
async def _validation_handler(_request: Request, exc: RequestValidationError):
    first = exc.errors()[0] if exc.errors() else {}
    detail = first.get("msg", "invalid request")
    return _error_response(422, "validation_error", str(detail))


@app.exception_handler(StarletteHTTPException)
async def _http_error_handler(_request: Request, exc: StarletteHTTPException):
    return _error_response(exc.status_code, "http_error", str(exc.detail))


@app.exception_handler(Exception)
async def _unhandled_handler(_request: Request, _exc: Exception):
    # Never leak stack traces / internals to the client.
    return _error_response(500, "internal_error",
                           "unexpected server error during prediction")


# ------------------------------------------------------------------
# State classification (core.classify_state if present, else local)
# ------------------------------------------------------------------
def _normalise_state(value) -> Optional[str]:
    text = str(getattr(value, "value", value)).strip().lower()
    text = text.replace("_", " ").replace("-", " ")
    if any(k in text for k in ("review", "uncertain", "unsure", "unknown")):
        return "Needs Review"
    if "no helmet" in text or text in ("no", "violation", "without helmet"):
        return "No Helmet"
    if "helmet" in text:
        return "Helmet"
    return None


def classify_state(label: str, confidence: float) -> str:
    """Helmet / No Helmet, or Needs Review below the confidence band."""
    if _core_classify_state is not None:
        try:
            params = inspect.signature(_core_classify_state).parameters
            names = [n for n in params
                     if params[n].kind not in (inspect.Parameter.VAR_POSITIONAL,
                                               inspect.Parameter.VAR_KEYWORD)]
            kwargs = {}
            for name in names:
                if name in ("label", "predicted_label", "prediction"):
                    kwargs[name] = label
                elif name in ("confidence", "conf", "confidence_percent",
                              "score"):
                    kwargs[name] = confidence
            if kwargs and len(kwargs) == len(names):
                state = _normalise_state(_core_classify_state(**kwargs))
            elif len(names) >= 2:
                state = _normalise_state(_core_classify_state(label, confidence))
            else:
                state = None
            if state:
                return state
        except Exception:
            pass  # fall through to the local rule
    bar = NO_HELMET_MIN_CONF if label == "No Helmet" else UNCERTAIN_BELOW
    if confidence < bar:
        return "Needs Review"
    return "Helmet" if label == "Helmet" else "No Helmet"


# ------------------------------------------------------------------
# Upload validation / decoding
# ------------------------------------------------------------------
def _validate_with_core(data: bytes, filename: Optional[str] = None):
    """Run core.validate_image_bytes if present.

    Returns a decoded ndarray if the validator returns one, else
    None (meaning: validated, decode it ourselves). Raises ApiError
    on rejection. Unknown return shapes are treated as "passed"
    only when truthy/None; our own decode checks still run after.
    """
    if _core_validate_image_bytes is None:
        return None
    try:
        try:
            result = (_core_validate_image_bytes(data, filename)
                      if filename else _core_validate_image_bytes(data))
        except TypeError:
            try:
                result = _core_validate_image_bytes(data)
            except TypeError:
                result = _core_validate_image_bytes(
                    data, max_bytes=MAX_UPLOAD_BYTES)
    except ApiError:
        raise
    except Exception as exc:  # validator rejected the upload
        raise ApiError(400, "invalid_image",
                       str(exc) or "image failed validation") from exc
    if isinstance(result, np.ndarray):
        return result
    if isinstance(result, (bytes, bytearray)):
        return _decode(bytes(result))
    if isinstance(result, tuple) and result:
        ok = result[0]
        if isinstance(ok, np.ndarray):
            return ok
        if ok is False:
            msg = str(result[1]) if len(result) > 1 else "invalid image"
            raise ApiError(400, "invalid_image", msg)
        if len(result) > 1 and isinstance(result[1], np.ndarray):
            return result[1]
    if result is False:
        raise ApiError(400, "invalid_image", "image failed validation")
    if isinstance(result, dict) and result.get("valid") is False:
        raise ApiError(400, "invalid_image",
                       str(result.get("error") or "invalid image"))
    return None


def _decode(data: bytes) -> np.ndarray:
    img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise ApiError(415, "unsupported_media_type",
                       "could not decode upload as an image "
                       "(expected JPEG, PNG, WebP, or similar)")
    height, width = img.shape[:2]
    if min(width, height) < MIN_IMAGE_DIMENSION:
        raise ApiError(422, "image_too_small",
                       f"image is {width}x{height}; minimum dimension "
                       f"is {MIN_IMAGE_DIMENSION}px")
    if (max(width, height) > MAX_IMAGE_DIMENSION
            or width * height > MAX_IMAGE_PIXELS):
        raise ApiError(413, "image_too_large",
                       f"image is {width}x{height}; maximum is "
                       f"{MAX_IMAGE_DIMENSION}px per side / "
                       f"{MAX_IMAGE_PIXELS // 1_000_000} megapixels")
    return img


async def _read_upload(file: UploadFile) -> bytes:
    """Read the upload in chunks, enforcing the 10 MB limit early."""
    chunks, total = [], 0
    while True:
        chunk = await file.read(1024 * 1024)
        if not chunk:
            break
        total += len(chunk)
        if total > MAX_UPLOAD_BYTES:
            raise ApiError(413, "file_too_large",
                           f"upload exceeds the "
                           f"{MAX_UPLOAD_BYTES // (1024 * 1024)} MB limit")
        chunks.append(chunk)
    data = b"".join(chunks)
    if not data:
        raise ApiError(400, "empty_file", "uploaded file is empty")
    return data


# ------------------------------------------------------------------
# Inference (lazy imports so /health works even if models break)
# ------------------------------------------------------------------
def _predict_riders(img: np.ndarray, mode: str) -> list:
    try:
        if mode == "closeup":
            from predict import predict as predict_single

            height, width = img.shape[:2]
            label, confidence = predict_single(img)
            return [{
                "index": 1,
                "state": classify_state(label, confidence),
                "label": label,
                "confidence": round(float(confidence), 1),
                "box": [0, 0, int(width), int(height)],
                "source": "closeup",
                "detection_score": None,
            }]
        from multi_rider import check_multi

        riders, _annotated = check_multi(img, annotate=False)
    except ApiError:
        raise
    except Exception as exc:
        raise ApiError(503, "model_unavailable",
                       "detection model could not run; check that the "
                       "model files are present (see GET /health)") from exc

    out = []
    for i, rider in enumerate(riders, 1):
        label = rider["label"]
        confidence = float(rider["confidence"])
        x, y, w, h = (int(v) for v in rider["box"])
        det = rider.get("det_score")
        out.append({
            "index": i,
            # check_multi's state already applies motorcycle
            # association + thresholds; recomputing from the raw
            # label here would resurrect pedestrian "violations".
            "state": rider.get("state") or classify_state(
                label, confidence),
            "reason": rider.get("reason"),
            "on_motorcycle": rider.get("on_motorcycle"),
            "label": label,
            "confidence": round(confidence, 1),
            "box": [x, y, w, h],  # [x, y, width, height] in pixels
            "source": rider.get("source"),
            "detection_score": round(float(det), 3) if det is not None else None,
        })
    return out


# ------------------------------------------------------------------
# Routes
# ------------------------------------------------------------------
@app.get("/")
async def root():
    return {
        "service": "HelmetCheck API",
        "model_version": MODEL_VERSION,
        "auth": "none (demo-only; do not expose publicly)",
        "endpoints": {"health": "GET /health",
                      "predict": "POST /predict (multipart field: file)"},
        "docs": "/docs",
    }


@app.get("/health")
async def health():
    models = {
        name: os.path.isfile(os.path.join(BASE, rel))
        for name, rel in MODEL_FILES.items()
    }
    ok = all(models.values())
    body = {
        "status": "ok" if ok else "degraded",
        "model_version": MODEL_VERSION,
        "models": models,
        "missing_models": [n for n, present in models.items() if not present],
    }
    return JSONResponse(status_code=200 if ok else 503, content=body)


@app.post("/predict")
async def predict(
    file: UploadFile = File(...),
    mode: str = Query(
        "auto",
        pattern="^(auto|closeup)$",
        description="'auto' = multi-rider detection (empty list if no "
                    "rider found); 'closeup' = classify the whole "
                    "image as one head crop",
    ),
):
    started = time.perf_counter()
    data = await _read_upload(file)
    img = _validate_with_core(data, file.filename)
    if img is None:
        img = _decode(data)
    height, width = img.shape[:2]

    # CPU inference off the event loop; models are lock-guarded
    # internally (features.py / multi_rider.py threading locks).
    riders = await run_in_threadpool(_predict_riders, img, mode)

    summary = {
        "total": len(riders),
        "helmet": sum(r["state"] == "Helmet" for r in riders),
        "no_helmet": sum(r["state"] == "No Helmet" for r in riders),
        "needs_review": sum(r["state"] == "Needs Review" for r in riders),
    }
    body = {
        "model_version": MODEL_VERSION,
        "mode": mode,
        "image": {"width": int(width), "height": int(height)},
        "riders": riders,
        "summary": summary,
        "processing_ms": round((time.perf_counter() - started) * 1000, 1),
    }
    if mode == "auto" and not riders:
        body["warning"] = (
            "no rider detected; no whole-image verdict was made. "
            "Use a clearer/wider photo, or mode=closeup for a single "
            "head crop."
        )
    return body
