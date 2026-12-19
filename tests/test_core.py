"""core.py: three-state classification, upload validation, privacy."""
import cv2
import numpy as np
import pytest

from core import (MAX_IMAGE_BYTES, MODEL_VERSION, blur_boxes,
                  classify_state, validate_image_bytes)
from predict import UNCERTAIN_BELOW


# --- classify_state: low confidence is Needs Review, never a verdict ---

def test_confident_labels_pass_through():
    assert classify_state("Helmet", 99.0) == "Helmet"
    assert classify_state("No Helmet", 99.0) == "No Helmet"


def test_low_confidence_is_needs_review():
    assert classify_state("Helmet", UNCERTAIN_BELOW - 1) == "Needs Review"
    assert classify_state("No Helmet", 50.0) == "Needs Review"
    assert classify_state("No Helmet", 0.0) == "Needs Review"


def test_threshold_boundary_is_decided():
    # UNCERTAIN_BELOW means *below* it is uncertain; at it, decided.
    assert classify_state("Helmet", UNCERTAIN_BELOW) == "Helmet"


def test_unknown_label_is_needs_review():
    assert classify_state("Banana", 99.0) == "Needs Review"
    assert classify_state(None, 99.0) == "Needs Review"
    assert classify_state("Helmet", None) == "Needs Review"


def test_model_version_present():
    assert isinstance(MODEL_VERSION, str) and MODEL_VERSION.strip()


# --- validate_image_bytes: empty / corrupted / oversized uploads ---

def _jpeg_bytes(img):
    ok, buf = cv2.imencode(".jpg", img)
    assert ok
    return buf.tobytes()


def test_valid_image_bytes_decode(helmet_img):
    img = validate_image_bytes(_jpeg_bytes(helmet_img))
    assert isinstance(img, np.ndarray)
    assert img.ndim == 3 and img.shape[2] == 3
    assert img.shape[:2] == helmet_img.shape[:2]


def test_empty_upload_rejected():
    with pytest.raises(ValueError):
        validate_image_bytes(b"")
    with pytest.raises(ValueError):
        validate_image_bytes(None)


def test_corrupted_upload_rejected():
    with pytest.raises(ValueError):
        validate_image_bytes(b"this is definitely not a jpeg" * 10)
    # Truncated real JPEG header must not slip through either.
    with pytest.raises(ValueError):
        validate_image_bytes(b"\xff\xd8\xff\xe0" + b"\x00" * 64)


def test_oversized_upload_rejected():
    assert 0 < MAX_IMAGE_BYTES <= 100 * 1024 * 1024
    with pytest.raises(ValueError):
        validate_image_bytes(b"\xff" * (MAX_IMAGE_BYTES + 1))


def test_tiny_image_rejected():
    tiny = np.zeros((8, 8, 3), np.uint8)
    with pytest.raises(ValueError):
        validate_image_bytes(_jpeg_bytes(tiny))


# --- privacy blur ---

def test_blur_boxes_blurs_region_only():
    rng = np.random.default_rng(7)
    img = rng.integers(0, 256, (200, 200, 3), dtype=np.uint8)
    out = blur_boxes(img, [[60, 60, 80, 80]])
    assert out.shape == img.shape
    # Inside the box: detail destroyed (variance collapses).
    assert out[70:130, 70:130].std() < img[70:130, 70:130].std() * 0.5
    # Far outside the box: untouched, and input not mutated.
    assert np.array_equal(out[:30, :30], img[:30, :30])
    assert not np.array_equal(out[70:130, 70:130], img[70:130, 70:130])


def test_blur_boxes_empty_and_out_of_bounds():
    img = np.full((100, 100, 3), 128, np.uint8)
    assert np.array_equal(blur_boxes(img, []), img)
    # Partially / fully out-of-frame boxes must not crash.
    out = blur_boxes(img, [[-50, -50, 80, 80], [500, 500, 40, 40]])
    assert out.shape == img.shape
