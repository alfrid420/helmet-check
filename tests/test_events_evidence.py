"""events.py exports + evidence.py PDF/card/score/enhancement."""
import csv
import hashlib
import io
import json

import cv2
import numpy as np
import pytest

import events
from evidence import (enhance_low_light, make_evidence_pdf,
                      make_share_card, safety_score)
from events import make_event, sha256_bytes


def _jpeg(img):
    ok, buf = cv2.imencode(".jpg", img)
    assert ok
    return buf.tobytes()


def _event(img=None):
    jpeg = _jpeg(img) if img is not None else b"fake-jpeg-bytes"
    return make_event("photo", "No Helmet", 97.25,
                      location="Gate 2", file="rider.jpg",
                      original_jpeg=jpeg, annotated_jpeg=jpeg,
                      track_id=3)


# --- events ---

def test_sha256_bytes_matches_hashlib():
    assert sha256_bytes(b"abc") == hashlib.sha256(b"abc").hexdigest()
    assert sha256_bytes(b"") == hashlib.sha256(b"").hexdigest()


def test_make_event_fields(no_helmet_img):
    ev = _event(no_helmet_img)
    assert ev["event_id"].startswith("HC-")
    assert ev["state"] == "No Helmet"
    assert ev["confidence_%"] == 97.2 or ev["confidence_%"] == 97.3
    assert ev["timestamp"] and ev["timezone"]
    assert ev["model_version"]
    assert ev["review_status"] == "pending_human_review"
    assert ev["original_sha256"] == sha256_bytes(_jpeg(no_helmet_img))
    assert ev["audit"] and ev["audit"][0]["action"] == "created"
    # Unique IDs per event.
    assert _event()["event_id"] != ev["event_id"]


def test_events_to_json_roundtrip(no_helmet_img):
    if not hasattr(events, "events_to_json"):
        pytest.skip("events_to_json not present")
    text = events.events_to_json([_event(no_helmet_img)])
    if isinstance(text, bytes):
        text = text.decode()
    rows = json.loads(text)
    assert len(rows) == 1
    assert rows[0]["state"] == "No Helmet"
    assert rows[0]["original_sha256"]
    # Raw image payloads must not leak into the export.
    assert "original_jpeg" not in rows[0]
    assert "annotated_jpeg" not in rows[0]
    assert "image_jpeg" not in rows[0]


def test_events_to_csv(no_helmet_img):
    if not hasattr(events, "events_to_csv"):
        pytest.skip("events_to_csv not present")
    text = events.events_to_csv([_event(no_helmet_img), _event()])
    if isinstance(text, bytes):
        text = text.decode()
    rows = list(csv.DictReader(io.StringIO(text)))
    assert len(rows) == 2
    assert rows[0]["state"] == "No Helmet"
    assert rows[0]["event_id"].startswith("HC-")
    assert "original_jpeg" not in rows[0]
    # Empty export still yields a header, not a crash.
    empty = events.events_to_csv([])
    assert "event_id" in (empty.decode()
                           if isinstance(empty, bytes) else empty)


def test_set_review_status_audits():
    if not hasattr(events, "set_review_status"):
        pytest.skip("set_review_status not present")
    ev = _event()
    events.set_review_status(ev, "verified_violation", by="officer")
    assert ev["review_status"] == "verified_violation"
    assert ev["audit"][-1]["action"] == "verified_violation"
    assert ev["audit"][-1]["by"] == "officer"


# --- safety score: uncertain is NOT a violation ---

def test_safety_score_uncertain_not_violation():
    history = [{"verdict": "Helmet"}, {"verdict": "Needs Review"}]
    stats = safety_score(history)
    assert stats["violations"] == 0
    assert stats["total"] == 2
    assert stats["compliance"] == 100.0  # decided riders only
    assert stats["score"] == 100


def test_safety_score_counts_real_violations():
    history = ([{"verdict": "Helmet"}] * 3
               + [{"verdict": "No Helmet"}]
               + [{"verdict": "Needs Review"}])
    stats = safety_score(history)
    assert stats["violations"] == 1
    assert stats["compliance"] == 75.0
    assert stats["score"] == 73  # 75 - 2 penalty points


def test_safety_score_empty():
    stats = safety_score([])
    assert stats["score"] is None
    assert stats["violations"] == 0
    assert stats["total"] == 0


# --- PDF / share card / low-light ---

def test_evidence_pdf_bytes(no_helmet_img):
    ev = _event(no_helmet_img)
    history = [{"verdict": "Helmet"}, {"verdict": "No Helmet"}]
    pdf = make_evidence_pdf([ev], history, location="Gate 2")
    assert isinstance(pdf, (bytes, bytearray))
    assert pdf[:4] == b"%PDF"
    assert len(pdf) > 1000


def test_share_card_png():
    card = make_share_card([{"verdict": "Helmet"},
                            {"verdict": "Needs Review"}],
                           location="Gate 2")
    assert card[:8] == b"\x89PNG\r\n\x1a\n"
    img = cv2.imdecode(np.frombuffer(card, np.uint8),
                       cv2.IMREAD_COLOR)
    assert img is not None and img.shape[:2] == (630, 1200)


def test_enhance_low_light_brightens_dark_image():
    dark = np.full((120, 160, 3), 25, np.uint8)
    dark[40:80, 60:100] = 45  # faint subject in the gloom
    out = enhance_low_light(dark)
    assert out.shape == dark.shape and out.dtype == np.uint8
    assert out.mean() > dark.mean()
