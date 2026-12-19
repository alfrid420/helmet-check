"""Motorcycle association + precision-first No Helmet state.

A person/head is violation-eligible only when it overlaps an
expanded motorcycle (COCO class 3) box. Unassociated people are
Needs Review/not_on_motorcycle, never violations. The No Helmet
state needs >=85% confidence; Helmet >=65% (core.py).
"""
import os

import cv2
import pytest

from core import (HELMET_MIN_CONF, NO_HELMET_MIN_CONF, classify_state)
from multi_rider import (_rider_state, associate_motorcycle,
                         check_multi, expand_motorcycle, summarise)
from predict import predict_state

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def load_sample(name):
    img = cv2.imread(os.path.join(ROOT, "samples", name))
    assert img is not None, name
    return img


# --- precision-first thresholds -------------------------------------

def test_no_helmet_bar_is_higher_than_helmet_bar():
    assert NO_HELMET_MIN_CONF == 85.0
    assert HELMET_MIN_CONF == 65.0
    assert classify_state("No Helmet", 84.9) == "Needs Review"
    assert classify_state("No Helmet", 85.0) == "No Helmet"
    assert classify_state("No Helmet", 70.0) == "Needs Review"
    assert classify_state("Helmet", 65.0) == "Helmet"
    assert classify_state("Helmet", 64.9) == "Needs Review"


def test_explicit_threshold_still_overrides_both():
    assert classify_state("No Helmet", 70.0, threshold=65.0) == \
        "No Helmet"


# --- association geometry (pure, no models) --------------------------

MOTO = [200, 300, 200, 120, 0.9]  # x, y, w, h, score


def test_rider_above_motorcycle_associates():
    # Person sitting above the bike box, torso overlapping the
    # upward expansion.
    person = [260, 140, 90, 220]
    on, overlap, moto = associate_motorcycle(person, [MOTO])
    assert on and overlap >= 0.05 and moto is MOTO


def test_head_only_above_motorcycle_associates():
    head = [295, 150, 60, 60]
    on, _, _ = associate_motorcycle(head, [MOTO])
    assert on


def test_pedestrian_far_from_motorcycle_does_not_associate():
    pedestrian = [700, 140, 90, 320]
    on, overlap, moto = associate_motorcycle(pedestrian, [MOTO])
    assert not on and moto is None and overlap < 0.05


def test_weak_motorcycle_needs_near_containment():
    weak = [200, 300, 200, 120, 0.08]
    # Rider almost fully inside the expanded weak box: associates.
    assert associate_motorcycle([260, 180, 90, 200], [weak])[0]
    # Same weak box, person only grazing its expansion: does not.
    grazer = [430, 140, 90, 220]
    assert not associate_motorcycle(grazer, [weak])[0]
    # A strong motorcycle associates with that same grazer.
    assert associate_motorcycle(grazer, [MOTO])[0]


def test_no_motorcycle_detected_means_unassociated():
    on, overlap, moto = associate_motorcycle([260, 140, 90, 220], [])
    assert not on and overlap == 0.0 and moto is None


def test_two_riders_share_one_motorcycle():
    rider_a = [240, 140, 90, 220]
    rider_b = [320, 150, 85, 210]
    assert associate_motorcycle(rider_a, [MOTO])[0]
    assert associate_motorcycle(rider_b, [MOTO])[0]


def test_expansion_is_mainly_upward():
    x, y, w, h = expand_motorcycle(MOTO)
    assert y < MOTO[1] - 0.5 * MOTO[3]      # reaches the rider
    assert x < MOTO[0] and x + w > MOTO[0] + MOTO[2]


# --- state layer ------------------------------------------------------

def test_unassociated_never_violation_even_at_99():
    rider = {"on_motorcycle": False}
    assert _rider_state(rider, "No Helmet", 99.9) == (
        "Needs Review", "not_on_motorcycle")
    assert _rider_state(rider, "Helmet", 99.9) == (
        "Needs Review", "not_on_motorcycle")


def test_associated_low_confidence_no_helmet_is_review():
    rider = {"on_motorcycle": True}
    assert _rider_state(rider, "No Helmet", 80.0) == (
        "Needs Review", "low_confidence")
    assert _rider_state(rider, "No Helmet", 85.0) == (
        "No Helmet", None)
    assert _rider_state(rider, "Helmet", 65.0) == ("Helmet", None)


def test_summarise_unassociated_counts_as_review():
    riders = [
        {"label": "No Helmet", "confidence": 99.0,
         "state": "Needs Review", "reason": "not_on_motorcycle",
         "on_motorcycle": False},
        {"label": "No Helmet", "confidence": 99.0,
         "on_motorcycle": False},  # no state: still not a violation
        {"label": "No Helmet", "confidence": 99.0,
         "state": "No Helmet", "on_motorcycle": True},
    ]
    assert summarise(riders) == (3, 0, 1, 2)


# --- end-to-end on bundled samples ------------------------------------

def test_heads_without_motorcycle_are_needs_review(multi_img):
    # multi_mixed.jpg is two head crops with no motorcycle in
    # frame: raw labels are one of each, but neither may become
    # a verdict in road/photo mode.
    riders, _ = check_multi(multi_img)
    assert len(riders) >= 2
    assert {r["label"] for r in riders} == {"Helmet", "No Helmet"}
    for r in riders:
        assert r["on_motorcycle"] is False
        assert r["state"] == "Needs Review"
        assert r["reason"] == "not_on_motorcycle"
    total, helmet, danger, review = summarise(riders)
    assert danger == 0 and helmet == 0 and review == total


def test_riders_on_motorcycles_can_be_decided():
    riders, _ = check_multi(load_sample("multi_riders.jpg"))
    assert riders
    assert any(r["on_motorcycle"] for r in riders)
    assert any(r["state"] == "Helmet" for r in riders)
    for r in riders:
        if r["state"] == "No Helmet":
            assert r["on_motorcycle"]
            assert r["confidence"] >= NO_HELMET_MIN_CONF


def test_live_unassociated_votes_unsure(multi_img):
    riders, _ = check_multi(multi_img, live=True, annotate=False)
    assert riders
    for r in riders:
        assert r["state"] == "Needs Review"
        assert r["reason"] == "not_on_motorcycle"
        assert r["unsure"] is True


def test_closeup_mode_preserved(no_helmet_img):
    # User-declared single head crop: no motorcycle required,
    # only the shared precision-first threshold applies.
    state, conf = predict_state(no_helmet_img)
    assert state == "No Helmet"
    assert conf >= NO_HELMET_MIN_CONF
