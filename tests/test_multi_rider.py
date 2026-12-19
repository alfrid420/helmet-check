"""Multi-rider detection + summarise() counting (3- or 4-tuple)."""
from hc_helpers import summarise_counts
from multi_rider import check_multi

STATES = {"Helmet", "No Helmet", "Needs Review"}


def test_multi_rider_sample(multi_img):
    riders, annotated = check_multi(multi_img)
    assert annotated.shape == multi_img.shape
    assert len(riders) >= 2, f"expected >=2 riders, got {riders}"
    for rider in riders:
        assert rider["label"] in ("Helmet", "No Helmet")
        assert 0.0 <= rider["confidence"] <= 100.0
        x, y, w, h = rider["box"]
        assert 0 <= x < multi_img.shape[1] and 0 <= y < multi_img.shape[0]
        assert w > 0 and h > 0
        if "state" in rider:
            assert rider["state"] in STATES
    counts = summarise_counts(riders)
    assert counts["total"] == len(riders)
    decided = counts["helmet"] + counts["no_helmet"]
    if counts["needs_review"] is not None:
        assert decided + counts["needs_review"] == counts["total"]
    else:
        assert decided == counts["total"]
    # multi_mixed.jpg is two head crops with no motorcycle in
    # frame: raw labels are one of each, but motorcycle
    # association makes both Needs Review -- never violations.
    assert {r["label"] for r in riders} == {"Helmet", "No Helmet"}
    assert counts["helmet"] == 0
    assert counts["no_helmet"] == 0
    assert counts["needs_review"] == counts["total"]
    assert all(r["reason"] == "not_on_motorcycle" for r in riders)


def test_summarise_counts_uncertain_as_review_not_violation():
    riders = [
        {"label": "Helmet", "confidence": 99.0, "state": "Helmet"},
        {"label": "No Helmet", "confidence": 99.0, "state": "No Helmet"},
        # Raw label says No Helmet but confidence is in the honest
        # uncertainty band: must not inflate the violation count.
        {"label": "No Helmet", "confidence": 50.0,
         "state": "Needs Review"},
    ]
    counts = summarise_counts(riders)
    assert counts["total"] == 3
    assert counts["helmet"] == 1
    if counts["needs_review"] is not None:
        assert counts["no_helmet"] == 1
        assert counts["needs_review"] == 1
    else:  # legacy 3-tuple: uncertain folded into no_helmet
        assert counts["no_helmet"] == 2


def test_summarise_empty():
    counts = summarise_counts([])
    assert counts["total"] == 0
    assert counts["helmet"] == 0
    assert counts["no_helmet"] == 0
