"""tracking.IoUTracker: ID persistence across frames + event dedupe."""
from tracking import IoUTracker, iou


def rider(box, state="No Helmet", conf=95.0):
    return {"box": list(box), "state": state, "confidence": conf,
            "label": state}


def test_iou_basics():
    assert iou([0, 0, 10, 10], [0, 0, 10, 10]) > 0.999
    assert iou([0, 0, 10, 10], [100, 100, 10, 10]) == 0.0
    assert 0.0 < iou([0, 0, 10, 10], [5, 0, 10, 10]) < 1.0


def test_track_id_persists_for_moving_rider():
    tracker = IoUTracker()
    ids = []
    for i in range(5):  # same rider drifting right a few px/frame
        tracks = tracker.update(
            [rider([100 + i * 6, 100, 80, 80])], timestamp=1000.0 + i)
        assert len(tracks) == 1
        ids.append(tracks[0]["track_id"])
    assert len(set(ids)) == 1, f"ID changed mid-track: {ids}"
    assert tracks[0]["hits"] == 5
    assert tracks[0]["state"] == "No Helmet"


def test_distinct_riders_get_distinct_ids():
    tracker = IoUTracker()
    tracks = tracker.update(
        [rider([50, 50, 80, 80], "Helmet"),
         rider([400, 50, 80, 80], "No Helmet")], timestamp=1000.0)
    assert len(tracks) == 2
    assert tracks[0]["track_id"] != tracks[1]["track_id"]


def test_violation_event_emitted_once_per_track():
    tracker = IoUTracker()
    for i in range(6):  # confirmed no-helmet, seen again and again
        tracker.update([rider([100 + i * 4, 100, 80, 80])],
                       timestamp=1000.0 + i)
    assert len(tracker.events) == 1, tracker.events
    assert tracker.events[0]["state"] == "No Helmet"


def test_uncertain_rider_never_events():
    tracker = IoUTracker()
    for i in range(4):
        tracks = tracker.update(
            [rider([100, 100, 80, 80], "Needs Review", 52.0)],
            timestamp=1000.0 + i)
    assert tracks[0]["state"] == "Needs Review"
    assert tracker.events == []


def test_track_expires_after_misses():
    tracker = IoUTracker(max_misses=2)
    tracker.update([rider([100, 100, 80, 80])], timestamp=1000.0)
    for i in range(1, 6):
        tracks = tracker.update([], timestamp=1000.0 + i)
    assert tracks == []
    assert tracker.tracks == []
