"""Multi-object rider tracking + deduped violation events (Phase 3).

Two-stage IoU association (ByteTrack-style): confident detections
match tracks first, then remaining tracks may match low-confidence
detections — this keeps IDs through brief occlusion without a
heavy dependency. Each track gets a temporary unique ID; a
violation event is emitted ONCE per track, only after the
no-helmet label is confirmed across multiple observations.
"""
import time
from collections import deque


def iou(a, b):
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2 = min(a[0] + a[2], b[0] + b[2])
    y2 = min(a[1] + a[3], b[1] + b[3])
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    return inter / (a[2] * a[3] + b[2] * b[3] - inter + 1e-9)


class IoUTracker:
    def __init__(self, confirm_votes=2, max_misses=3, iou_gate=0.2):
        self.tracks = []
        self._next_id = 1
        self.confirm_votes = confirm_votes
        self.max_misses = max_misses
        self.iou_gate = iou_gate
        self.events = []          # deduped violation events
        self._evented = set()     # track ids already evented

    def update(self, riders, timestamp=None):
        """Feed one frame's riders (dicts with box/state/confidence).

        Returns active tracks: [{track_id, box, state, confidence,
        hits, first_seen, last_seen}]. State is the confirmed state
        or 'Needs Review' until votes confirm Helmet/No Helmet.
        """
        now = time.time() if timestamp is None else timestamp
        # Stage 1: decided detections; stage 2: needs-review ones.
        ordered = sorted(riders,
                         key=lambda r: r.get("state") == "Needs Review")
        unmatched = list(range(len(ordered)))
        for track in self.tracks:
            best, best_iou = None, self.iou_gate
            for idx in unmatched:
                score = iou(track["box"], ordered[idx]["box"])
                if score >= best_iou:
                    best, best_iou = idx, score
            if best is not None:
                unmatched.remove(best)
                self._absorb(track, ordered[best], now)
            else:
                track["misses"] += 1
        for idx in unmatched:
            track = {"track_id": self._next_id,
                     "box": list(ordered[idx]["box"]),
                     "votes": deque(maxlen=5), "hits": 0, "misses": 0,
                     "state": "Needs Review", "confidence": 0.0,
                     "first_seen": now, "last_seen": now}
            self._next_id += 1
            self._absorb(track, ordered[idx], now)
            self.tracks.append(track)
        self.tracks = [t for t in self.tracks
                       if t["misses"] <= self.max_misses]
        return [self._public(t) for t in self.tracks if t["misses"] == 0]

    def _absorb(self, track, rider, now):
        alpha = 0.6
        track["box"] = [alpha * n + (1 - alpha) * o
                        for n, o in zip(rider["box"], track["box"])]
        track["hits"] += 1
        track["misses"] = 0
        track["last_seen"] = now
        state = rider.get("state", "Needs Review")
        track["votes"].append(state)
        for label in ("Helmet", "No Helmet"):
            if list(track["votes"]).count(label) >= self.confirm_votes:
                track["state"] = label
        if state == track["state"]:
            conf = float(rider.get("confidence", 0.0))
            track["confidence"] = (conf if not track["confidence"]
                                   else 0.5 * track["confidence"] + 0.5 * conf)
        # Deduped violation event: once per track, after confirmation.
        if (track["state"] == "No Helmet"
                and track["track_id"] not in self._evented):
            self._evented.add(track["track_id"])
            self.events.append({
                "track_id": track["track_id"], "state": "No Helmet",
                "confidence": min(99.9, round(track["confidence"], 1)),
                "first_seen": track["first_seen"],
                "confirmed_at": now,
                "box": [int(v) for v in track["box"]]})

    @staticmethod
    def _public(track):
        return {"track_id": track["track_id"],
                "box": [int(v) for v in track["box"]],
                "state": track["state"],
                "confidence": min(99.9, round(track["confidence"], 1)),
                "hits": track["hits"],
                "first_seen": track["first_seen"],
                "last_seen": track["last_seen"]}
