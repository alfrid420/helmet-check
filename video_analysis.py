"""Per-rider video analysis with tracking (Phase 1+3).

Old behaviour classified the WHOLE frame. Now every sampled frame
runs multi-rider detection, riders are tracked with persistent IDs
(tracking.IoUTracker), violation events are deduped per track, and
an annotated MP4 + timestamped event list are produced.
"""
import os
import tempfile

import cv2

from core import STATE_COLOURS_BGR, logger
from multi_rider import check_multi
from tracking import IoUTracker


def analyse_video(path, max_frames=60, sample_every_s=0.5):
    """Returns dict: events, tracks, annotated_path, stats.

    Caller owns annotated_path cleanup. Raises ValueError on an
    unreadable/empty video instead of silently returning nothing.
    """
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise ValueError("Could not open that video. Try MP4.")
    fps = cap.get(cv2.CAP_PROP_FPS) or 25
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if total <= 0:
        cap.release()
        raise ValueError("Video has no readable frames.")
    step = max(1, int(fps * sample_every_s))
    tracker = IoUTracker()
    fd, out_path = tempfile.mkstemp(suffix=".mp4", prefix="helmetcheck_")
    os.close(fd)
    writer = None
    frames_done, riders_seen = 0, {}
    try:
        idx = 0
        while frames_done < max_frames:
            cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
            ok, frame = cap.read()
            if not ok:
                break
            second = idx / fps
            try:
                riders, _ = check_multi(frame, annotate=False, profile="video")
            except Exception:
                logger.exception("video frame %s inference failed", idx)
                raise
            tracks = tracker.update(riders, timestamp=second)
            annotated = frame.copy()
            for t in tracks:
                riders_seen[t["track_id"]] = t
                x, y, w, h = t["box"]
                colour = STATE_COLOURS_BGR[t["state"]]
                cv2.rectangle(annotated, (x, y), (x + w, y + h), colour, 3)
                cv2.putText(annotated,
                            f"#{t['track_id']} {t['state']} "
                            f"{t['confidence']:.0f}%",
                            (x, max(24, y - 8)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, colour, 2,
                            cv2.LINE_AA)
            cv2.putText(annotated, f"t={second:.1f}s", (16, 36),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255),
                        2, cv2.LINE_AA)
            if writer is None:
                h, w = annotated.shape[:2]
                writer = cv2.VideoWriter(
                    out_path, cv2.VideoWriter_fourcc(*"mp4v"),
                    max(1.0, 1.0 / sample_every_s), (w, h))
            writer.write(annotated)
            frames_done += 1
            idx += step
            if idx >= total:
                break
    finally:
        cap.release()
        if writer is not None:
            writer.release()
    tracks = list(riders_seen.values())
    return {
        "events": tracker.events,
        "tracks": tracks,
        "annotated_path": out_path if frames_done else None,
        "stats": {
            "frames_checked": frames_done,
            "unique_riders": len(tracks),
            "helmet": sum(t["state"] == "Helmet" for t in tracks),
            "no_helmet": sum(t["state"] == "No Helmet" for t in tracks),
            "needs_review": sum(t["state"] == "Needs Review"
                                for t in tracks),
            "violation_events": len(tracker.events),
            "duration_s": round(total / fps, 1),
        },
    }
