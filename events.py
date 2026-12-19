"""Evidence events: IDs, hashes, audit, exports (Phase 5).

Every flagged rider becomes an event with a unique ID, SHA-256 of
the original + annotated images, timestamp with timezone, camera/
checkpoint, model version, confidence and human-review status.
AI output is evidence for human review — never an auto-challan.
"""
import csv
import io
import json
import uuid
from datetime import datetime, timezone

from core import MODEL_VERSION, sha256_bytes


def _now_iso():
    return datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")


def make_event(source, state, confidence, location="", file="",
               original_jpeg=None, annotated_jpeg=None, track_id=None,
               timestamp=None):
    ts = timestamp or _now_iso()
    return {
        "event_id": f"HC-{uuid.uuid4().hex[:10].upper()}",
        "timestamp": ts,
        "timezone": datetime.now().astimezone().tzname(),
        "source": source, "camera_checkpoint": location or "Not specified",
        "file": file, "track_id": track_id,
        "state": state, "confidence_%": round(float(confidence), 1),
        "model_version": MODEL_VERSION,
        "review_status": "pending_human_review",
        "original_sha256": sha256_bytes(original_jpeg) if original_jpeg else None,
        "annotated_sha256": sha256_bytes(annotated_jpeg) if annotated_jpeg else None,
        "audit": [{"at": ts, "action": "created",
                   "by": "helmetcheck-ai",
                   "note": "AI evidence; verify before enforcement"}],
        # image payloads kept out of JSON/CSV exports
        "original_jpeg": original_jpeg,
        "annotated_jpeg": annotated_jpeg,
        # backwards-compatible keys for evidence.py / dashboard
        "verdict": state, "location": location or "Not specified",
        "image_jpeg": annotated_jpeg or original_jpeg,
    }


def set_review_status(event, status, by="operator", note=""):
    assert status in ("pending_human_review", "verified_violation",
                      "rejected_false_positive", "needs_clearer_evidence")
    event["review_status"] = status
    event["audit"].append({"at": _now_iso(), "action": status,
                           "by": by, "note": note})
    return event


def _public(event):
    return {k: v for k, v in event.items()
            if not k.endswith("_jpeg")}


def events_to_json(events):
    return json.dumps([_public(e) for e in events], indent=2)


def events_to_csv(events):
    rows = [_public(e) for e in events]
    if not rows:
        return "event_id,timestamp,state,confidence_%\n"
    fields = [k for k in rows[0] if k != "audit"]
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=fields, extrasaction="ignore")
    writer.writeheader()
    for row in rows:
        writer.writerow(row)
    return buf.getvalue()
