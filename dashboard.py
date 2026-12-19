"""Dashboard aggregates (Phase 4): filters, trends, distributions.

Pure functions over history rows {timestamp, source, location,
verdict/state, confidence_%} so they are unit-testable without
Streamlit. Needs Review is its own bucket everywhere.
"""
from collections import Counter, defaultdict


def _state(row):
    return row.get("state") or row.get("verdict") or "Needs Review"


def filter_history(history, source=None, location=None, state=None,
                   date_from=None, date_to=None):
    out = []
    for row in history:
        day = str(row.get("timestamp", ""))[:10]
        if source and row.get("source") != source:
            continue
        if location and row.get("location") != location:
            continue
        if state and _state(row) != state:
            continue
        if date_from and day < str(date_from):
            continue
        if date_to and day > str(date_to):
            continue
        out.append(row)
    return out


def counts(history):
    c = Counter(_state(r) for r in history)
    decided = c["Helmet"] + c["No Helmet"]
    return {"total": len(history), "helmet": c["Helmet"],
            "no_helmet": c["No Helmet"],
            "needs_review": c["Needs Review"],
            "compliance_%": round(c["Helmet"] / decided * 100, 1)
            if decided else None}


def compliance_by_hour(history):
    buckets = defaultdict(lambda: [0, 0])
    for row in history:
        hour = str(row.get("timestamp", ""))[11:13]
        if not hour.isdigit():
            continue
        if _state(row) == "Helmet":
            buckets[hour][0] += 1
        elif _state(row) == "No Helmet":
            buckets[hour][1] += 1
    return {h: round(v[0] / (v[0] + v[1]) * 100, 1)
            for h, v in sorted(buckets.items()) if sum(v)}


def violations_by_day(history):
    return dict(sorted(Counter(
        str(r.get("timestamp", ""))[:10] for r in history
        if _state(r) == "No Helmet").items()))


def checkpoint_comparison(history):
    per = defaultdict(list)
    for row in history:
        per[row.get("location") or "Not specified"].append(row)
    return {loc: counts(rows) for loc, rows in sorted(per.items())}


def confidence_histogram(history, bins=(0, 50, 65, 75, 85, 95, 100)):
    hist = {f"{bins[i]}-{bins[i+1]}%": 0 for i in range(len(bins) - 1)}
    for row in history:
        conf = float(row.get("confidence_%", 0))
        for i in range(len(bins) - 1):
            if bins[i] <= conf < bins[i + 1] or (
                    i == len(bins) - 2 and conf == bins[-1]):
                hist[f"{bins[i]}-{bins[i+1]}%"] += 1
                break
    return hist
