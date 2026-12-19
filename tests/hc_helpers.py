"""Small adapters so tests survive the summarise() 3->4 tuple change."""


def summarise_counts(riders):
    """Normalise multi_rider.summarise() to a dict.

    Old shape: (total, helmet, no_helmet)
    New shape: (total, helmet, no_helmet, needs_review)
    """
    from multi_rider import summarise

    out = summarise(riders)
    assert isinstance(out, tuple), f"summarise returned {type(out)}"
    if len(out) == 4:
        total, helmet, no_helmet, needs_review = out
    elif len(out) == 3:
        total, helmet, no_helmet = out
        needs_review = None
    else:  # pragma: no cover - guards against silent API drift
        raise AssertionError(f"summarise returned {len(out)} values: {out}")
    return {"total": total, "helmet": helmet,
            "no_helmet": no_helmet, "needs_review": needs_review}
