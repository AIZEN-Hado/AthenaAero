import json
from typing import cast

import numpy as np
from numpy.typing import ArrayLike, NDArray

Seconds = NDArray[np.float64]


def _seconds(values: ArrayLike, field: str) -> Seconds:
    try:
        numbers = np.asarray(values)
    except ValueError as error:
        raise ValueError(f"{field} must contain finite numeric seconds") from error
    if numbers.dtype.kind not in "fiu" or not np.isfinite(numbers).all():
        raise ValueError(f"{field} must contain finite numeric seconds")
    return numbers.astype(np.float64)


def parse_review(text: str) -> tuple[tuple[float, float], Seconds, Seconds]:
    document = json.loads(text)
    if not isinstance(document, dict) or document.keys() != {
        "review_window_s",
        "presence_intervals_s",
        "alert_times_s",
    }:
        raise ValueError(
            "Review requires review_window_s, presence_intervals_s and alert_times_s"
        )
    fields = cast(dict[str, ArrayLike], document)
    window = _seconds(fields["review_window_s"], "review_window_s")
    if window.shape != (2,):
        raise ValueError("review_window_s must contain a start and an end")
    start, end = float(window[0]), float(window[1])
    if not 0 < end - start < float("inf"):
        raise ValueError("review_window_s must have a finite positive duration")

    presence = _seconds(fields["presence_intervals_s"], "presence_intervals_s")
    if presence.shape == (0,):
        presence = presence.reshape(0, 2)
    if presence.ndim != 2 or presence.shape[1] != 2:
        raise ValueError("Each presence interval requires a start and an end")
    starts, ends = presence.T
    if (
        (starts < start).any()
        or (ends > end).any()
        or (ends <= starts).any()
        or (starts[1:] < ends[:-1]).any()
    ):
        raise ValueError(
            "Presence intervals must be ordered, disjoint and inside the review window"
        )

    alerts = _seconds(fields["alert_times_s"], "alert_times_s")
    if (
        alerts.ndim != 1
        or (alerts[1:] < alerts[:-1]).any()
        or (alerts < start).any()
        or (alerts >= end).any()
    ):
        raise ValueError(
            "Alert times must be ordered and inside the half-open review window"
        )
    return (start, end), presence, alerts
