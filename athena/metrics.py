import numpy as np
from numpy.typing import NDArray

from athena.align import interpolate

Array = NDArray[np.float64]


def zone_intervals(t: Array, inside: NDArray[np.bool_]) -> Array:
    """[start, end] times of each run of inside samples along time-ordered `t`."""
    edges = np.diff(np.r_[0, inside.astype(np.int8), 0])
    return np.c_[t[edges[:-1] == 1], t[edges[1:] == -1]]


def zone_notices(
    t: Array,
    track_id: NDArray[np.int64],
    position: Array,
    radius: float,
    margin: float,
    dwell: float,
    min_height: float,
) -> Array:
    """[time, track] notices when the zone turns from clear to occupied (ADR-043).

    Positions are time-ordered and relative to the rig. The track is the one that occupied it first.
    """
    spans: list[Array] = []
    for track in np.unique(track_id):
        mask = track_id == track
        times, (x, y, z) = t[mask], position[mask].T
        r = np.hypot(x, y)
        enter = (r < radius) & (z >= min_height)
        leave = (r > radius + margin) | (z < min_height)
        # Hysteresis: between the thresholds a track keeps the verdict of its last decisive sample.
        last = np.maximum.accumulate(np.where(enter | leave, np.arange(len(r)), -1))
        inside = (last >= 0) & enter[np.maximum(last, 0)]
        intervals = zone_intervals(times, inside)
        dwelt = intervals[intervals[:, 1] - intervals[:, 0] >= dwell]
        spans.append(
            np.c_[dwelt[:, 0] + dwell, dwelt[:, 1], np.full(len(dwelt), track)]
        )
    stacked = np.concatenate(spans) if spans else np.empty((0, 3))
    stacked = stacked[np.argsort(stacked[:, 0], kind="stable")]
    # A span that starts while an earlier one is still open belongs to the same incursion.
    occupied_until = np.r_[-np.inf, np.maximum.accumulate(stacked[:-1, 1])]
    return stacked[stacked[:, 0] > occupied_until][:, [0, 2]]


def audit_alerts(
    window: tuple[float, float], presence: Array, alerts: Array
) -> dict[str, int | float | None]:
    starts, ends = presence.T
    # searchsorted assigns an alert at the end of an episode to the following interval.
    following = np.searchsorted(ends, alerts, side="right")
    in_range = following < len(starts)
    candidates, candidate_episodes = alerts[in_range], following[in_range]
    present = candidates >= starts[candidate_episodes]
    matched_alerts, matched_episodes = candidates[present], candidate_episodes[present]
    episodes, first = np.unique(matched_episodes, return_index=True)
    delays = matched_alerts[first] - starts[episodes]
    negative_hours = (
        float((np.r_[starts, window[1]] - np.r_[window[0], ends]).sum()) / 3600
    )
    false_alerts = len(alerts) - len(matched_alerts)
    return {
        "presence_episodes": len(presence),
        "alerted_episodes": len(episodes),
        "missed_episodes": len(presence) - len(episodes),
        "episode_recall": len(episodes) / len(presence) if len(presence) else None,
        "repeat_alerts": len(matched_alerts) - len(episodes),
        "false_alerts": false_alerts,
        "reviewed_negative_hours": negative_hours,
        "false_alerts_per_negative_hour": false_alerts / negative_hours
        if negative_hours
        else None,
        "median_first_alert_delay_s": float(np.median(delays)) if len(delays) else None,
        "max_first_alert_delay_s": float(delays.max()) if len(delays) else None,
    }


def evaluate(
    t: Array,
    track_id: NDArray[np.int64],
    x: Array,
    P: Array,
    scan_t: Array,
    gt_t: Array,
    gt_p: Array,
    eval_start: float,
    d_cov: float,
    d_match: float,
) -> dict[str, float]:
    """TRD §8 metrics for time-ordered estimates already in `W` on GT's clock."""
    error = x[:, :3] - interpolate(gt_t, gt_p, t)
    distance: Array = np.linalg.norm(error, axis=1)
    by_time = np.lexsort((distance, t))
    nearest = by_time[np.diff(t[by_time], prepend=-np.inf) != 0]
    matched = nearest[distance[nearest] < d_match]
    evaluated = matched[t[matched] >= eval_start]
    if not len(evaluated):
        raise ValueError("No estimate matches GT in the eval split")

    in_eval = t >= eval_start
    eval_tracks = np.unique(track_id[in_eval])
    true_tracks = np.unique(track_id[in_eval & (distance < d_match)])
    eval_scans = np.unique(scan_t[(scan_t >= eval_start) & (scan_t <= gt_t[-1])])
    covered = np.isin(eval_scans, t[in_eval & (distance < d_cov)])
    covariance = P[evaluated, :3, :3]
    whitened = np.linalg.solve(covariance, error[evaluated][..., None])[..., 0]
    nees: Array = np.einsum("ki,ki->k", error[evaluated], whitened)
    return {
        "rmse_m": float(np.sqrt(np.mean(distance[evaluated] ** 2))),
        "coverage": float(covered.mean()),
        "id_switches": float(np.count_nonzero(np.diff(track_id[evaluated]))),
        "false_tracks_per_min": float(
            len(np.setdiff1d(eval_tracks, true_tracks)) / ((gt_t[-1] - eval_start) / 60)
        ),
        "time_to_confirm_s": float(t[matched[0]] - gt_t[0]),
        "nees": float(np.mean(nees)),
    }
