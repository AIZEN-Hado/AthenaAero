import numpy as np
from numpy.typing import NDArray

from athena.align import interpolate

Array = NDArray[np.float64]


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
