import numpy as np
from numpy.typing import NDArray
from scipy.optimize import minimize_scalar

Points = NDArray[np.float64]

# Sampling three correspondences at a time, 1000 draws find an all-inlier sample with near certainty above a 25% inlier rate.
_DRAWS = 1000


def umeyama(source: Points, target: Points) -> tuple[Points, Points]:
    """Least-squares `R, t` with `target ≈ R source + t`, without scale."""
    source_mean, target_mean = source.mean(0), target.mean(0)
    U, _, Vt = np.linalg.svd((target - target_mean).T @ (source - source_mean))
    reflection = np.diag([1.0, 1.0, np.sign(np.linalg.det(U @ Vt))])
    R = U @ reflection @ Vt
    return R, target_mean - R @ source_mean


def _residual(source: Points, target: Points, fit: tuple[Points, Points]) -> Points:
    R, t = fit
    return np.linalg.norm(source @ R.T + t - target, axis=1)


def _frame_inliers(
    residual: Points, frame: NDArray[np.int64], inlier_m: float
) -> NDArray[np.int64]:
    inside = np.flatnonzero(residual < inlier_m)
    best_first = inside[np.lexsort((residual[inside], frame[inside]))]
    return best_first[np.diff(frame[best_first], prepend=-1) != 0]


def robust_umeyama(
    source: Points,
    target: Points,
    frame: NDArray[np.int64],
    inlier_m: float,
    seed: int = 0,
) -> tuple[Points, Points, NDArray[np.int64]]:
    """Umeyama in RANSAC over candidate pairs, with at most one inlier per frame."""
    rng = np.random.default_rng(seed)
    best = np.empty(0, dtype=np.int64)
    for _ in range(_DRAWS):
        sample = rng.choice(len(source), size=3, replace=False)
        if len(np.unique(frame[sample])) < 3:
            continue
        fit = umeyama(source[sample], target[sample])
        inliers = _frame_inliers(_residual(source, target, fit), frame, inlier_m)
        if len(inliers) > len(best):
            best = inliers
    if len(best) < 3:
        raise ValueError("Robust Umeyama found fewer than three inlier frames")
    fit = umeyama(source[best], target[best])
    inliers = _frame_inliers(_residual(source, target, fit), frame, inlier_m)
    return *umeyama(source[inliers], target[inliers]), inliers


def interpolate(t: Points, p: Points, query: Points) -> Points:
    """Linear interpolation of the trajectory `p(t)` at `query` times."""
    return np.stack([np.interp(query, t, p[:, axis]) for axis in range(3)], axis=1)


def time_offset(
    source: Points, times: Points, gt_t: Points, gt_p: Points, bound_s: float
) -> float:
    """`δ` minimising the Umeyama residual against GT at `times + δ` (TRD §7)."""

    def rms(delta: float) -> float:
        target = interpolate(gt_t, gt_p, times + delta)
        residual = _residual(source, target, umeyama(source, target))
        return float(np.sqrt(np.mean(residual**2)))

    result = minimize_scalar(rms, bounds=(-bound_s, bound_s), method="bounded")
    return float(result.x)
