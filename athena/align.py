import numpy as np
from numpy.typing import NDArray
from scipy.optimize import minimize_scalar

Points = NDArray[np.float64]

# Sampling three correspondences at a time, 1000 draws find an all-inlier sample with near certainty above a 25% inlier rate.
_DRAWS = 1000


def wahba(source: Points, target: Points) -> Points:
    """Least-squares rotation with `target ≈ R source` (Wahba's problem)."""
    U, _, Vt = np.linalg.svd(target.T @ source)
    return U @ np.diag([1.0, 1.0, np.sign(np.linalg.det(U @ Vt))]) @ Vt


def umeyama(source: Points, target: Points) -> tuple[Points, Points]:
    """Least-squares `R, t` with `target ≈ R source + t`, without scale."""
    source_mean, target_mean = source.mean(0), target.mean(0)
    R = wahba(source - source_mean, target - target_mean)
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


def _angle(source: Points, target: Points, R: Points) -> Points:
    # atan2 stays accurate at small angles and ignores bearing length, unlike arccos of a dot product.
    rotated = source @ R.T
    cross = np.linalg.norm(np.cross(rotated, target), axis=1)
    return np.arctan2(cross, np.sum(rotated * target, axis=1))


def robust_rotation(
    source: Points,
    target: Points,
    frame: NDArray[np.int64],
    inlier_rad: float,
    seed: int = 0,
) -> tuple[Points, NDArray[np.int64]]:
    """Wahba rotation between unit bearings in RANSAC, with at most one inlier per frame."""
    rng = np.random.default_rng(seed)
    best = np.empty(0, dtype=np.int64)
    for _ in range(_DRAWS):
        sample = rng.choice(len(source), size=2, replace=False)
        if frame[sample[0]] == frame[sample[1]]:
            continue
        rotation = wahba(source[sample], target[sample])
        inliers = _frame_inliers(_angle(source, target, rotation), frame, inlier_rad)
        if len(inliers) > len(best):
            best = inliers
    if len(best) < 2:
        raise ValueError("Robust rotation found fewer than two inlier frames")
    rotation = wahba(source[best], target[best])
    inliers = _frame_inliers(_angle(source, target, rotation), frame, inlier_rad)
    return wahba(source[inliers], target[inliers]), inliers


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
