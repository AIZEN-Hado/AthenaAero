from collections.abc import Iterable
from typing import cast

import numpy as np
from numpy.typing import NDArray
from scipy import ndimage
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree


def static_voxels(
    calib_frames: Iterable[NDArray[np.float64]], voxel_m: float, static_frac: float
) -> NDArray[np.int64]:
    occupied = [
        np.unique(np.floor(points / voxel_m).astype(np.int64), axis=0)
        for points in calib_frames
    ]
    if not occupied:
        raise ValueError("Background fit requires at least one calibration frame")
    voxels, counts = np.unique(np.concatenate(occupied), axis=0, return_counts=True)
    return voxels[counts > static_frac * len(occupied)]


def foreground(
    points: NDArray[np.float64], static: NDArray[np.int64], voxel_m: float
) -> NDArray[np.float64]:
    voxels = np.floor(points / voxel_m).astype(np.int64)
    _, indexes = np.unique(
        np.concatenate((voxels, static)), axis=0, return_inverse=True
    )
    return points[~np.isin(indexes[: len(points)], indexes[len(points) :])]


def persistent(
    t: NDArray[np.float64],
    offsets: NDArray[np.int64],
    z: NDArray[np.float64],
    window_s: float,
    frac: float,
    cell_m: float,
) -> NDArray[np.bool_]:
    """Detections whose cell held detections in more than `frac` of the trailing window's frames.

    Causal: only earlier frames count, and the rule starts once a full window has elapsed.
    """
    frame = np.repeat(np.arange(len(t)), np.diff(offsets))
    if window_s <= 0 or not len(z):
        return np.zeros(len(z), dtype=bool)
    _, cell = np.unique(
        np.floor(z / cell_m).astype(np.int64), axis=0, return_inverse=True
    )
    pairs: NDArray[np.int64]
    pair_of: NDArray[np.int64]
    pairs, pair_of = np.unique(np.c_[cell.ravel(), frame], axis=0, return_inverse=True)
    pair_t = t[pairs[:, 1]]
    # Offsetting each cell by more than the stream span plus the window keeps searches inside one cell.
    span = t[-1] - t[0] + window_s + 1
    key: NDArray[np.float64] = pairs[:, 0] * span + (pair_t - t[0])
    hits = np.searchsorted(key, key) - np.searchsorted(key, key - window_s)
    frames = np.searchsorted(t, pair_t) - np.searchsorted(t, pair_t - window_s)
    full = pair_t - t[0] >= window_s
    return (full & (hits > frac * frames))[pair_of.ravel()]


def cluster_positions(
    points: NDArray[np.float64],
    radius_m: float,
    min_points: int,
    sigma_floor_m: float,
    max_std_m: float,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    if not len(points):
        return np.empty((0, 3)), np.empty((0, 3, 3))
    pairs = cKDTree(points).query_pairs(radius_m, output_type="ndarray")
    graph = coo_matrix(
        (np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])),
        shape=(len(points), len(points)),
    )
    component_count, labels = cast(
        tuple[int, NDArray[np.int32]], connected_components(graph, directed=False)
    )
    counts = np.bincount(labels, minlength=component_count)
    centroids = np.zeros((component_count, 3))
    np.add.at(centroids, labels, points)
    centroids /= counts[:, None]
    centered = points - centroids[labels]
    covariance = np.zeros((component_count, 3, 3))
    np.add.at(covariance, labels, centered[:, :, None] * centered[:, None, :])
    covariance /= np.maximum(counts - 1, 1)[:, None, None]
    covariance += np.eye(3) * sigma_floor_m**2
    # A small drone is compact; tall or long clusters (people, foliage) are not (tuning log).
    largest_std = np.sqrt(np.linalg.eigvalsh(covariance)[:, -1])
    keep = (counts >= min_points) & (largest_std <= max_std_m)
    return centroids[keep], covariance[keep]


def dark_blobs(
    image: NDArray[np.float64],
    background: NDArray[np.float64],
    dark: float,
    sky: float,
    count: int,
) -> NDArray[np.float64]:
    """Pixel `(u, v)` centroids of the darkest blobs on bright sky, darkest first."""
    # Dilation merges the fragments a thin drone silhouette breaks into.
    mask = ndimage.binary_dilation((image < dark) & (background > sky), iterations=4)
    labels, found = cast(tuple[NDArray[np.int32], int], ndimage.label(mask))
    if not found:
        return np.empty((0, 2))
    indexes = np.arange(1, found + 1)
    darkness = np.asarray(ndimage.minimum(image, labels, indexes))
    centroids = np.asarray(
        ndimage.center_of_mass(mask, labels, indexes), dtype=np.float64
    )
    return centroids[np.argsort(darkness)[:count], ::-1]
