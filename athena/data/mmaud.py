from collections.abc import Iterable
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from athena.config import DetectConfig
from athena.data.detect import cluster_positions, foreground, static_voxels
from athena.data.streams import Stream


def timed_paths(paths: Iterable[Path]) -> tuple[NDArray[np.float64], list[Path]]:
    try:
        ordered = sorted((float(path.stem), path) for path in paths)
    except ValueError as error:
        raise ValueError("MMAUD filenames must have timestamps in seconds") from error
    if not ordered:
        raise ValueError("No MMAUD frames found")
    times = np.array([time for time, _ in ordered])
    if not np.isfinite(times).all() or np.any(np.diff(times) <= 0):
        raise ValueError("MMAUD frame timestamps must be finite and unique")
    return times, [path for _, path in ordered]


def load_points(path: Path) -> NDArray[np.float64]:
    points = np.load(path, allow_pickle=False)
    if points.ndim != 2 or points.shape[1] != 3 or points.dtype != np.float64:
        raise ValueError(f"{path}: expected a float64 XYZ array with shape (n, 3)")
    return points[np.isfinite(points).all(axis=1)]


def point_stream(folder: Path, calib_end: float, config: DetectConfig) -> Stream:
    times, paths = timed_paths(folder.glob("*.npy"))
    static = static_voxels(
        (load_points(path) for path, time in zip(paths, times) if time < calib_end),
        config.voxel_m,
        config.static_frac,
    )
    clusters = [
        cluster_positions(
            foreground(load_points(path), static, config.voxel_m),
            config.cluster_radius_m,
            config.min_points,
            config.sigma_floor_m,
            config.max_std_m,
        )
        for path in paths
    ]
    return Stream(
        times,
        np.r_[0, np.cumsum([len(z) for z, _ in clusters], dtype=np.int64)],
        np.concatenate([z for z, _ in clusters]),
        np.concatenate([R for _, R in clusters]),
        "pos3",
    )
