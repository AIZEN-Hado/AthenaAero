from dataclasses import dataclass

import numpy as np
import torch
from numpy.typing import NDArray

from athena.config import Config
from athena.geometry import Transform, transform_points
from athena.models import sensor_model
from athena.types import CameraIntrinsics, Measurement, Scan


@dataclass(frozen=True, slots=True)
class Scenario:
    scans: list[Scan]
    t: NDArray[np.float64]
    p: NDArray[np.float64]
    transforms: dict[str, Transform]
    intrinsics: CameraIntrinsics


def simulate(config: Config, seed: int = 0) -> Scenario:
    rng = np.random.default_rng(seed)
    ticks = np.arange(12 * 60)
    ticks = ticks[(ticks % 6 == 0) | (ticks % 4 == 0) | (ticks % 3 == 0)]
    t = ticks / 60.0
    delta = np.diff(t, prepend=t[0])[:, None]
    velocity_step = np.sqrt(config.tracker.q * delta) * rng.standard_normal((len(t), 3))
    # Conditional integration of the CV process yields the Q cross-covariance in TRD §2.
    position_step = delta * (
        velocity_step / 2
        + np.sqrt(config.tracker.q * delta / 12) * rng.standard_normal((len(t), 3))
    )
    velocity = np.array([0.3, -0.2, 0.5]) + np.cumsum(velocity_step, axis=0)
    position = np.array([4.0, -2.0, 35.0]) + np.cumsum(
        delta * (velocity - velocity_step) + position_step, axis=0
    )
    state = torch.tensor(
        np.concatenate((position, velocity), axis=1), dtype=torch.float64
    )

    identity = torch.eye(3, dtype=torch.float64)
    zero = identity.new_zeros(3)
    radar_rotation = identity.new_tensor(((0, 0, 1), (-1, 0, 0), (0, -1, 0)))
    transforms: dict[str, Transform] = {
        "lidar": (identity, zero),
        "radar": (radar_rotation, zero),
        "camera": (identity, zero),
    }
    intrinsics = CameraIntrinsics(0.7, 600, 600, 640, 480, 0, 0, 0, 0, 1280, 960)
    sensors = (
        ("lidar", "pos3", 6, (0.1, 0.1, 0.1)),
        ("radar", "radar", 4, config.radar.sigma),
        ("camera", "pixel", 3, (8 * config.camera.kappa, 8 * config.camera.kappa)),
    )
    scans: list[Scan] = []
    for sensor, kind, period, sigma in sensors:
        indexes = np.flatnonzero(ticks % period == 0)
        h = sensor_model(kind, transforms[sensor], intrinsics).h
        if kind == "pixel":
            # Mei's model images only rays with x_s.z > -ξ, and a detector sees only the sensor area.
            points = transform_points(transforms[sensor], state[indexes, :3])
            pixels = h(state[indexes])
            visible = (
                (points[:, 2] / points.square().sum(-1).sqrt() > -intrinsics.xi)
                & (pixels >= 0).all(1)
                & (
                    pixels < pixels.new_tensor((intrinsics.width, intrinsics.height))
                ).all(1)
            )
            indexes = indexes[visible.numpy()]
        noisy = h(state[indexes]).numpy() + rng.normal(
            scale=sigma, size=(len(indexes), len(sigma))
        )
        R = np.diag(np.square(sigma))
        clutter_indexes = rng.choice(
            len(indexes), size=len(indexes) // 20, replace=False
        )
        clutter_state = state[indexes[clutter_indexes]] + state.new_tensor(
            (5, -4, 3, 0, 0, 0)
        )
        clutter = h(clutter_state).numpy()
        measurements: list[list[Measurement]] = [
            [Measurement(float(t[index]), sensor, kind, z, R)]
            for index, z in zip(indexes, noisy, strict=True)
        ]
        for index, z in zip(clutter_indexes, clutter, strict=True):
            measurements[int(index)].append(
                Measurement(float(t[indexes[index]]), sensor, kind, z, R)
            )
        scans.extend(
            (float(t[index]), sensor, group)
            for index, group in zip(indexes, measurements, strict=True)
        )
    scans.sort(key=lambda scan: (scan[0], scan[1]))
    return Scenario(scans, t, position, transforms, intrinsics)
