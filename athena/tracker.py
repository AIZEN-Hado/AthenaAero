from collections import deque
from collections.abc import Callable, Iterable, Mapping
from typing import cast

import numpy as np
import torch
from scipy.optimize import (  # pyright: ignore[reportMissingTypeStubs]
    linear_sum_assignment,  # pyright: ignore[reportUnknownVariableType]
    minimize_scalar,
)
from scipy.stats import chi2  # pyright: ignore[reportMissingTypeStubs]
from torch import Tensor
from torch.func import jacfwd

from athena.config import TrackerConfig
from athena.ekf import innovation, nis, predict, update
from athena.models import Observation, SensorModel
from athena.types import Estimate, Scan, Track

# linear_sum_assignment rejects infinite costs that leave no full matching, so gated-out pairs get this cost and are dropped after solving.
_GATED_OUT = 1e12


def _initiate(
    track_id: int,
    t: float,
    z: Tensor,
    R: Tensor,
    position: Observation,
    config: TrackerConfig,
    sensor: str,
) -> Track:
    J = cast(Tensor, jacfwd(position)(z))
    velocity = config.sigma_v0**2 * torch.eye(3, dtype=z.dtype)
    P = cast(Tensor, torch.block_diag(J @ R @ J.mT, velocity))  # pyright: ignore[reportUnknownMemberType]
    x = torch.cat((position(z), z.new_zeros(3)))
    hits = deque([True], maxlen=config.confirm[1])
    return Track(track_id, x, P, t, t, t, hits, False, {sensor})


def run(
    scans: Iterable[Scan],
    models: Mapping[str, SensorModel],
    config: TrackerConfig,
    nis_log: list[tuple[str, float]] | None = None,
) -> list[Estimate]:
    """Track over time-ordered scans; `models` is keyed by sensor (TRD §5).

    `nis_log`, when given, receives the sensor and NIS of every update (TRD §7).
    """
    tracks: list[Track] = []
    estimates: list[Estimate] = []
    # Confirmation waits for an update from each required sensor that is actually fused.
    required = set(config.confirm_with) & set(models)
    next_id = 0
    for t, sensor, measurements in scans:
        model = models[sensor]
        z = [torch.as_tensor(measurement.z) for measurement in measurements]
        R = [torch.as_tensor(measurement.R) for measurement in measurements]
        for track in tracks:
            track.x, track.P = predict(track.x, track.P, t - track.t, config.q)
            track.t = t

        cost = np.full((len(tracks), len(z)), _GATED_OUT)
        if tracks and z:
            states = torch.stack([track.x for track in tracks])[:, None]
            covariances = torch.stack([track.P for track in tracks])[:, None]
            y, H, S = innovation(
                states, covariances, torch.stack(z)[None], torch.stack(R)[None], model
            )
            epsilon = nis(y, S)
            gate = float(chi2.ppf(config.gate_prob, y.shape[-1]))  # pyright: ignore[reportUnknownMemberType]
            likelihood = (epsilon + torch.logdet(S)).numpy()
            cost = np.where((epsilon < gate).numpy(), likelihood, _GATED_OUT)
            rows, columns = cast(
                tuple[np.ndarray, np.ndarray], linear_sum_assignment(cost)
            )
            assigned = {
                int(i): int(j)
                for i, j in zip(rows, columns, strict=True)
                if cost[i, j] < _GATED_OUT
            }
            for i, j in assigned.items():
                track = tracks[i]
                track.x, track.P = update(
                    track.x, track.P, y[i, j], H[i, 0], R[j], S[i, j]
                )
                track.t_update = t
                if model.position is not None:
                    track.t_position = t
                track.sensors.add(sensor)
                if nis_log is not None:
                    nis_log.append((sensor, float(epsilon[i, j])))
        else:
            assigned = {}
        if model.position is not None:
            for i, track in enumerate(tracks):
                track.hits.append(i in assigned)
            for j in sorted(set(range(len(z))) - set(assigned.values())):
                tracks.append(
                    _initiate(next_id, t, z[j], R[j], model.position, config, sensor)
                )
                next_id += 1

        tracks = [
            track
            for track in tracks
            if t - track.t_update <= config.delete_after_s
            # Bearings alone cannot hold range, so a position sensor must keep refreshing the track (ADR-045).
            and t - track.t_position <= config.sustain_after_s
            and torch.trace(track.P[:3, :3]).item() <= config.p_max
        ]
        for track in tracks:
            if not track.confirmed:
                track.confirmed = (
                    required <= track.sensors and sum(track.hits) >= config.confirm[0]
                )
            if track.confirmed and track.x[2].item() >= config.report_min_z_m:
                estimates.append((t, track.id, track.x, track.P))
    return estimates


def sensor_offset(
    shifted_scans: Callable[[float], Iterable[Scan]],
    models: Mapping[str, SensorModel],
    config: TrackerConfig,
    sensor: str,
    bound_s: float,
) -> float:
    """`δ` that minimises the mean NIS of `sensor` updates (TRD §7)."""

    def mean_nis(delta: float) -> float:
        log: list[tuple[str, float]] = []
        run(shifted_scans(delta), models, config, log)
        return float(np.mean([value for name, value in log if name == sensor]))

    result = minimize_scalar(mean_nis, bounds=(-bound_s, bound_s), method="bounded")
    return float(result.x)
