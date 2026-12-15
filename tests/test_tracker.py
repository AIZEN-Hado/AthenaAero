from collections import defaultdict
from dataclasses import replace

import numpy as np
import torch

from athena.config import load_config
from athena.models import sensor_model
from athena.sim import simulate
from athena.tracker import run, sensor_offset
from athena.types import Measurement, Scan

# Unit tests pin the lifecycle values they exercise; the tuned defaults may change.
CONFIG = replace(
    load_config().tracker, confirm=(3, 5), delete_after_s=1.0, report_min_z_m=-np.inf
)
IDENTITY = (torch.eye(3, dtype=torch.float64), torch.zeros(3, dtype=torch.float64))
R = 0.01 * np.eye(3)


def _pos3_scans(positions: list[list[tuple[float, float, float]]]) -> list[Scan]:
    return [
        (t, "lidar", [Measurement(t, "lidar", "pos3", np.array(p), R) for p in group])
        for t, group in zip(np.arange(len(positions)) * 0.1, positions, strict=True)
    ]


def test_gating_rejects_an_outlier_and_ids_are_monotonic() -> None:
    target = [(10.0, 0.0, 0.0)]
    scans = _pos3_scans(
        [target] * 4 + [[(10.0, 0.0, 0.0), (10.0, 8.0, 0.0)]] + [target] * 3
    )
    estimates = run(scans, {"lidar": sensor_model("pos3", IDENTITY)}, CONFIG)
    ids = [track_id for _, track_id, _, _ in estimates]
    assert set(ids) == {0}
    assert all(abs(x[1].item()) < 0.1 for _, _, x, _ in estimates)


def test_tentative_tracks_are_deleted_without_confirming() -> None:
    scans = _pos3_scans([[(10.0, 0.0, 0.0)]] + [[]] * 15 + [[(10.0, 0.0, 0.0)]] * 3)
    estimates = run(scans, {"lidar": sensor_model("pos3", IDENTITY)}, CONFIG)
    assert {track_id for _, track_id, _, _ in estimates} == {1}


def test_pixel_only_input_never_initiates() -> None:
    scenario = simulate(load_config())
    models = {"camera": sensor_model("pixel", IDENTITY, scenario.intrinsics)}
    camera = [scan for scan in scenario.scans if scan[1] == "camera"]
    assert run(camera, models, CONFIG) == []


def test_synthetic_fusion_meets_trd_bounds() -> None:
    config = load_config()
    scenario = simulate(config, seed=3)
    kinds = {"lidar": "pos3", "radar": "radar", "camera": "pixel"}
    models = {
        sensor: sensor_model(kind, scenario.transforms[sensor], scenario.intrinsics)
        for sensor, kind in kinds.items()
    }
    estimates = run(scenario.scans, models, config.tracker)

    # Sensors share ticks, so keep each track's estimate from the last scan at a time.
    by_time: defaultdict[float, dict[int, tuple[np.ndarray, np.ndarray]]] = defaultdict(
        dict
    )
    for t, track_id, x, P in estimates:
        by_time[t][track_id] = x.numpy()[:3], P.numpy()[:3, :3]
    confirmed_at = min(by_time)
    scan_times = {t for t, _, _ in scenario.scans}
    matched: list[tuple[int, np.ndarray, np.ndarray]] = []
    for t, truth in zip(scenario.t, scenario.p, strict=True):
        if t < confirmed_at or t not in scan_times:
            continue
        track_id = min(
            by_time[t], key=lambda i: np.linalg.norm(by_time[t][i][0] - truth)
        )
        p, P = by_time[t][track_id]
        assert np.linalg.norm(p - truth) < config.metrics.d_cov
        matched.append((track_id, p - truth, P))

    errors = np.array([error for _, error, _ in matched])
    nees = [error @ np.linalg.solve(P, error) for _, error, P in matched]
    assert len({track_id for track_id, _, _ in matched}) == 1
    assert np.sqrt(np.mean(np.sum(errors**2, axis=1))) < 0.15
    assert 2 <= np.mean(nees) <= 4


def test_sensor_offset_recovers_an_injected_radar_delay() -> None:
    config = load_config()
    scenario = simulate(config, seed=5)
    reference = [scan for scan in scenario.scans if scan[1] != "camera"]
    models = {
        sensor: sensor_model(kind, scenario.transforms[sensor])
        for sensor, kind in (("lidar", "pos3"), ("radar", "radar"))
    }
    injected = 0.05

    def shifted(delta: float) -> list[Scan]:
        moved = [
            (t + injected + delta, sensor, group)
            if sensor == "radar"
            else (t, sensor, group)
            for t, sensor, group in reference
        ]
        return sorted(moved, key=lambda scan: (scan[0], scan[1]))

    delta = sensor_offset(shifted, models, config.tracker, "radar", 0.3)
    # At 1.7 m/s a 50 ms offset moves the target ~9 cm under ~0.7 m of radar angle noise,
    # so mean NIS only resolves it to ~12 ms here (ADR-028).
    assert abs(delta + injected) <= 0.02


def test_confirmation_waits_for_a_required_sensor() -> None:
    scans = _pos3_scans([[(0.0, 0.0, 10.0)]] * 5)
    lidar = sensor_model("pos3", IDENTITY)
    intrinsics = simulate(load_config()).intrinsics
    camera = sensor_model("pixel", IDENTITY, intrinsics)
    gated = replace(CONFIG, confirm_with=("camera",))
    models = {"lidar": lidar, "camera": camera}
    assert run(scans, {"lidar": lidar}, gated)  # camera not fused: no gate
    assert not run(scans, models, gated)
    detection = Measurement(
        0.45, "camera", "pixel", np.array([intrinsics.cx, intrinsics.cy]), np.eye(2)
    )
    estimates = run([*scans, (detection.t, "camera", [detection])], models, gated)
    assert [(t, track_id) for t, track_id, _, _ in estimates] == [(0.45, 0)]


def test_camera_updates_cannot_sustain_a_track_without_a_position_sensor() -> None:
    lidar = _pos3_scans([[(0.0, 0.0, 10.0)]] * 5)
    intrinsics = simulate(load_config()).intrinsics
    centre = np.array([intrinsics.cx, intrinsics.cy])
    pixels: list[Scan] = [
        (t, "camera", [Measurement(t, "camera", "pixel", centre, np.eye(2))])
        for t in np.arange(5, 30) * 0.1
    ]
    models = {
        "lidar": sensor_model("pos3", IDENTITY),
        "camera": sensor_model("pixel", IDENTITY, intrinsics),
    }

    kept = run([*lidar, *pixels], models, CONFIG)
    cut = run([*lidar, *pixels], models, replace(CONFIG, sustain_after_s=1.0))

    # The last LiDAR update is at 0.4 s; camera bearings alone keep the track only without the timer.
    assert max(t for t, _, _, _ in kept) > 2.8
    assert max(t for t, _, _, _ in cut) <= 1.4 + 1e-9


def test_estimates_below_the_report_height_are_withheld() -> None:
    scans = _pos3_scans([[(0.0, 0.0, 10.0), (5.0, 0.0, -0.5)]] * 6)
    models = {"lidar": sensor_model("pos3", IDENTITY)}

    every = run(scans, models, CONFIG)
    airborne = run(scans, models, replace(CONFIG, report_min_z_m=0.0))

    assert {track_id for _, track_id, _, _ in every} == {0, 1}
    assert {track_id for _, track_id, _, _ in airborne} == {0}
