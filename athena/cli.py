import argparse
import json
import os
import resource
import shutil
import sys
from collections.abc import Iterable, Iterator
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path
from tempfile import mkdtemp
from time import perf_counter

import numpy as np
import torch
from scipy.linalg import block_diag

from athena.align import interpolate, robust_umeyama, time_offset
from athena.config import ConfigError, DetectConfig, MonitorConfig, load_config
from athena.data.alert_review import parse_review
from athena.data.detect import persistent
from athena.data.streams import (
    Stream,
    read_ground_truth,
    read_stream,
    scans,
    write_stream,
)
from athena.metrics import audit_alerts, evaluate, zone_intervals, zone_notices
from athena.models import SensorModel, sensor_model
from athena.tracker import run
from athena.types import CameraIntrinsics, Scan


def _timed(
    source: Iterable[Scan], scan_t: list[float], seconds: list[float]
) -> Iterator[Scan]:
    # The tracker processes a scan between this yield and its next request.
    for scan in source:
        start = perf_counter()
        yield scan
        seconds.append(perf_counter() - start)
        scan_t.append(scan[0])


def _ground_truth(run_directory: Path) -> tuple[np.ndarray, np.ndarray, float]:
    sequence = json.loads((run_directory / "run.json").read_text())["seq"]
    gt_t, gt_p = read_ground_truth(Path("data/streams") / sequence / "gt.npz")
    fraction = load_config(run_directory / "config.toml").split.calib_fraction
    return gt_t, gt_p, float(gt_t[0] + fraction * (gt_t[-1] - gt_t[0]))


def without_persistent(stream: Stream, detect: DetectConfig) -> Stream:
    """Drop detections in persistently occupied cells (ADR-046); a zero window keeps all."""
    drop = persistent(
        stream.t,
        stream.offsets,
        stream.z,
        detect.persist_window_s,
        detect.persist_frac,
        detect.persist_cell_m,
    )
    frame = np.repeat(np.arange(len(stream.t)), np.diff(stream.offsets))
    kept = np.bincount(frame[~drop], minlength=len(stream.t))
    return Stream(
        stream.t,
        np.r_[0, np.cumsum(kept)].astype(np.int64),
        stream.z[~drop],
        stream.R[~drop],
        stream.kind,
    )


def track(
    sequence: str, sensors: list[str], name: str, offsets: dict[str, float]
) -> Path:
    config = load_config()
    directory = Path("data/streams") / sequence
    calib = json.loads((directory / "calib.json").read_text())
    streams: dict[str, Stream] = {}
    models: dict[str, SensorModel] = {}
    offsets_s: dict[str, float] = {}
    for sensor in sensors:
        if calib[sensor]["T_SB"] is None:
            raise ValueError(
                f"{sensor} has no verified extrinsic in calib.json (ADR-025)"
            )
        streams[sensor] = read_stream(directory / f"{sensor}.npz")
        if sensor in config.detect:
            streams[sensor] = without_persistent(streams[sensor], config.detect[sensor])
        T_SB = torch.tensor(calib[sensor]["T_SB"], dtype=torch.float64)
        camera = calib["camera"]
        intrinsics = CameraIntrinsics(
            *(
                camera[key]
                for key in (
                    "xi",
                    "fx",
                    "fy",
                    "cx",
                    "cy",
                    "k1",
                    "k2",
                    "p1",
                    "p2",
                    "width",
                    "height",
                )
            )
        )
        models[sensor] = sensor_model(
            streams[sensor].kind, (T_SB[:3, :3], T_SB[:3, 3]), intrinsics
        )
        # The fitted clock offset maps sensor time onto GT time; offsets_s adds an injected shift (TRD §7).
        offsets_s[sensor] = calib[sensor]["source"]["time_offset_s"] + offsets.get(
            sensor, getattr(config.offsets_s, sensor)
        )
    scan_t: list[float] = []
    seconds: list[float] = []
    started = perf_counter()
    estimates = run(
        _timed(scans(streams, offsets_s), scan_t, seconds), models, config.tracker
    )
    wall_s = perf_counter() - started

    run_directory = Path("runs") / f"{datetime.now(UTC):%Y%m%dT%H%M%SZ}-{name}"
    run_directory.mkdir(parents=True)
    shutil.copy("athena.toml", run_directory / "config.toml")
    (run_directory / "run.json").write_text(
        json.dumps(
            {
                "seq": sequence,
                "sensors": sensors,
                "offsets_s": offsets,
                "cpu_affinity": sorted(os.sched_getaffinity(0))
                if sys.platform == "linux"
                else None,
                "torch_threads": torch.get_num_threads(),
            }
        )
    )
    np.savez_compressed(
        run_directory / "estimates.npz",
        t=np.array([t for t, _, _, _ in estimates]),
        track_id=np.array(
            [track_id for _, track_id, _, _ in estimates], dtype=np.int64
        ),
        x=np.array([x.numpy() for _, _, x, _ in estimates]).reshape(-1, 6),
        P=np.array([P.numpy() for _, _, _, P in estimates]).reshape(-1, 6, 6),
        scan_t=np.array(scan_t),
    )
    latency_ms = 1000 * np.array(seconds)
    latency = {
        "p50_ms": float(np.percentile(latency_ms, 50)),
        "p99_ms": float(np.percentile(latency_ms, 99)),
        "max_ms": float(latency_ms.max()),
        "realtime_factor": (scan_t[-1] - scan_t[0]) / wall_s,
        # Linux reports ru_maxrss in KiB (TRD §9 memory budget).
        "max_rss_mb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
    }
    (run_directory / "latency.json").write_text(json.dumps(latency, indent=2) + "\n")
    return run_directory


def align(run_directory: Path) -> Path:
    """Check `T_WB` on confirmed calib-split estimates (TRD §7, ADR-024)."""
    gt_t, gt_p, calib_end = _ground_truth(run_directory)
    settings = load_config(run_directory / "config.toml").align
    estimates = np.load(run_directory / "estimates.npz")
    keep = estimates["t"] < calib_end
    t, p = estimates["t"][keep], estimates["x"][keep, :3]
    frame = np.unique(t, return_inverse=True)[1]
    target = interpolate(gt_t, gt_p, t)
    _, _, inliers = robust_umeyama(p, target, frame, settings.inlier_m)
    identity: np.ndarray = np.linalg.norm(p[inliers] - target[inliers], axis=1)
    delta = time_offset(p[inliers], t[inliers], gt_t, gt_p, settings.offset_bound_s)
    target = interpolate(gt_t, gt_p, t + delta)
    R, translation, fit_inliers = robust_umeyama(p, target, frame, settings.inlier_m)
    fit: np.ndarray = np.linalg.norm(
        p[fit_inliers] @ R.T + translation - target[fit_inliers], axis=1
    )
    # B is W (ADR-024), so eval uses the identity; a free refit over the short calib path is ill-conditioned.
    result = {
        "R": np.eye(3).tolist(),
        "t": [0.0, 0.0, 0.0],
        "delta_s": 0.0,
        "window_s": [float(gt_t[0]), calib_end],
        "inliers": len(inliers),
        "rms_residual_m": float(np.sqrt(np.mean(identity**2))),
        "check_fit": {
            "R": R.tolist(),
            "t": translation.tolist(),
            "delta_s": delta,
            "inliers": len(fit_inliers),
            "rms_residual_m": float(np.sqrt(np.mean(fit**2))),
        },
    }
    path = run_directory / "align.json"
    path.write_text(json.dumps(result, indent=2) + "\n")
    return path


def _aligned(
    run_directory: Path,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Estimates in `W` on GT's clock: t, track_id, x, P, scan_t."""
    alignment = json.loads((run_directory / "align.json").read_text())
    R, translation = np.array(alignment["R"]), np.array(alignment["t"])
    rotation = block_diag(R, R)
    with np.load(run_directory / "estimates.npz") as estimates:
        return (
            estimates["t"] + alignment["delta_s"],
            estimates["track_id"],
            estimates["x"] @ rotation.T + np.r_[translation, np.zeros(3)],
            rotation @ estimates["P"] @ rotation.T,
            estimates["scan_t"] + alignment["delta_s"],
        )


def evaluate_run(run_directory: Path) -> Path:
    """Write TRD §8 metrics and a trajectory plot on the eval split."""
    from athena.eval_plots import plot_trajectory

    gt_t, gt_p, calib_end = _ground_truth(run_directory)
    metrics_config = load_config(run_directory / "config.toml").metrics
    times, track_ids, states, covariances, scan_t = _aligned(run_directory)
    metrics = evaluate(
        times,
        track_ids,
        states,
        covariances,
        scan_t,
        gt_t,
        gt_p,
        calib_end,
        metrics_config.d_cov,
        metrics_config.d_match,
    )
    plot_trajectory(
        run_directory / "plots" / "trajectory.png",
        times,
        track_ids,
        states[:, :3],
        gt_t,
        gt_p,
        calib_end,
    )
    metrics |= json.loads((run_directory / "latency.json").read_text())
    path = run_directory / "metrics.json"
    path.write_text(json.dumps(metrics, indent=2) + "\n")
    return path


def site_frame(
    run_directory: Path,
) -> tuple[np.ndarray, np.ndarray, float, np.ndarray, np.ndarray, np.ndarray]:
    """GT and aligned track positions relative to the rig: gt_t, gt_p, eval_start, t, track_id, p."""
    gt_t, gt_p, eval_start = _ground_truth(run_directory)
    sequence = json.loads((run_directory / "run.json").read_text())["seq"]
    calib = json.loads((Path("data/streams") / sequence / "calib.json").read_text())
    T = np.array(calib["lidar"]["T_SB"])
    # The rig sits at the LiDAR origin in `W`; heights are measured from it too.
    site = -T[:3, :3].T @ T[:3, 3]
    times, track_ids, states, _, _ = _aligned(run_directory)
    return gt_t, gt_p - site, eval_start, times, track_ids, states[:, :3] - site


def zone_audit(
    gt_t: np.ndarray,
    gt_p: np.ndarray,
    t: np.ndarray,
    track_id: np.ndarray,
    p: np.ndarray,
    window: tuple[float, float],
    rule: MonitorConfig,
) -> tuple[np.ndarray, np.ndarray, dict[str, int | float | None]]:
    """Notices, Leica presence episodes and their audit (ADR-038) inside `window`."""
    keep = (t >= window[0]) & (t <= window[1])
    notices = zone_notices(
        t[keep],
        track_id[keep],
        p[keep],
        rule.radius_m,
        rule.margin_m,
        rule.dwell_s,
        rule.min_height_m,
    )
    in_window = (gt_t >= window[0]) & (gt_t <= window[1])
    presence = zone_intervals(
        gt_t[in_window], np.hypot(*gt_p[in_window, :2].T) < rule.radius_m
    )
    return notices, presence, audit_alerts(window, presence, notices[:, 0])


def monitor(run_directory: Path) -> Path:
    """Export eval-split tracks, zone notices and their audit for the console (ADR-043)."""
    # The notice rule is post-processing, so it comes from the current athena.toml, not the run's copy.
    rule = load_config().monitor
    if rule is None:
        raise ConfigError("athena.toml needs a [monitor] section for athena monitor")
    gt_t, gt_p, eval_start, times, track_ids, positions = site_frame(run_directory)
    window = (eval_start, float(gt_t[-1]))
    notices, presence, audit = zone_audit(
        gt_t, gt_p, times, track_ids, positions, window, rule
    )
    keep = (times >= eval_start) & (times <= gt_t[-1])
    times, track_ids, positions = times[keep], track_ids[keep], positions[keep]
    in_eval = gt_t >= eval_start
    truth_t, truth_p = gt_t[in_eval], gt_p[in_eval]
    # Display samples: each track's first estimate in each quarter second.
    bins = np.floor((times - eval_start) / 0.25).astype(np.int64)
    first = np.sort(np.unique(np.c_[track_ids, bins], axis=0, return_index=True)[1])
    shown_t, shown_ids, shown_p = (
        times[first] - eval_start,
        track_ids[first],
        positions[first],
    )
    document = {
        "source": run_directory.name,
        "attribution": "Derived from MMAUD, Yuan et al., ICRA 2024. CC BY-NC-SA 4.0.",
        "frame": "Leica frame W in metres relative to the rig; t in seconds from the eval split start",
        "duration_s": round(float(gt_t[-1] - eval_start), 3),
        # JSON has no infinity; null marks a disabled height gate.
        "zone": {
            key: value if np.isfinite(value) else None
            for key, value in asdict(rule).items()
        },
        "tracks": {
            str(track_id): np.c_[shown_t, shown_p][shown_ids == track_id]
            .round(3)
            .tolist()
            for track_id in np.unique(shown_ids)
        },
        "truth": np.c_[truth_t - eval_start, truth_p].round(3).tolist(),
        "alerts": [[round(t - eval_start, 3), int(track)] for t, track in notices],
        "presence": (presence - eval_start).round(3).tolist(),
        "audit": audit,
    }
    path = run_directory / "monitor.json"
    path.write_text(json.dumps(document) + "\n")
    return path


def main(arguments: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="athena")
    commands = parser.add_subparsers(dest="command", required=True)
    for command, name in (("track", "run"), ("bench", "bench")):
        track_parser = commands.add_parser(command)
        track_parser.add_argument("--seq", required=True)
        track_parser.add_argument(
            "--sensors", required=True, type=lambda value: value.split(",")
        )
        track_parser.add_argument("--name", default=name)
        track_parser.add_argument(
            "--offset",
            action="append",
            default=[],
            help="inject a clock shift, e.g. lidar=0.05 (TRD §7)",
        )
    for command in ("align", "eval"):
        commands.add_parser(command).add_argument("run_directory", type=Path)
    replay_command = commands.add_parser("replay")
    replay_command.add_argument("run_directory", type=Path)
    replay_command.add_argument("--viewer-gif", action="store_true")
    commands.add_parser("audit-alerts").add_argument("review", type=Path)
    commands.add_parser("monitor").add_argument("run_directory", type=Path)
    vision = commands.add_parser("vision")
    vision.add_argument("--seq", required=True)
    vision.add_argument("model", type=Path)
    vision.add_argument("frames", type=Path, nargs="+")
    options = parser.parse_args(arguments)
    if options.command in ("track", "bench"):
        if options.command == "bench":
            if sys.platform != "linux":
                parser.error("athena bench requires Linux CPU affinity")
            cpus = sorted(os.sched_getaffinity(0))
            if len(cpus) < 2:
                parser.error(
                    "athena bench requires two CPUs in the current affinity mask"
                )
            os.sched_setaffinity(0, cpus[:2])
            torch.set_num_threads(2)
        offsets = {
            sensor: float(value)
            for sensor, value in (item.split("=") for item in options.offset)
        }
        path = track(options.seq, options.sensors, options.name, offsets)
    elif options.command == "align":
        path = align(options.run_directory)
    elif options.command == "eval":
        path = evaluate_run(options.run_directory)
    elif options.command == "monitor":
        path = monitor(options.run_directory)
    elif options.command == "vision":
        from athena.vision import camera_stream

        calibration = Path("data/streams") / options.seq / "calib.json"
        camera = json.loads(calibration.read_text())["camera"]
        stream = camera_stream(
            options.model,
            options.frames,
            camera["width"],
            camera["height"],
            load_config().camera,
        )
        runs = Path("runs")
        runs.mkdir(exist_ok=True)
        run_directory = Path(
            mkdtemp(prefix=f"{datetime.now(UTC):%Y%m%dT%H%M%SZ}-vision-", dir=runs)
        )
        path = run_directory / "camera.npz"
        write_stream(path, stream)
    elif options.command == "audit-alerts":
        review = options.review.read_text()
        try:
            metrics = audit_alerts(*parse_review(review))
        except ValueError as error:
            parser.error(f"{options.review}: {error}")
        runs = Path("runs")
        runs.mkdir(exist_ok=True)
        run_directory = Path(
            mkdtemp(prefix=f"{datetime.now(UTC):%Y%m%dT%H%M%SZ}-alert-audit-", dir=runs)
        )
        (run_directory / "review.json").write_text(review)
        path = run_directory / "alert_metrics.json"
        path.write_text(json.dumps(metrics, indent=2) + "\n")
    else:
        from athena.viz import replay

        path = replay(options.run_directory, viewer_gif=options.viewer_gif)
    # TRD §12: the output path is the last line.
    sys.stdout.write(f"{path}\n")
