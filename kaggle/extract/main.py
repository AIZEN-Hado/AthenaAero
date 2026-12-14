import io
import json
import os
import re
import subprocess
import sys
from collections import defaultdict
from datetime import UTC, datetime
from pathlib import Path
from traceback import extract_tb
from typing import BinaryIO

import numpy as np


def array_summary(path: Path) -> dict[str, object]:
    try:
        values = np.load(path, mmap_mode="r", allow_pickle=False)
    except ValueError as error:
        return {"error": str(error)}
    fields = {name: values[name] for name in values.dtype.names or ()}
    if not fields and np.issubdtype(values.dtype, np.number):
        if values.ndim == 2 and values.shape[1] <= 16:
            fields = {str(index): field for index, field in enumerate(values.T)}
        else:
            fields = {"array": values}
    ranges: dict[str, list[float]] = {}
    for name, field in fields.items():
        if np.issubdtype(field.dtype, np.number) and not np.iscomplexobj(field):
            finite = field[np.isfinite(field)]
            if finite.size:
                ranges[name] = [float(finite.min()), float(finite.max())]
    return {"dtype": str(values.dtype), "shape": values.shape, "finite_ranges": ranges}


def file_inventory(paths: list[str]) -> tuple[list[dict[str, object]], list[str]]:
    groups: dict[str, list[str]] = defaultdict(list)
    for path in paths:
        name = Path(path)
        groups[str(name.with_name(re.sub(r"\d+", "#", name.name)))].append(path)

    inventory: list[dict[str, object]] = []
    samples: list[str] = []
    for pattern, files in sorted(groups.items()):
        files.sort()
        sample = sorted({files[0], files[len(files) // 2], files[-1]})
        numeric_runs = [re.findall(r"\d+", Path(path).stem) for path in files]
        varying = []
        for index, values in enumerate(zip(*numeric_runs, strict=True)):
            distinct = np.unique(np.asarray(values, dtype=np.longdouble))
            if distinct.size > 1:
                varying.append(
                    {
                        "index": index,
                        "widths": sorted({len(value) for value in values}),
                        "unique": distinct.size,
                        "median_raw_step": float(np.median(np.diff(distinct))),
                    }
                )
        times = np.asarray([Path(path).stem for path in files], dtype=np.float64)
        inventory.append(
            {
                "pattern": pattern,
                "count": len(files),
                "samples": sample,
                "varying_digits": varying,
                "span_seconds": float(times[-1] - times[0]),
                "median_period_seconds": float(np.median(np.diff(times)))
                if len(files) > 1
                else None,
            }
        )
        samples.extend(path for path in sample if Path(path).suffix.lower() == ".npy")
    return inventory, samples


def bag_header(source: BinaryIO) -> dict[str, bytes]:
    size = int.from_bytes(source.read(4), "little")
    if not 0 < size <= 1_048_576:
        raise ValueError(f"Invalid ROS bag field block size: {size}")
    block = source.read(size)
    if len(block) != size:
        raise ValueError("Truncated ROS bag field block")
    fields: dict[str, bytes] = {}
    with io.BytesIO(block) as data:
        while data.tell() < size:
            field_size = int.from_bytes(data.read(4), "little")
            field = data.read(field_size)
            name, separator, value = field.partition(b"=")
            if len(field) != field_size or not separator:
                raise ValueError("Invalid ROS bag header field")
            fields[name.decode()] = value
    return fields


def bag_connections(source: BinaryIO) -> dict[str, str]:
    if source.readline() != b"#ROSBAG V2.0\n":
        raise ValueError("Expected ROS bag version 2.0")
    header = bag_header(source)
    if header.get("op") != b"\x03":
        raise ValueError("Expected ROS bag file header")
    index_position = int.from_bytes(header["index_pos"], "little")
    if index_position == 0:
        raise ValueError("ROS bag is unindexed")
    source.seek(index_position)
    connections = {}
    for _ in range(int.from_bytes(header["conn_count"], "little")):
        connection = bag_header(source)
        if connection.get("op") != b"\x07":
            raise ValueError("Expected ROS bag connection record")
        metadata = bag_header(source)
        connections[connection["topic"].decode()] = metadata["type"].decode()
    return connections


def frame_evidence(path: Path) -> dict[str, object]:
    from rosbags.highlevel import AnyReader

    point_frames: dict[str, set[str]] = defaultdict(set)
    transform_pairs: dict[tuple[str, str], int] = defaultdict(int)
    with AnyReader([path]) as reader:
        connections = [
            link
            for link in reader.connections
            if link.topic.startswith("/leica/point/")
            or link.topic in {"/tf", "/tf_static"}
        ]
        if connections:
            for link, _, payload in reader.messages(connections=connections):
                message = reader.deserialize(payload, link.msgtype)
                if link.topic in {"/tf", "/tf_static"}:
                    for transform in message.transforms:
                        transform_pairs[
                            (transform.header.frame_id, transform.child_frame_id)
                        ] += 1
                else:
                    point_frames[link.topic].add(message.header.frame_id)
    return {
        "point_frames": {
            topic: sorted(frames) for topic, frames in sorted(point_frames.items())
        },
        "transform_pairs": [
            {"parent": parent, "child": child, "observations": count}
            for (parent, child), count in sorted(transform_pairs.items())
        ],
    }


def discover(directory: Path) -> dict[str, object]:
    from huggingface_hub import HfApi, HfFileSystem, snapshot_download
    from yaml import YAMLError, safe_load

    repo_id = "Yuan-Shenghai/MMAUD"
    api = HfApi()
    revision = api.dataset_info(repo_id, token=False).sha
    if revision is None:
        raise RuntimeError("Hugging Face did not report the MMAUD revision")
    paths = api.list_repo_files(
        repo_id, repo_type="dataset", revision=revision, token=False
    )
    sequence = {
        path for path in paths if path.startswith("V1/filesystem_format/Mavic3/")
    }
    files, samples = file_inventory(sorted(sequence))
    calibration = [
        path
        for path in paths
        if path.startswith("calibration/")
        and (
            Path(path).suffix.lower() in {".yaml", ".yml"}
            or path == "calibration/TRANSFORMS.md"
        )
    ]
    source_scripts = [
        path
        for path in paths
        if path.startswith("V1/source_scripts/") and path.endswith(".py")
    ]
    ground_truth_bag = "V1/ground_truth/Mavic3.bag"
    if samples or calibration or source_scripts:
        snapshot_download(
            repo_id=repo_id,
            repo_type="dataset",
            revision=revision,
            allow_patterns=samples + calibration + source_scripts + [ground_truth_bag],
            local_dir=directory,
            token=False,
        )
    calibration_records: dict[str, object] = {}
    for path in calibration:
        if Path(path).suffix.lower() in {".yaml", ".yml"}:
            try:
                document = safe_load((directory / path).read_text())
            except YAMLError as error:
                calibration_records[path] = {"error": type(error).__name__}
            else:
                if Path(path).name == "initial_radar_to_left_camera.yaml":
                    calibration_records[path] = document
                elif isinstance(document, dict) and isinstance(
                    document.get("cam0"), dict
                ):
                    camera = document["cam0"]
                    calibration_records[path] = {
                        key: camera[key]
                        for key in (
                            "camera_model",
                            "distortion_model",
                            "intrinsics",
                            "distortion_coeffs",
                            "resolution",
                            "rostopic",
                        )
                        if key in camera
                    }
    transforms_path = "calibration/TRANSFORMS.md"
    evidence = {}
    for path in source_scripts + [
        path for path in calibration if path == transforms_path
    ]:
        pattern = (
            r"^#|mavic|mid.?360|livox|leica|frame|axis|axes|rotation|origin|transform|\["
            if path == transforms_path
            else r"topic|frame|point|np\.save|xyz|position|header|timestamp|to_sec|\.bag|image|array"
        )
        evidence[path] = {
            str(number): line.strip()
            for number, line in enumerate(
                (directory / path).read_text().splitlines(), start=1
            )
            if re.search(pattern, line, re.IGNORECASE)
        }
    filesystem = HfFileSystem(token=False)
    bag_topics: dict[str, dict[str, str]] = {}
    for path in ("V1/rosbag/Mavic3.bag", "V1/ground_truth/Mavic3.bag"):
        if path in paths:
            with filesystem.open(
                f"datasets/{repo_id}@{revision}/{path}", "rb", block_size=1_048_576
            ) as source:
                bag_topics[path] = bag_connections(source)
    return {
        "repo_id": repo_id,
        "revision": revision,
        "v1_mavic3_paths": sorted(
            path
            for path in paths
            if path.startswith("V1/")
            and "mavic3" in path.lower()
            and path not in sequence
        ),
        "groups": files,
        "npy": {path: array_summary(directory / path) for path in samples},
        "source_evidence": evidence,
        "bag_topics": bag_topics,
        "ground_truth_frames": frame_evidence(directory / ground_truth_bag),
        "calibration": calibration_records,
        "transforms_present": transforms_path in calibration,
    }


SEQUENCE = "V1/filesystem_format/Mavic3"
LEFT_CAMERA = "calibration/fisheye/left/we_want_rgb-camchain.yaml"


def timed_paths(folder: Path) -> tuple[np.ndarray, list[Path]]:
    paths = sorted(folder.glob("*.npy"), key=lambda path: float(path.stem))
    return np.array([float(path.stem) for path in paths]), paths


def load_points(path: Path) -> np.ndarray:
    points = np.load(path, allow_pickle=False)
    return points[np.isfinite(points).all(axis=1)]


def detections(t: np.ndarray, paths: list[Path], calib_end: float, detect):
    from athena.data.detect import cluster_positions, foreground, static_voxels
    from athena.data.streams import Stream

    static = static_voxels(
        (load_points(path) for path, time in zip(paths, t) if time < calib_end),
        detect.voxel_m,
        detect.static_frac,
    )
    clusters = [
        cluster_positions(
            foreground(load_points(path), static, detect.voxel_m),
            detect.cluster_radius_m,
            detect.min_points,
            detect.sigma_floor_m,
            detect.max_std_m,
        )
        for path in paths
    ]
    counts = [len(z) for z, _ in clusters]
    return Stream(
        t,
        np.concatenate(([0], np.cumsum(counts))).astype(np.int64),
        np.concatenate([z for z, _ in clusters]),
        np.concatenate([R for _, R in clusters]),
        "pos3",
    )


def mount_seed(stream, gt_t, gt_p, calib_end: float, centre, radius: float):
    """Axis-aligned rotation W -> sensor whose predicted drone meets the most cluster frames (ADR-032)."""
    import itertools

    from athena.align import interpolate

    frame = np.repeat(np.arange(len(stream.t)), np.diff(stream.offsets))
    keep = (stream.t[frame] >= gt_t[0]) & (stream.t[frame] < calib_end)
    world = interpolate(gt_t, gt_p, stream.t[frame][keep]) - centre
    candidates = [
        np.array(axes) * signs
        for axes in itertools.permutations(np.eye(3))
        for signs in itertools.product((1, -1), repeat=3)
    ]

    def frames_hit(R: np.ndarray) -> int:
        near = np.linalg.norm(stream.z[keep] - world @ R.T, axis=1) < radius
        return len(np.unique(frame[keep][near]))

    return max((R for R in candidates if np.linalg.det(R) > 0), key=frames_hit)


def fit_extrinsic(
    stream, gt_t: np.ndarray, gt_p: np.ndarray, calib_end: float, align, prior=None
) -> dict[str, object]:
    """Robust SE(3) to Leica; `prior = (centre, seed)` first keeps clusters near the seeded drone."""
    from athena.align import interpolate, robust_umeyama, time_offset

    frame = np.repeat(np.arange(len(stream.t)), np.diff(stream.offsets))
    times = stream.t[frame]
    keep = (times >= gt_t[0]) & (times < calib_end)
    source, frame, times = stream.z[keep], frame[keep], times[keep]
    if prior is not None:
        centre, seed = prior
        world = interpolate(gt_t, gt_p, times) - centre
        near = np.linalg.norm(source - world @ seed.T, axis=1) < align.inlier_m
        source, frame, times = source[near], frame[near], times[near]
    # After pre-gating at inlier_m, a looser robust gate keeps every pair and the offset runs to its bound.
    inlier_m = align.inlier_m if prior is None else align.inlier_m / 2
    _, _, inliers = robust_umeyama(
        source, interpolate(gt_t, gt_p, times), frame, inlier_m
    )
    # GT time = sensor time + δ; the clock offset between the bags is fitted on the same pairs.
    delta = time_offset(
        source[inliers], times[inliers], gt_t, gt_p, align.offset_bound_s
    )
    target = interpolate(gt_t, gt_p, times + delta)
    R, t, inliers = robust_umeyama(source, target, frame, inlier_m)
    residual = np.linalg.norm(source[inliers] @ R.T + t - target[inliers], axis=1)
    # The fit maps sensor points into W, and B is W (ADR-024), so T_SB is its inverse.
    T_SB = np.eye(4)
    T_SB[:3, :3], T_SB[:3, 3] = R.T, -R.T @ t
    return {
        "T_SB": T_SB.tolist(),
        "source": {
            "method": "robust Umeyama to interpolated Leica GT (ADR-021)",
            "window_s": [float(gt_t[0]), calib_end],
            "time_offset_s": delta,
            "inlier_frames": len(inliers),
            "candidate_frames": len(np.unique(frame)),
            "rms_residual_m": float(np.sqrt(np.mean(residual**2))),
            "median_residual_m": float(np.median(residual)),
        },
    }


def fit_camera(
    paths: list[Path], gt_t, gt_p, lidar: dict, intrinsics, align
) -> dict[str, object]:
    import matplotlib.image as mpimg
    import torch

    from athena.align import interpolate, robust_rotation
    from athena.data.detect import dark_blobs
    from athena.geometry import omni_project, omni_ray

    T = np.array(lidar["T_SB"])
    # The camera shares the rig with the LiDAR; their lever arm is centimetres at 10 m range (ADR-029).
    centre = -T[:3, :3].T @ T[:3, 3]
    times = np.array([float(path.stem) for path in paths])
    # The left camera is the first `width` columns of the side-by-side stereo image (DATA §4).
    gray = np.stack(
        [mpimg.imread(path)[:, : intrinsics.width].mean(axis=2) for path in paths]
    )
    background = np.median(gray, axis=0)
    blobs = [
        dark_blobs(image, background, align.camera_dark, align.camera_sky, 3)
        for image in gray
    ]
    frame = np.repeat(np.arange(len(blobs)), [len(blob) for blob in blobs])
    pixels = np.concatenate(blobs)
    bearing = omni_ray(torch.tensor(pixels), intrinsics).numpy()
    bearing /= np.linalg.norm(bearing, axis=1, keepdims=True)
    inlier_rad = np.radians(align.camera_inlier_deg)

    def fit(delta: float):
        world = interpolate(gt_t, gt_p, times[frame] + delta) - centre
        world /= np.linalg.norm(world, axis=1, keepdims=True)
        R, inliers = robust_rotation(world, bearing, frame, inlier_rad)
        return delta, R, inliers, world

    bound = align.offset_bound_s
    delta, R, inliers, world = max(
        (fit(delta) for delta in np.arange(-bound, bound + 1e-9, 0.01)),
        key=lambda result: len(result[2]),
    )
    rotated = world[inliers] @ R.T
    angle = np.degrees(
        np.arctan2(
            np.linalg.norm(np.cross(rotated, bearing[inliers]), axis=1),
            np.sum(rotated * bearing[inliers], axis=1),
        )
    )
    pixel_error = np.linalg.norm(
        omni_project(torch.tensor(rotated), intrinsics).numpy() - pixels[inliers],
        axis=1,
    )
    T_SB = np.eye(4)
    T_SB[:3, :3], T_SB[:3, 3] = R, -R @ centre
    return {
        "T_SB": T_SB.tolist(),
        "source": {
            "method": "robust Wahba rotation to Leica bearings; centre = LiDAR origin (ADR-029)",
            "window_s": [float(gt_t[0]), float(times.max())],
            "time_offset_s": float(delta),
            "inlier_frames": len(inliers),
            "candidate_frames": len(np.unique(frame)),
            "rms_bearing_deg": float(np.sqrt(np.mean(angle**2))),
            "median_pixel_error": float(np.median(pixel_error)),
        },
    }


def extract(directory: Path, working: Path, sha: str) -> dict[str, object]:
    import shutil
    from urllib.request import urlopen

    from huggingface_hub import HfApi, snapshot_download
    from yaml import safe_load

    from athena.config import load_config
    from athena.data.streams import read_ground_truth, write_stream
    from athena.types import CameraIntrinsics

    config_path = directory / "athena.toml"
    config_path.parent.mkdir(parents=True, exist_ok=True)
    with urlopen(
        f"https://raw.githubusercontent.com/AIZEN-Hado/athenaaero/{sha}/athena.toml"
    ) as source:
        config_path.write_bytes(source.read())
    config = load_config(config_path)

    repo_id = "Yuan-Shenghai/MMAUD"
    api = HfApi()
    revision = api.dataset_info(repo_id, token=False).sha
    listing = api.list_repo_files(
        repo_id, repo_type="dataset", revision=revision, token=False
    )
    images = sorted(
        (path for path in listing if path.startswith(f"{SEQUENCE}/image/")),
        key=lambda path: float(Path(path).stem),
    )
    gt_times = np.sort(
        [
            float(Path(path).stem)
            for path in listing
            if path.startswith(f"{SEQUENCE}/ground_truth/")
        ]
    )
    cutoff = gt_times[0] + config.split.calib_fraction * (gt_times[-1] - gt_times[0])
    calib_images = [
        path for path in images if gt_times[0] <= float(Path(path).stem) < cutoff
    ]
    camera_frames = [
        calib_images[index]
        for index in np.linspace(0, len(calib_images) - 1, 300, dtype=int)
    ]
    samples = [
        images[index] for index in np.linspace(0, len(images) - 1, 20, dtype=int)
    ]
    snapshot_download(
        repo_id=repo_id,
        repo_type="dataset",
        revision=revision,
        allow_patterns=[
            f"{SEQUENCE}/{folder}/*"
            for folder in ("lidar_360", "radar_enhance_pcl", "ground_truth")
        ]
        + [LEFT_CAMERA]
        + samples
        + camera_frames,
        local_dir=directory,
        token=False,
    )

    streams = working / "streams" / "mavic3"
    streams.mkdir(parents=True, exist_ok=True)
    gt_t, gt_paths = timed_paths(directory / SEQUENCE / "ground_truth")
    np.savez_compressed(
        streams / "gt.npz", t=gt_t, p=np.stack([np.load(path) for path in gt_paths])
    )
    gt_t, gt_p = read_ground_truth(streams / "gt.npz")
    calib_end = float(gt_t[0] + config.split.calib_fraction * (gt_t[-1] - gt_t[0]))

    camera = safe_load((directory / LEFT_CAMERA).read_text())["cam0"]
    xi, fx, fy, cx, cy = camera["intrinsics"]
    k1, k2, p1, p2 = camera["distortion_coeffs"]
    width, height = camera["resolution"]
    calib: dict[str, object] = {
        "B": "W, the exported Leica relative frame (ADR-024)",
        "camera": {
            "xi": xi,
            "fx": fx,
            "fy": fy,
            "cx": cx,
            "cy": cy,
            "k1": k1,
            "k2": k2,
            "p1": p1,
            "p2": p2,
            "width": width,
            "height": height,
        },
    }
    report: dict[str, object] = {"revision": revision, "gt_samples": len(gt_t)}
    for sensor, folder in (("lidar", "lidar_360"), ("radar", "radar_enhance_pcl")):
        stream = detections(
            *timed_paths(directory / SEQUENCE / folder),
            calib_end,
            config.detect[sensor],
        )
        write_stream(streams / f"{sensor}.npz", stream)
        if sensor == "lidar":
            calib[sensor] = fit_extrinsic(stream, gt_t, gt_p, calib_end, config.align)
        else:
            T = np.array(calib["lidar"]["T_SB"])
            # The radar shares the rig with the LiDAR; its mount is searched, not assumed (ADR-032).
            centre = -T[:3, :3].T @ T[:3, 3]
            seed = mount_seed(
                stream, gt_t, gt_p, calib_end, centre, config.align.inlier_m / 2
            )
            calib[sensor] = fit_extrinsic(
                stream, gt_t, gt_p, calib_end, config.align, (centre, seed)
            )
        report[sensor] = {
            "frames": len(stream.t),
            "detections": len(stream.z),
            "fit": calib[sensor]["source"],
        }
    camera_fit = fit_camera(
        [directory / path for path in camera_frames],
        gt_t,
        gt_p,
        calib["lidar"],
        CameraIntrinsics(xi, fx, fy, cx, cy, k1, k2, p1, p2, width, height),
        config.align,
    )
    calib["camera"] |= {
        "T_SB": camera_fit["T_SB"],
        "source": {
            "intrinsics": f"{LEFT_CAMERA}: cam0.intrinsics, distortion_coeffs, resolution",
            **camera_fit["source"],
        },
    }
    report["camera"] = {"fit": camera_fit["source"]}
    (streams / "calib.json").write_text(json.dumps(calib, indent=2) + "\n")

    sample_directory = working / "samples"
    sample_directory.mkdir(exist_ok=True)
    for path in samples:
        shutil.copy(directory / path, sample_directory / Path(path).name)
    report["stream_bytes"] = {
        path.name: path.stat().st_size for path in sorted(streams.iterdir())
    }
    return report


def main() -> None:
    start = datetime.now(UTC)
    sha = "${GITHUB_SHA}"
    summary = Path("/kaggle/working/summary")
    summary.mkdir(parents=True, exist_ok=True)
    status = "error"
    failure: dict[str, object] | None = None
    try:
        subprocess.run(
            [
                sys.executable,
                "-m",
                "pip",
                "install",
                "--force-reinstall",
                "--no-deps",
                f"athenaaero @ git+https://github.com/AIZEN-Hado/athenaaero@{sha}",
            ],
            check=True,
        )
        subprocess.run(
            [
                sys.executable,
                "-m",
                "pip",
                "install",
                "huggingface_hub",
                "PyYAML",
                "rosbags",
            ],
            check=True,
        )
        os.environ["HF_HUB_DISABLE_XET"] = "1"
        inventory = discover(Path("/kaggle/tmp/MMAUD"))
        (summary / "inventory.json").write_text(
            json.dumps(inventory, indent=2, default=str) + "\n"
        )
        report = extract(Path("/kaggle/tmp/MMAUD"), Path("/kaggle/working"), sha)
        (summary / "extract.json").write_text(json.dumps(report, indent=2) + "\n")
        status = "complete"
    except Exception as error:
        failure = {
            "type": type(error).__name__,
            "locations": [
                f"{Path(frame.filename).name}:{frame.lineno} in {frame.name}"
                for frame in extract_tb(error.__traceback__)[-5:]
            ],
        }
        raise
    finally:
        run = {
            "job": "extract",
            "sha": sha,
            "start": start.isoformat(),
            "end": datetime.now(UTC).isoformat(),
            "status": status,
        }
        if failure is not None:
            run["failure"] = failure
        (summary / "run.json").write_text(json.dumps(run, indent=2) + "\n")


if __name__ == "__main__":
    main()
