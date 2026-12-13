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
    from rosbags.rosbag1 import Reader
    from rosbags.typesys import Stores, get_typestore

    types = get_typestore(Stores.ROS1_NOETIC)
    point_frames: dict[str, set[str]] = defaultdict(set)
    transform_pairs: dict[tuple[str, str], int] = defaultdict(int)
    with Reader(path) as reader:
        connections = [
            link
            for link in reader.connections
            if link.topic.startswith("/leica/point/")
            or link.topic in {"/tf", "/tf_static"}
        ]
        if connections:
            for link, _, payload in reader.messages(connections=connections):
                message = types.deserialize_ros1(payload, link.msgtype)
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
