import json
from pathlib import Path

import numpy as np
import pytest

from athena.data.streams import (
    Stream,
    StreamSchemaError,
    read_ground_truth,
    read_stream,
    scans,
    write_stream,
)


def test_csr_round_trip(tmp_path: Path) -> None:
    path = tmp_path / "lidar.npz"
    stream = Stream(
        t=np.array([0.0, 0.1, 0.2]),
        offsets=np.array([0, 1, 1, 2], dtype=np.int64),
        z=np.array([[1.0, 2.0, 3.0], [2.0, 1.0, 4.0]]),
        R=np.broadcast_to(np.eye(3), (2, 3, 3)),
        kind="pos3",
    )
    write_stream(path, stream)
    loaded = read_stream(path)
    assert loaded.kind == "pos3"
    np.testing.assert_array_equal(loaded.t, stream.t)
    np.testing.assert_array_equal(loaded.offsets, stream.offsets)
    np.testing.assert_array_equal(loaded.z, stream.z)
    np.testing.assert_array_equal(loaded.R, stream.R)


def test_rejects_nonmonotonic_stream_time(tmp_path: Path) -> None:
    path = tmp_path / "radar.npz"
    np.savez(
        path,
        t=np.array([0.1, 0.0]),
        offsets=np.array([0, 1, 1], dtype=np.int64),
        z=np.zeros((1, 4)),
        R=np.eye(4)[None],
        kind="radar",
    )
    with pytest.raises(StreamSchemaError, match=r"radar\.npz: t must be monotonic"):
        read_stream(path)


@pytest.mark.data
def test_mavic3_stream_schema_and_time() -> None:
    sequence = Path("data/streams/mavic3")
    if not sequence.is_dir():
        pytest.skip("Mavic3 streams are missing")
    for sensor in ("lidar", "radar"):
        stream = read_stream(sequence / f"{sensor}.npz")
        assert stream.kind == "pos3"
        assert stream.t.size > 0
    t, _ = read_ground_truth(sequence / "gt.npz")
    assert t.size > 0
    calib = json.loads((sequence / "calib.json").read_text())
    T_SB = np.array(calib["lidar"]["T_SB"])
    np.testing.assert_allclose(T_SB[:3, :3] @ T_SB[:3, :3].T, np.eye(3), atol=1e-9)
    np.testing.assert_array_equal(T_SB[3], [0, 0, 0, 1])
    # A clutter-dominated fit had an RMS of 0.54 m; the tuned fit is near 0.06 m.
    assert calib["lidar"]["source"]["rms_residual_m"] < 0.15
    assert calib["radar"]["source"]["rms_residual_m"] < 0.5
    camera = np.array(calib["camera"]["T_SB"])
    np.testing.assert_allclose(camera[:3, :3] @ camera[:3, :3].T, np.eye(3), atol=1e-9)
    assert calib["camera"]["source"]["rms_bearing_deg"] < 1.0
    if (sequence / "camera.npz").exists():
        camera_stream = read_stream(sequence / "camera.npz")
        assert camera_stream.kind == "pixel" and camera_stream.score is not None


def test_scans_merge_in_time_order_and_keep_empty_scans() -> None:
    lidar = Stream(
        np.array([0.0, 0.1]),
        np.array([0, 0, 1], dtype=np.int64),
        np.ones((1, 3)),
        np.eye(3)[None],
        "pos3",
    )
    radar = Stream(
        np.array([0.0]),
        np.array([0, 1], dtype=np.int64),
        np.ones((1, 3)),
        np.eye(3)[None],
        "pos3",
    )
    merged = list(
        scans({"lidar": lidar, "radar": radar}, {"lidar": 0.0, "radar": 0.05})
    )
    assert [(t, sensor, len(group)) for t, sensor, group in merged] == [
        (0.0, "lidar", 0),
        (0.05, "radar", 1),
        (0.1, "lidar", 1),
    ]
