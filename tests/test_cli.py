import json
import shutil
from pathlib import Path

import numpy as np
import pytest

from athena.cli import main
from athena.config import load_config
from athena.data.streams import Stream, write_stream
from athena.sim import simulate


def _write_sequence(root: Path, T_SB: list[list[float]] | None) -> None:
    scenario = simulate(load_config())
    lidar = [scan for scan in scenario.scans if scan[1] == "lidar"]
    counts = [len(group) for _, _, group in lidar]
    stream = Stream(
        np.array([t for t, _, _ in lidar]),
        np.concatenate(([0], np.cumsum(counts))).astype(np.int64),
        np.array([m.z for _, _, group in lidar for m in group]),
        np.array([m.R for _, _, group in lidar for m in group]),
        "pos3",
    )
    sequence = root / "data/streams/sim"
    sequence.mkdir(parents=True)
    write_stream(sequence / "lidar.npz", stream)
    np.savez(sequence / "gt.npz", t=scenario.t, p=scenario.p)
    calib = {"lidar": {"T_SB": T_SB, "source": {"time_offset_s": 0.0}}}
    (sequence / "calib.json").write_text(json.dumps(calib))
    shutil.copy("athena.toml", root / "athena.toml")


def test_track_align_and_eval_write_a_complete_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    _write_sequence(tmp_path, np.eye(4).tolist())
    monkeypatch.chdir(tmp_path)
    main(["track", "--seq", "sim", "--sensors", "lidar", "--name", "lidar"])
    run = capsys.readouterr().out.splitlines()[-1]
    main(["align", run])
    main(["eval", run])

    alignment = json.loads((Path(run) / "align.json").read_text())
    metrics = json.loads((Path(run) / "metrics.json").read_text())
    # B is W, so the identity stays in force and its residual is reported.
    assert alignment["R"] == np.eye(3).tolist()
    assert alignment["rms_residual_m"] < 0.3
    assert metrics["rmse_m"] < 0.15 and metrics["id_switches"] == 0
    assert {"coverage", "false_tracks_per_min", "nees", "p99_ms"} <= metrics.keys()


def test_track_refuses_a_sensor_without_a_verified_extrinsic(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _write_sequence(tmp_path, None)
    monkeypatch.chdir(tmp_path)
    with pytest.raises(ValueError, match="ADR-025"):
        main(["track", "--seq", "sim", "--sensors", "lidar"])
