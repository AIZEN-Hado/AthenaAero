import argparse
import json
import shutil
import sys
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import torch

from athena.config import load_config
from athena.data.streams import Stream, read_stream, scans
from athena.models import SensorModel, sensor_model
from athena.tracker import run


def track(sequence: str, sensors: list[str], name: str) -> Path:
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
        T_SB = torch.tensor(calib[sensor]["T_SB"], dtype=torch.float64)
        models[sensor] = sensor_model(streams[sensor].kind, (T_SB[:3, :3], T_SB[:3, 3]))
        # The fitted clock offset maps sensor time onto GT time; offsets_s adds an injected shift (TRD §7).
        offsets_s[sensor] = calib[sensor]["source"]["time_offset_s"] + getattr(
            config.offsets_s, sensor
        )
    estimates = run(scans(streams, offsets_s), models, config.tracker)

    run_directory = Path("runs") / f"{datetime.now(UTC):%Y%m%dT%H%M%SZ}-{name}"
    run_directory.mkdir(parents=True)
    shutil.copy("athena.toml", run_directory / "config.toml")
    np.savez_compressed(
        run_directory / "estimates.npz",
        t=np.array([t for t, _, _, _ in estimates]),
        track_id=np.array(
            [track_id for _, track_id, _, _ in estimates], dtype=np.int64
        ),
        x=np.array([x.numpy() for _, _, x, _ in estimates]).reshape(-1, 6),
        P=np.array([P.numpy() for _, _, _, P in estimates]).reshape(-1, 6, 6),
    )
    return run_directory


def main(arguments: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="athena")
    commands = parser.add_subparsers(dest="command", required=True)
    track_parser = commands.add_parser("track")
    track_parser.add_argument("--seq", required=True)
    track_parser.add_argument(
        "--sensors", required=True, type=lambda value: value.split(",")
    )
    track_parser.add_argument("--name", default="run")
    options = parser.parse_args(arguments)
    # TRD §12: the run path is the last line of output.
    sys.stdout.write(f"{track(options.seq, options.sensors, options.name)}\n")
