import json
from pathlib import Path
from typing import cast

import numpy as np
import rerun as rr
from matplotlib import colormaps
from matplotlib.animation import FuncAnimation, PillowWriter
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from mpl_toolkits.mplot3d import Axes3D  # pyright: ignore[reportMissingTypeStubs]
from mpl_toolkits.mplot3d.art3d import Line3D  # pyright: ignore[reportMissingTypeStubs]
from numpy.typing import NDArray


def replay(run_directory: Path) -> Path:
    metadata = json.loads((run_directory / "run.json").read_text())
    with np.load(run_directory / "estimates.npz") as estimates:
        times: NDArray[np.float64] = estimates["t"]
        track_ids: NDArray[np.int64] = estimates["track_id"]
        positions: NDArray[np.float64] = estimates["x"][:, :3]
        scan_times: NDArray[np.float64] = estimates["scan_t"]
    if not len(scan_times):
        raise ValueError(f"{run_directory}: replay requires at least one scan")

    times = times - scan_times[0]
    scan_times = scan_times - scan_times[0]
    duration = float(scan_times[-1])
    recording = rr.RecordingStream("AthenaAero")
    recording.save(run_directory / "replay.rrd")
    recording.log("world", rr.ViewCoordinates.RIGHT_HAND_Z_UP, static=True)

    figure = Figure(figsize=(7, 5))
    FigureCanvasAgg(figure)
    axes = Axes3D(figure, (0.02, 0.03, 0.96, 0.88), auto_add_to_figure=False)
    figure.add_axes(axes)  # pyright: ignore[reportUnknownMemberType]
    axes.set(xlabel="x (m)", ylabel="y (m)", zlabel="z (m)")
    if len(positions):
        axes.auto_scale_xyz(*positions.T)  # pyright: ignore[reportUnknownMemberType]
    else:
        axes.text2D(0.05, 0.9, "No confirmed tracks", transform=axes.transAxes)  # pyright: ignore[reportUnknownMemberType]

    tracks: list[tuple[NDArray[np.float64], NDArray[np.float64], Line3D]] = []
    palette = colormaps["tab20"]
    for index, track_id in enumerate(np.unique(track_ids)):
        mask = track_ids == track_id
        track_times, track_positions = times[mask], positions[mask]
        color = palette(index % palette.N)
        entity = f"world/tracks/{track_id}"
        recording.send_columns(
            entity,
            indexes=[rr.TimeColumn("elapsed", duration=track_times)],
            columns=rr.Points3D.columns(
                positions=track_positions,
                colors=np.broadcast_to(color, (len(track_times), 4)),
            ),
            strict=True,
        )
        expired = cast(
            np.intp, np.searchsorted(scan_times, track_times[-1], side="right")
        )
        if expired < len(scan_times):
            recording.send_columns(
                entity,
                indexes=[
                    rr.TimeColumn("elapsed", duration=scan_times[expired : expired + 1])
                ],
                columns=rr.Clear.columns(is_recursive=[False]),
                strict=True,
            )
        (line,) = axes.plot([], [], [], color=color, marker=".", markersize=2)  # pyright: ignore[reportUnknownMemberType]
        tracks.append((track_times, track_positions, cast(Line3D, line)))
    recording.disconnect()

    title = f"{metadata['seq']} · {' + '.join(metadata['sensors'])}"
    heading = figure.suptitle(title)  # pyright: ignore[reportUnknownMemberType]

    def draw(elapsed: float) -> None:
        heading.set_text(f"{title} · {elapsed:.1f} s")
        for track_times, track_positions, line in tracks:
            end = np.searchsorted(track_times, elapsed, side="right")
            line.set_data_3d(*track_positions[:end].T)  # pyright: ignore[reportUnknownMemberType]

    output = run_directory / "replay.gif"
    frame_times = np.linspace(0, duration, 120 if duration else 1)
    FuncAnimation(figure, draw, frames=frame_times, repeat=False).save(
        output, writer=PillowWriter(fps=12)
    )
    return output
