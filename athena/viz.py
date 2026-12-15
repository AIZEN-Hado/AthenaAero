import json
import socket
from io import BytesIO
from pathlib import Path
from typing import cast

import numpy as np
import rerun as rr
import rerun.blueprint as rrb
from matplotlib import colormaps
from matplotlib.animation import FuncAnimation, PillowWriter
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from mpl_toolkits.mplot3d import Axes3D  # pyright: ignore[reportMissingTypeStubs]
from mpl_toolkits.mplot3d.art3d import Line3D  # pyright: ignore[reportMissingTypeStubs]
from numpy.typing import NDArray
from PIL import Image


def replay(run_directory: Path, *, viewer_gif: bool = False) -> Path:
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
    title = f"{metadata['seq']} · {' + '.join(metadata['sensors'])}"
    centre = np.zeros(3)
    span = 1.0
    if len(positions):
        low, high = positions.min(axis=0), positions.max(axis=0)
        centre = (low + high) / 2
        span = max(float(np.linalg.norm(high - low)), span)
    view = rrb.Spatial3DView(
        origin="/world",
        name=title,
        eye_controls=rrb.EyeControls3D(
            position=centre + span * np.array([0.57, -0.65, 0.49]),
            look_target=centre,
            eye_up=[0.0, 0.0, 1.0],
        ),
        line_grid=rrb.LineGrid3D(spacing=5.0),
        defaults=[rr.Points3D.from_fields(radii=rr.Radius.ui_points(3.5))],
        time_ranges=rrb.VisibleTimeRange(
            "elapsed",
            start=rrb.TimeRangeBoundary.cursor_relative(seconds=-1.0),
            end=rrb.TimeRangeBoundary.cursor_relative(),
        ),
    )
    recording = rr.RecordingStream("AthenaAero")
    recording.save(run_directory / "replay.rrd", default_blueprint=rrb.Blueprint(view))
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
    if viewer_gif:
        return _capture_viewer(
            run_directory, frame_times if len(times) else frame_times[:1]
        )
    return output


def _capture_viewer(run_directory: Path, frame_times: NDArray[np.float64]) -> Path:
    with socket.socket() as endpoint:
        endpoint.bind(("127.0.0.1", 0))
        port = endpoint.getsockname()[1]
    frames: list[Image.Image] = []
    with rr.Viewer.spawn(
        headless=True,
        port=port,
        hide_welcome_screen=True,
        extra_args=["--bind", "127.0.0.1", "--window-size", "900x570"],
    ) as viewer:
        viewer.open(str((run_directory / "replay.rrd").resolve()))
        (view,) = viewer.get_state().views
        for elapsed in frame_times:
            if len(frame_times) > 1:
                viewer.set_time("elapsed", duration=float(elapsed), play_state="paused")
            with Image.open(BytesIO(viewer.take_screenshot(view.view_id))) as frame:
                frames.append(frame.convert("RGB"))
    output = run_directory / "replay-viewer.gif"
    frames[0].save(output, save_all=True, append_images=frames[1:], duration=80, loop=0)
    return output
