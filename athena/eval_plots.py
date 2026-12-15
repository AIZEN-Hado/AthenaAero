from pathlib import Path
from typing import cast

import numpy as np
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from numpy.typing import NDArray


def plot_trajectory(
    output: Path,
    times: NDArray[np.float64],
    track_ids: NDArray[np.int64],
    positions: NDArray[np.float64],
    gt_times: NDArray[np.float64],
    gt_positions: NDArray[np.float64],
    eval_start: float,
) -> None:
    truth = gt_times >= eval_start
    keep = (times >= eval_start) & (times <= gt_times[-1])
    elapsed = times[keep] - eval_start
    estimates = positions[keep]
    figure = Figure(figsize=(9, 6), layout="constrained")
    panels = cast(tuple[Axes, Axes, Axes], figure.subplots(3, 1, sharex=True))
    for axis, (panel, label) in enumerate(zip(panels, ("x", "y", "z"), strict=True)):
        panel.scatter(  # pyright: ignore[reportUnknownMemberType]
            elapsed,
            estimates[:, axis],
            c=track_ids[keep] % 20,
            cmap="tab20",
            vmin=0,
            vmax=19,
            s=4,
            alpha=0.55,
        )
        panel.plot(  # pyright: ignore[reportUnknownMemberType]
            gt_times[truth] - eval_start,
            gt_positions[truth, axis],
            color="black",
            linewidth=1.4,
            label="Leica ground truth",
        )
        panel.set_ylabel(f"{label} (m)")  # pyright: ignore[reportUnknownMemberType]
        panel.grid(axis="y", alpha=0.2)  # pyright: ignore[reportUnknownMemberType]
    panels[0].set_title("Confirmed tracks and ground truth on the eval split")  # pyright: ignore[reportUnknownMemberType]
    panels[0].legend(loc="upper right")  # pyright: ignore[reportUnknownMemberType]
    panels[-1].set_xlabel("Time since eval split start (s)")  # pyright: ignore[reportUnknownMemberType]
    output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output, dpi=150)  # pyright: ignore[reportUnknownMemberType]
