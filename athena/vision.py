from collections.abc import Sequence
from pathlib import Path
from typing import Protocol, cast

import numpy as np
import onnxruntime as ort  # pyright: ignore[reportMissingTypeStubs]
import torch
from matplotlib.image import imread
from numpy.typing import NDArray
from scipy.special import expit
from torch.nn.functional import interpolate

from athena.config import CameraConfig
from athena.data.mmaud import timed_paths
from athena.data.streams import Stream


class _ModelValue(Protocol):
    name: str
    type: str
    shape: list[int | str | None]


_PixelDetections = tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float32]]


def _image_tensor(
    path: Path, width: int, height: int, resolution: tuple[int, int]
) -> NDArray[np.float32]:
    image = imread(path, format="png")  # pyright: ignore[reportUnknownVariableType]
    if (
        image.ndim != 3
        or image.shape[0] != height
        or image.shape[1] not in (width, 2 * width)
        or image.shape[2] not in (3, 4)
    ):
        raise ValueError(f"{path}: expected a left fisheye or side-by-side stereo PNG")
    rgb = torch.tensor(image[:, :width, :3], dtype=torch.float32)
    resized = interpolate(
        rgb.permute(2, 0, 1)[None],
        size=resolution,
        mode="bilinear",
        align_corners=False,
    )
    mean = torch.tensor([0.485, 0.456, 0.406])[None, :, None, None]
    std = torch.tensor([0.229, 0.224, 0.225])[None, :, None, None]
    return (resized - mean).div(std).numpy()


def _pixels(
    boxes: NDArray[np.float32],
    logits: NDArray[np.float32],
    width: int,
    height: int,
    config: CameraConfig,
) -> _PixelDetections:
    if (
        boxes.ndim != 3
        or boxes.shape[0] != 1
        or boxes.shape[2] != 4
        or logits.shape != (1, boxes.shape[1], 2)
        or not np.isfinite(boxes).all()
        or not np.isfinite(logits).all()
    ):
        raise ValueError("Expected finite RF-DETR boxes and single-class logits")
    # The custom export uses class 0 for drone detection and the last slot for background.
    scores = expit(logits[0, :, 0]).astype(np.float32)
    keep = np.flatnonzero(scores > config.score_min)
    keep = keep[np.argsort(-scores[keep], kind="stable")]
    pixels = boxes[0, keep].astype(np.float64) * np.tile([width, height], 2)
    centres, sizes = pixels[:, :2], pixels[:, 2:]
    if np.any(sizes <= 0.0):
        raise ValueError("RF-DETR returned a detection with a nonpositive box size")
    covariance = ((config.kappa * sizes) ** 2)[:, :, None] * np.eye(2)
    return centres, covariance, scores[keep]


def camera_stream(
    model: Path, frames: list[Path], width: int, height: int, config: CameraConfig
) -> Stream:
    times, frames = timed_paths(frames)
    options = ort.SessionOptions()  # pyright: ignore[reportUnknownMemberType, reportUnknownVariableType]
    options.intra_op_num_threads = 2
    options.inter_op_num_threads = 1
    session = ort.InferenceSession(
        str(model),
        sess_options=options,  # pyright: ignore[reportUnknownArgumentType]
        providers=["CPUExecutionProvider"],
    )
    inputs = cast(Sequence[_ModelValue], session.get_inputs())  # pyright: ignore[reportUnknownMemberType]
    if len(inputs) != 1:
        raise ValueError("Expected one RF-DETR image input")
    image_input = inputs[0]
    shape = image_input.shape
    if (
        image_input.type != "tensor(float)"
        or len(shape) != 4
        or shape[:2] != [1, 3]
        or not all(isinstance(size, int) and size > 0 for size in shape[2:])
    ):
        raise ValueError(
            "Expected a float32 RF-DETR input with static shape (1, 3, H, W)"
        )
    names = ["dets", "labels"]
    outputs = cast(Sequence[_ModelValue], session.get_outputs())  # pyright: ignore[reportUnknownMemberType]
    if not set(names).issubset(output.name for output in outputs):
        raise ValueError("Expected RF-DETR dets and labels outputs")
    resolution = cast(tuple[int, int], tuple(shape[2:]))
    detections: list[_PixelDetections] = []
    for frame in frames:
        feed = {image_input.name: _image_tensor(frame, width, height, resolution)}
        boxes, logits = cast(
            Sequence[NDArray[np.float32]],
            session.run(names, feed),  # pyright: ignore[reportUnknownMemberType]
        )
        detections.append(_pixels(boxes, logits, width, height, config))
    return Stream(
        times,
        np.r_[0, np.cumsum([len(z) for z, _, _ in detections], dtype=np.int64)],
        np.concatenate([z for z, _, _ in detections]),
        np.concatenate([R for _, R, _ in detections]),
        "pixel",
        np.concatenate([score for _, _, score in detections]),
    )
