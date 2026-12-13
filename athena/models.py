from collections.abc import Callable
from dataclasses import dataclass
from functools import partial

import torch
from torch import Tensor

from athena.geometry import (
    Transform,
    cartesian_to_spherical,
    inverse,
    omni_project,
    spherical_to_cartesian,
    transform_points,
)
from athena.types import CameraIntrinsics

Observation = Callable[[Tensor], Tensor]
Residual = Callable[[Tensor, Tensor], Tensor]


@dataclass(frozen=True, slots=True)
class SensorModel:
    h: Observation
    residual: Residual
    position: Observation | None


def motion(delta: float, q: float) -> tuple[Tensor, Tensor]:
    identity = torch.eye(3, dtype=torch.float64)
    transition = identity.new_tensor(((1, delta), (0, 1)))
    acceleration = identity.new_tensor(
        ((delta**3 / 3, delta**2 / 2), (delta**2 / 2, delta))
    )
    return torch.kron(transition, identity), q * torch.kron(acceleration, identity)


def _pos3(x: Tensor, transform: Transform) -> Tensor:
    return transform_points(transform, x[..., :3])


def _radar(x: Tensor, transform: Transform) -> Tensor:
    position = _pos3(x, transform)
    spherical = cartesian_to_spherical(position)
    velocity = x[..., 3:] @ transform[0].mT
    range_rate = (position * velocity).sum(-1, keepdim=True) / spherical[..., :1]
    return torch.cat((spherical, range_rate), dim=-1)


def _pixel(x: Tensor, transform: Transform, intrinsics: CameraIntrinsics) -> Tensor:
    return omni_project(_pos3(x, transform), intrinsics)


def _difference(z: Tensor, expected: Tensor) -> Tensor:
    return z - expected


def _radar_residual(z: Tensor, expected: Tensor) -> Tensor:
    y = z - expected
    angles = torch.pi - torch.remainder(torch.pi - y[..., 1:3], 2 * torch.pi)
    return torch.cat((y[..., :1], angles, y[..., 3:]), dim=-1)


def _radar_position(z: Tensor, transform: Transform) -> Tensor:
    return transform_points(transform, spherical_to_cartesian(z[..., :3]))


def sensor_model(
    kind: str, transform: Transform, intrinsics: CameraIntrinsics | None = None
) -> SensorModel:
    body_from_sensor = inverse(transform)
    registry = {
        "pos3": SensorModel(
            partial(_pos3, transform=transform),
            _difference,
            partial(transform_points, body_from_sensor),
        ),
        "radar": SensorModel(
            partial(_radar, transform=transform),
            _radar_residual,
            partial(_radar_position, transform=body_from_sensor),
        ),
    }
    if intrinsics is not None:
        registry["pixel"] = SensorModel(
            partial(_pixel, transform=transform, intrinsics=intrinsics),
            _difference,
            None,
        )
    if kind == "pixel" and intrinsics is None:
        raise ValueError("Pixel observations require camera intrinsics")
    return registry[kind]
