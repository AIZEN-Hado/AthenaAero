from functools import partial
from typing import cast

import torch
from torch import Tensor
from torch.func import jacfwd, vmap

from athena.types import CameraIntrinsics

Transform = tuple[Tensor, Tensor]


def transform_points(transform: Transform, points: Tensor) -> Tensor:
    rotation, translation = transform
    return points @ rotation.mT + translation


def compose(left: Transform, right: Transform) -> Transform:
    return left[0] @ right[0], transform_points(left, right[1])


def inverse(transform: Transform) -> Transform:
    rotation, translation = transform
    return rotation.mT, -(rotation.mT @ translation)


def cartesian_to_spherical(points: Tensor) -> Tensor:
    forward, lateral, vertical = points.unbind(-1)
    distance = points.square().sum(-1).sqrt()
    return torch.stack(
        (distance, torch.atan2(lateral, forward), torch.asin(vertical / distance)),
        dim=-1,
    )


def spherical_to_cartesian(spherical: Tensor) -> Tensor:
    distance, azimuth, elevation = spherical.unbind(-1)
    horizontal = distance * torch.cos(elevation)
    return torch.stack(
        (
            horizontal * torch.cos(azimuth),
            horizontal * torch.sin(azimuth),
            distance * torch.sin(elevation),
        ),
        dim=-1,
    )


def _radtan(normalized: Tensor, intrinsics: CameraIntrinsics) -> Tensor:
    horizontal, vertical = normalized.unbind(-1)
    radius_sq = normalized.square().sum(-1)
    radial = 1 + intrinsics.k1 * radius_sq + intrinsics.k2 * radius_sq.square()
    cross = 2 * horizontal * vertical
    tangential = torch.stack(
        (
            intrinsics.p1 * cross
            + intrinsics.p2 * (radius_sq + 2 * horizontal.square()),
            intrinsics.p1 * (radius_sq + 2 * vertical.square()) + intrinsics.p2 * cross,
        ),
        dim=-1,
    )
    return normalized * radial.unsqueeze(-1) + tangential


def omni_project(points: Tensor, intrinsics: CameraIntrinsics) -> Tensor:
    distance = points.square().sum(-1, keepdim=True).sqrt()
    denominator = points[..., 2:3] + intrinsics.xi * distance
    distorted = _radtan(points[..., :2] / denominator, intrinsics)
    focal = points.new_tensor((intrinsics.fx, intrinsics.fy))
    center = points.new_tensor((intrinsics.cx, intrinsics.cy))
    return distorted * focal + center


def omni_ray(pixels: Tensor, intrinsics: CameraIntrinsics) -> Tensor:
    focal = pixels.new_tensor((intrinsics.fx, intrinsics.fy))
    center = pixels.new_tensor((intrinsics.cx, intrinsics.cy))
    distorted = ((pixels - center) / focal).reshape(-1, 2)
    undistorted = distorted
    distortion = partial(_radtan, intrinsics=intrinsics)
    derivative = vmap(jacfwd(distortion))
    for _ in range(10):
        error = (distortion(undistorted) - distorted).unsqueeze(-1)
        step = cast(Tensor, torch.linalg.solve(derivative(undistorted), error))  # pyright: ignore[reportUnknownMemberType]
        undistorted = undistorted - step.squeeze(-1)
    if not torch.allclose(distortion(undistorted), distorted):
        raise ValueError("Camera distortion inverse did not converge")
    radius_sq = undistorted.square().sum(-1, keepdim=True)
    discriminant = 1 + (1 - intrinsics.xi**2) * radius_sq
    if (discriminant < 0).any():
        raise ValueError("Pixel lies outside the unified projection domain")
    # The positive root lifts the normalized image point onto the visible sphere branch.
    scale = (intrinsics.xi + discriminant.sqrt()) / (1 + radius_sq)
    return torch.cat((scale * undistorted, scale - intrinsics.xi), dim=-1).reshape(
        *pixels.shape[:-1], 3
    )
