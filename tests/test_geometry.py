import math

import torch
from hypothesis import given
from hypothesis import strategies as st

from athena.geometry import (
    cartesian_to_spherical,
    compose,
    inverse,
    omni_project,
    omni_ray,
    spherical_to_cartesian,
    transform_points,
)
from athena.types import CameraIntrinsics


@given(st.floats(-math.pi, math.pi), st.floats(-5, 5))
def test_se3_compose_and_inverse(angle: float, displacement: float) -> None:
    cosine, sine = math.cos(angle), math.sin(angle)
    rotation = torch.tensor(
        [[cosine, -sine, 0], [sine, cosine, 0], [0, 0, 1]], dtype=torch.float64
    )
    left = rotation, rotation.new_tensor([displacement, 2, -3])
    right_rotation = rotation.new_tensor([[1, 0, 0], [0, 0, -1], [0, 1, 0]])
    right = right_rotation, rotation.new_tensor([1, -2, displacement])
    points = rotation.new_tensor([[1, 2, 3], [-3, 2, 1]])
    torch.testing.assert_close(
        transform_points(compose(left, right), points),
        transform_points(left, transform_points(right, points)),
    )
    torch.testing.assert_close(
        transform_points(inverse(left), transform_points(left, points)), points
    )


@given(st.floats(0.5, 50), st.floats(-math.pi, math.pi), st.floats(-1.4, 1.4))
def test_spherical_round_trip(
    distance: float, azimuth: float, elevation: float
) -> None:
    spherical = torch.tensor([distance, azimuth, elevation], dtype=torch.float64)
    points = spherical_to_cartesian(spherical)
    torch.testing.assert_close(
        spherical_to_cartesian(cartesian_to_spherical(points)), points
    )


@given(st.floats(-3, 3), st.floats(-3, 3), st.floats(1, 20))
def test_omni_pinhole_limit(horizontal: float, vertical: float, depth: float) -> None:
    intrinsics = CameraIntrinsics(0, 700, 600, 320, 240, 0, 0, 0, 0, 640, 480)
    point = torch.tensor([horizontal, vertical, depth], dtype=torch.float64)
    expected = point.new_tensor(
        [700 * horizontal / depth + 320, 600 * vertical / depth + 240]
    )
    torch.testing.assert_close(omni_project(point, intrinsics), expected)


@given(st.floats(-1, 1), st.floats(-1, 1), st.floats(0.1, 100))
def test_omni_ray_is_scale_invariant(
    horizontal: float, vertical: float, scale: float
) -> None:
    intrinsics = CameraIntrinsics(
        2.9, 700, 600, 320, 240, -0.35, 0.34, 0.001, -0.002, 640, 480
    )
    points = torch.tensor([[horizontal, vertical, 2], [0, 0, 1]], dtype=torch.float64)
    pixels = omni_project(points, intrinsics)
    torch.testing.assert_close(omni_project(points * scale, intrinsics), pixels)
    torch.testing.assert_close(
        omni_ray(pixels, intrinsics), points / points.norm(dim=-1, keepdim=True)
    )
