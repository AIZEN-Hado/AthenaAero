import math

import pytest
import torch
from hypothesis import given
from hypothesis import strategies as st

from athena.ekf import innovation
from athena.models import sensor_model
from athena.types import CameraIntrinsics


@pytest.mark.parametrize("kind", ["pos3", "radar", "pixel"])
@given(st.floats(2, 20), st.floats(-10, 10), st.floats(4, 30), st.floats(-5, 5))
def test_jacobian_matches_central_differences(
    kind: str, forward: float, lateral: float, depth: float, speed: float
) -> None:
    x = torch.tensor([forward, lateral, depth, speed, -1.5, 2], dtype=torch.float64)
    rotation = x.new_tensor([[0, -1, 0], [1, 0, 0], [0, 0, 1]])
    transform = rotation, x.new_tensor([0.3, -0.4, 0.5])
    intrinsics = CameraIntrinsics(
        0.7, 650, 600, 320, 240, -0.2, 0.03, 0.002, -0.005, 640, 480
    )
    model = sensor_model(kind, transform, intrinsics)
    step = 1e-5
    perturbation = torch.eye(6, dtype=torch.float64) * step
    numerical = (model.h(x + perturbation) - model.h(x - perturbation)).mT / (2 * step)
    z = model.h(x)
    _, H, _ = innovation(
        x, torch.eye(6, dtype=x.dtype), z, torch.eye(len(z), dtype=x.dtype), model
    )
    relative_error = torch.linalg.matrix_norm(H - numerical) / torch.linalg.matrix_norm(
        numerical
    )
    assert relative_error <= 1e-6


def test_radar_residual_wraps_angles_only() -> None:
    identity = torch.eye(3, dtype=torch.float64)
    model = sensor_model("radar", (identity, identity.new_zeros(3)))
    z = identity.new_tensor([20, -math.pi, -math.pi + 0.02, -10])
    expected = identity.new_tensor([10, 0, math.pi - 0.01, 10])
    torch.testing.assert_close(
        model.residual(z, expected), z.new_tensor([10, math.pi, 0.03, -20])
    )


@pytest.mark.parametrize("kind", ["pos3", "radar"])
def test_initiation_inverse_recovers_position_in_body_frame(kind: str) -> None:
    x = torch.tensor([4, 3, 5, -2, 2, 0], dtype=torch.float64)
    rotation = x.new_tensor([[0, 0, 1], [-1, 0, 0], [0, -1, 0]])
    model = sensor_model(kind, (rotation, x.new_tensor([1, -2, 3])))
    assert model.position is not None
    torch.testing.assert_close(model.position(model.h(x)), x[:3])
