import numpy as np
import torch
from hypothesis import given
from hypothesis import strategies as st

from athena.ekf import innovation, nis, predict, update
from athena.models import sensor_model


def test_ekf_matches_closed_form_linear_kalman_filter() -> None:
    x = np.array([2.0, -1.0, 4.0, 0.5, 1.0, -1.5])
    P = np.diag([1.0, 2.0, 0.5, 0.2, 0.3, 0.4])
    z = np.array([2.6, 1.0, 3.25])
    R = np.diag([0.1, 0.2, 0.3])
    identity = np.eye(3)
    F = np.eye(6)
    F[:3, 3:] = 0.5 * identity
    Q = 2 * np.kron([[1 / 24, 1 / 8], [1 / 8, 0.5]], identity)
    x_prior = F @ x
    P_prior = F @ P @ F.T + Q
    y_expected = z - x_prior[:3]
    S_expected = P_prior[:3, :3] + R
    gain = np.linalg.solve(S_expected, P_prior[:3, :]).T

    x_pred, P_pred = predict(torch.from_numpy(x), torch.from_numpy(P), 0.5, 2.0)
    model = sensor_model("pos3", (torch.from_numpy(identity), x_pred.new_zeros(3)))
    z_tensor, R_tensor = torch.from_numpy(z), torch.from_numpy(R)
    y, H, S = innovation(x_pred, P_pred, z_tensor, R_tensor, model)
    x_post, P_post = update(x_pred, P_pred, y, H, R_tensor, S)

    np.testing.assert_allclose(x_pred.numpy(), x_prior)
    np.testing.assert_allclose(P_pred.numpy(), P_prior)
    np.testing.assert_allclose(
        nis(y, S).item(), y_expected @ np.linalg.solve(S_expected, y_expected)
    )
    np.testing.assert_allclose(x_post.numpy(), x_prior + gain @ y_expected)
    np.testing.assert_allclose(P_post.numpy(), P_prior - gain @ S_expected @ gain.T)


@given(
    st.lists(st.floats(-2, 2), min_size=36, max_size=36),
    st.floats(0, 2),
    st.floats(0, 8),
)
def test_ekf_covariance_stays_symmetric_positive_definite(
    factors: list[float], delta: float, q: float
) -> None:
    factor = torch.tensor(factors, dtype=torch.float64).reshape(6, 6)
    P = factor @ factor.mT + 0.01 * torch.eye(6, dtype=torch.float64)
    x = factor.new_tensor([8, 2, 4, 0.5, -0.5, 1])
    x, P = predict(x, P, delta, q)
    transform = torch.eye(3, dtype=torch.float64), x.new_zeros(3)
    model = sensor_model("radar", transform)
    z = model.h(x) + x.new_tensor([0.1, 0.02, -0.03, 0.01])
    R = torch.diag(x.new_tensor([0.09, 0.0004, 0.0016, 0.04]))
    y, H, S = innovation(x, P, z, R, model)
    _, P = update(x, P, y, H, R, S)
    torch.testing.assert_close(P, P.mT)
    assert torch.linalg.cholesky_ex(P).info.item() == 0
