from typing import cast

import torch
from torch import Tensor
from torch.func import jacfwd, vmap

from athena.models import SensorModel, motion


def predict(x: Tensor, P: Tensor, delta: float, q: float) -> tuple[Tensor, Tensor]:
    F, Q = motion(delta, q)
    return F @ x, F @ P @ F.mT + Q


def innovation(
    x: Tensor, P: Tensor, z: Tensor, R: Tensor, model: SensorModel
) -> tuple[Tensor, Tensor, Tensor]:
    """Broadcasts the leading dimensions of `x, P` against those of `z, R`."""
    # One vmapped Jacobian per call; per-pair jacfwd set-up dominated tracker time.
    flat = x.reshape(-1, x.shape[-1])
    H = cast(Tensor, vmap(jacfwd(model.h))(flat)).reshape(
        *x.shape[:-1], -1, x.shape[-1]
    )
    y = model.residual(z, model.h(x))
    S = H @ P @ H.mT + R
    return y, H, S


def nis(y: Tensor, S: Tensor) -> Tensor:
    return (y * cast(Tensor, torch.linalg.solve(S, y))).sum(-1)  # pyright: ignore[reportUnknownMemberType]


def update(
    x: Tensor, P: Tensor, y: Tensor, H: Tensor, R: Tensor, S: Tensor
) -> tuple[Tensor, Tensor]:
    K = cast(Tensor, torch.linalg.solve(S, H @ P)).mT  # pyright: ignore[reportUnknownMemberType]
    residual_transform = torch.eye(x.numel(), dtype=x.dtype, device=x.device) - K @ H
    covariance = residual_transform @ P @ residual_transform.mT + K @ R @ K.mT
    return x + K @ y, (covariance + covariance.mT) / 2
