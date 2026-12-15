from collections import deque
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray
from torch import Tensor


@dataclass(frozen=True, slots=True)
class Measurement:
    t: float
    sensor: str
    kind: str
    z: NDArray[np.float64]
    R: NDArray[np.float64]


Scan = tuple[float, str, list[Measurement]]
Estimate = tuple[float, int, Tensor, Tensor]


@dataclass(slots=True)
class Track:
    id: int
    x: Tensor
    P: Tensor
    t: float
    t_update: float
    t_position: float
    hits: deque[bool]
    confirmed: bool
    sensors: set[str]


@dataclass(frozen=True, slots=True)
class CameraIntrinsics:
    xi: float
    fx: float
    fy: float
    cx: float
    cy: float
    k1: float
    k2: float
    p1: float
    p2: float
    width: int
    height: int
