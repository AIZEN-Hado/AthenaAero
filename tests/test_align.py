import numpy as np
from hypothesis import given
from hypothesis import strategies as st
from scipy.spatial.transform import Rotation

from athena.align import robust_umeyama, umeyama


@given(st.integers(0, 2**32 - 1))
def test_umeyama_recovers_a_random_se3(seed: int) -> None:
    rng = np.random.default_rng(seed)
    R = Rotation.random(random_state=rng).as_matrix()
    t = rng.uniform(-10, 10, 3)
    source = rng.uniform(-20, 20, (12, 3))
    R_fit, t_fit = umeyama(source, source @ R.T + t)
    np.testing.assert_allclose(R_fit, R, atol=1e-9)
    np.testing.assert_allclose(t_fit, t, atol=1e-8)


def test_robust_umeyama_ignores_clutter_and_keeps_one_pair_per_frame() -> None:
    rng = np.random.default_rng(4)
    R = Rotation.random(random_state=rng).as_matrix()
    t = np.array([3.0, -1.0, 2.0])
    truth = rng.uniform(-15, 15, (60, 3))
    observed = (truth - t) @ R + rng.normal(scale=0.05, size=truth.shape)
    clutter = rng.uniform(-15, 15, (120, 3))
    source = np.concatenate((observed, clutter))
    target = np.concatenate((truth, np.repeat(truth, 2, axis=0)))
    frame = np.concatenate((np.arange(60), np.repeat(np.arange(60), 2)))

    R_fit, t_fit, inliers = robust_umeyama(source, target, frame, inlier_m=0.5)

    assert np.array_equal(np.sort(inliers), np.arange(60))
    np.testing.assert_allclose(R_fit, R, atol=0.01)
    np.testing.assert_allclose(t_fit, t, atol=0.05)
