import numpy as np
from hypothesis import given
from hypothesis import strategies as st
from scipy.spatial.transform import Rotation

from athena.align import (
    fixed_rotation_fit,
    interpolate,
    robust_rotation,
    robust_umeyama,
    time_offset,
    umeyama,
)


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


def test_time_offset_recovers_an_injected_offset() -> None:
    rng = np.random.default_rng(2)
    gt_t = np.arange(0, 60, 0.2)
    gt_p = np.c_[10 * np.cos(gt_t / 7), 8 * np.sin(gt_t / 5), 3 + np.sin(gt_t / 3)]
    R = Rotation.random(random_state=rng).as_matrix()
    t = np.array([1.0, -2.0, 0.5])
    times = np.arange(5, 55, 0.1)
    truth = interpolate(gt_t, gt_p, times + 0.13)
    source = (truth - t) @ R + rng.normal(scale=0.02, size=truth.shape)
    # PLAN M6: synthetic recovery error within 5 ms.
    assert abs(time_offset(source, times, gt_t, gt_p, 0.5) - 0.13) <= 0.005


def test_robust_rotation_recovers_bearings_among_clutter() -> None:
    rng = np.random.default_rng(6)
    R = Rotation.random(random_state=rng).as_matrix()
    world = rng.normal(size=(40, 3))
    world /= np.linalg.norm(world, axis=1, keepdims=True)
    camera = world @ R.T + rng.normal(scale=1e-3, size=world.shape)
    clutter = rng.normal(size=(80, 3))
    source = np.concatenate((world, np.repeat(world, 2, axis=0)))
    target = np.concatenate(
        (camera, clutter / np.linalg.norm(clutter, axis=1, keepdims=True))
    )
    frame = np.concatenate((np.arange(40), np.repeat(np.arange(40), 2)))

    R_fit, inliers = robust_rotation(source, target, frame, np.radians(0.5))

    assert np.array_equal(np.sort(inliers), np.arange(40))
    np.testing.assert_allclose(R_fit, R, atol=2e-3)


def test_fixed_rotation_fit_recovers_translation_and_offset_among_clutter() -> None:
    rng = np.random.default_rng(7)
    R = Rotation.random(random_state=rng).as_matrix()
    t = np.array([0.5, -1.0, 0.3])
    gt_t = np.arange(0, 40, 0.2)
    gt_p = np.c_[9 * np.cos(gt_t / 6), 7 * np.sin(gt_t / 4), 4 + np.sin(gt_t / 3)]
    times = np.arange(3, 37, 0.1)
    truth = interpolate(gt_t, gt_p, times + 0.12)
    observed = (truth - t) @ R + rng.normal(scale=0.03, size=truth.shape)
    clutter = rng.uniform(-10, 10, truth.shape)
    frame = np.r_[np.arange(len(times)), np.arange(len(times))]

    t_fit, delta, inliers = fixed_rotation_fit(
        np.r_[observed, clutter], frame, np.r_[times, times], gt_t, gt_p, R, 0.5, 0.5
    )

    np.testing.assert_allclose(t_fit, t, atol=0.02)
    assert abs(delta - 0.12) <= 0.01
    assert len(inliers) > 0.95 * len(times)
