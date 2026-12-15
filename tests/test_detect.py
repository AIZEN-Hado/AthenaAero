import numpy as np

from athena.data.detect import (
    cluster_positions,
    dark_blobs,
    foreground,
    persistent,
    static_voxels,
)


def test_calibration_occupancy_counts_frames_and_clusters_foreground() -> None:
    wall = np.array([[5.0, 5.0, 5.0]])
    drone = np.array([[0.1, 0.0, 0.0], [0.2, 0.0, 0.0], [0.3, 0.0, 0.0]])
    static = static_voxels([wall, wall, drone], voxel_m=0.5, static_frac=0.6)
    remaining = foreground(np.concatenate((wall, drone)), static, voxel_m=0.5)
    np.testing.assert_array_equal(remaining, drone)

    z, R = cluster_positions(remaining, 0.11, 3, 0.05, max_std_m=0.25)
    np.testing.assert_allclose(z, [[0.2, 0.0, 0.0]])
    np.testing.assert_allclose(R, [np.diag([0.0125, 0.0025, 0.0025])])


def test_size_filter_drops_clusters_wider_than_a_drone() -> None:
    pole = np.c_[np.zeros(9), np.zeros(9), np.linspace(0, 1.6, 9)]
    drone = np.array([[5.0, 0.0, 1.0], [5.1, 0.0, 1.0], [5.0, 0.1, 1.0]])
    z, _ = cluster_positions(
        np.concatenate((pole, drone)), 0.25, 3, 0.05, max_std_m=0.25
    )
    np.testing.assert_allclose(z, [drone.mean(axis=0)])


def test_dark_blobs_merge_fragments_on_sky_and_ignore_dark_background() -> None:
    background = np.full((40, 60), 0.8)
    background[:, 50:] = 0.2  # a building edge: dark background, not sky
    image = background.copy()
    image[10, 10:13] = 0.1  # drone arm fragments a few pixels apart
    image[14, 10:13] = 0.1
    image[20, 55] = 0.0
    blobs = dark_blobs(image, background, dark=0.35, sky=0.5, count=3)
    np.testing.assert_allclose(blobs, [[11.0, 12.0]])


def test_persistence_drops_a_static_cell_but_keeps_movers_and_first_visits() -> None:
    t = np.arange(100) * 0.1
    clutter = np.tile([5.0, 5.0, 0.0], (100, 1))
    mover = np.c_[0.5 * t, np.zeros(100), np.full(100, 4.0)]
    z = np.stack((clutter, mover), axis=1).reshape(-1, 3)
    z = np.r_[z, [[20.0, 20.0, 4.0]]]
    offsets = np.r_[np.arange(0, 200, 2), 201].astype(np.int64)

    drop = persistent(t, offsets, z, window_s=5.0, frac=0.5, cell_m=1.0)

    clutter_drop, mover_drop = drop[:200:2], drop[1:200:2]
    # The rule starts after a full window; the static cell is then always occupied.
    assert not clutter_drop[t < 4.95].any() and clutter_drop[t > 5.05].all()
    # Moving at 0.5 m/s the target spends 2 s of any 5 s window in one 1 m cell.
    assert not mover_drop.any()
    assert not drop[-1]
