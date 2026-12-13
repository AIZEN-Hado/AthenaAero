import numpy as np

from athena.data.detect import cluster_positions, foreground, static_voxels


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
