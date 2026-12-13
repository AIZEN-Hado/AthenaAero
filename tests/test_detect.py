import numpy as np

from athena.data.detect import cluster_positions, foreground, static_voxels


def test_calibration_occupancy_counts_frames_and_clusters_foreground() -> None:
    wall = np.array([[5.0, 5.0, 5.0]])
    drone = np.array([[0.1, 0.0, 0.0], [0.2, 0.0, 0.0], [0.3, 0.0, 0.0]])
    static = static_voxels([wall, wall, drone], voxel_m=0.5, static_frac=0.6)
    remaining = foreground(np.concatenate((wall, drone)), static, voxel_m=0.5)
    np.testing.assert_array_equal(remaining, drone)

    z, R = cluster_positions(remaining, radius_m=0.11, min_points=3, sigma_floor_m=0.05)
    np.testing.assert_allclose(z, [[0.2, 0.0, 0.0]])
    np.testing.assert_allclose(R, [np.diag([0.0125, 0.0025, 0.0025])])
