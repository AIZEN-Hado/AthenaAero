import numpy as np
import pytest

from athena.metrics import evaluate, zone_intervals


def test_metrics_match_a_hand_computed_case() -> None:
    gt_t = np.arange(5.0)
    gt_p = np.c_[gt_t, np.zeros(5), np.zeros(5)]
    t = np.array([1.0, 2.0, 2.0, 3.0, 4.0])
    track_id = np.array([0, 0, 1, 2, 2])
    positions = np.array([[1, 0, 0], [2.1, 0, 0], [2, 5, 0], [3, 0, 0.2], [4, 0, 0]])
    x = np.c_[positions, np.zeros((5, 3))]
    P = np.broadcast_to(0.01 * np.eye(6), (5, 6, 6))
    scan_t = np.array([1.0, 2.0, 2.5, 3.0, 4.0])

    metrics = evaluate(t, track_id, x, P, scan_t, gt_t, gt_p, 2.0, 2.0, 3.0)

    # Eval errors 0.1, 0.2 and 0 m; track 1 is never near GT; the 2.5 s scan has no estimate.
    assert metrics == pytest.approx(
        {
            "rmse_m": np.sqrt(0.05 / 3),
            "coverage": 0.75,
            "id_switches": 1.0,
            "false_tracks_per_min": 30.0,
            "time_to_confirm_s": 1.0,
            "nees": 5 / 3,
        }
    )


def test_zone_intervals_cover_entry_exit_reentry_and_starting_inside() -> None:
    t = np.arange(8.0)
    inside = np.array([1, 1, 0, 0, 1, 0, 1, 1], dtype=bool)

    np.testing.assert_array_equal(
        zone_intervals(t, inside), [[0.0, 1.0], [4.0, 4.0], [6.0, 7.0]]
    )
    assert zone_intervals(t, np.zeros(8, dtype=bool)).shape == (0, 2)
