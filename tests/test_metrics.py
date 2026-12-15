import numpy as np
import pytest

from athena.metrics import evaluate, zone_intervals, zone_notices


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


def test_zone_notices_apply_height_gate_hysteresis_dwell_and_merge_tracks() -> None:
    t = np.arange(8.0)
    # Track 1 enters, wobbles at the edge, leaves and returns once; track 2 hovers at ground level.
    r = np.array([15, 9, 10.5, 9, 9, 15, 9, 15])
    first = np.c_[r, np.zeros(8), np.full(8, 5.0)]
    ground = np.c_[np.full(8, 3.0), np.zeros(8), np.full(8, -0.5)]
    # Track 3 overlaps track 1's first visit, so it is the same incursion.
    third = np.c_[np.full(8, 5.0), np.zeros(8), np.full(8, 5.0)]
    times = np.r_[t, t, t[2:5]]
    ids = np.r_[np.ones(8), np.full(8, 2), np.full(3, 3)].astype(np.int64)
    position = np.r_[first, ground, third[2:5]]

    plain = zone_notices(times[:8], ids[:8], position[:8], 10, 0, 0, -np.inf)
    gated = zone_notices(times, ids, position, 10, 1, 1.5, 0)

    np.testing.assert_array_equal(plain, [[1, 1], [3, 1], [6, 1]])
    # Height drops track 2; the 10.5 m wobble stays inside the 1 m margin; track 3 merges
    # into track 1's incursion; the one-sample return at 6 s is shorter than the dwell.
    np.testing.assert_array_equal(gated, [[2.5, 1]])
