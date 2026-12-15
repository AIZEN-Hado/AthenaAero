import numpy as np
from scipy.special import expit

from athena.config import load_config
from athena.vision import _pixels


def test_onnx_pixel_measurements_use_foreground_scores_and_native_size() -> None:
    config = load_config().camera
    boxes = np.array(
        [[[0.25, 0.5, 0.125, 0.25], [0.75, 0.5, 0.5, 0.25]]], dtype=np.float32
    )
    logits = np.array([[[2.0, -4.0], [-5.0, 8.0]]], dtype=np.float32)

    centres, covariances, scores = _pixels(boxes, logits, 1280, 960, config)
    np.testing.assert_array_equal(centres, [[320.0, 480.0]])
    np.testing.assert_allclose(
        covariances, [np.diag((config.kappa * np.array([160, 240])) ** 2)]
    )
    np.testing.assert_allclose(scores, [expit(2.0)])
