from collections import Counter
from dataclasses import replace

import numpy as np

from athena.config import load_config
from athena.sim import simulate


def test_simulated_scans_have_the_specified_rates_and_clutter() -> None:
    config = load_config()
    # q = 4 carries the seed-7 target out of the camera's view, which exercises ADR-023.
    scenario = simulate(replace(config, tracker=replace(config.tracker, q=4.0)), seed=7)
    counts = Counter(sensor for _, sensor, _ in scenario.scans)
    clutter = Counter(sensor for _, sensor, group in scenario.scans if len(group) == 2)
    # The seed-7 target leaves the camera's view, which drops 53 pixel scans.
    assert counts == {"lidar": 120, "radar": 180, "camera": 187}
    assert clutter == {"lidar": 6, "radar": 9, "camera": 9}
    assert np.isfinite(scenario.p).all()
    assert all(
        earlier[0] <= later[0]
        for earlier, later in zip(scenario.scans, scenario.scans[1:])
    )
