from collections import Counter

import numpy as np

from athena.config import load_config
from athena.sim import simulate


def test_simulated_scans_have_the_specified_rates_and_clutter() -> None:
    scenario = simulate(load_config(), seed=7)
    counts = Counter(sensor for _, sensor, _ in scenario.scans)
    clutter = Counter(sensor for _, sensor, group in scenario.scans if len(group) == 2)
    assert counts == {"lidar": 120, "radar": 180, "camera": 240}
    assert clutter == {"lidar": 6, "radar": 9, "camera": 12}
    assert np.isfinite(scenario.p).all()
    assert all(
        earlier[0] <= later[0]
        for earlier, later in zip(scenario.scans, scenario.scans[1:])
    )
