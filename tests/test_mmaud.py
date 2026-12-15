from pathlib import Path

import numpy as np

from athena.data.mmaud import frames


def test_fresh_frames_keep_only_rows_absent_from_the_previous_file(
    tmp_path: Path,
) -> None:
    a, b, c, d = np.eye(4, 3) + 1.0
    paths = []
    for index, rows in enumerate(([a, b], [a, b, c], [b, c, d])):
        path = tmp_path / f"{index}.npy"
        np.save(path, np.array(rows))
        paths.append(path)

    fresh = [points.tolist() for points in frames(paths, fresh_only=True)]
    every = [len(points) for points in frames(paths, fresh_only=False)]

    assert fresh == [[a.tolist(), b.tolist()], [c.tolist()], [d.tolist()]]
    assert every == [2, 3, 3]
