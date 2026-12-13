import heapq
from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import cast
from zipfile import BadZipFile

import numpy as np
from numpy.typing import NDArray

from athena.types import Measurement, Scan


class StreamSchemaError(ValueError):
    pass


@dataclass(frozen=True, slots=True)
class Stream:
    t: NDArray[np.float64]
    offsets: NDArray[np.int64]
    z: NDArray[np.float64]
    R: NDArray[np.float64]
    kind: str
    score: NDArray[np.float32] | None = None


def _validate_time(path: Path, t: NDArray[np.float64]) -> None:
    if t.ndim != 1 or t.dtype != np.float64 or not np.isfinite(t).all():
        raise StreamSchemaError(f"{path}: t must be a finite float64 vector")
    if (t[1:] < t[:-1]).any():
        raise StreamSchemaError(f"{path}: t must be monotonic")


def _validate_stream(path: Path, stream: Stream) -> None:
    _validate_time(path, stream.t)
    dimension = {"pos3": 3, "radar": 4, "pixel": 2, "doa": 2}.get(stream.kind)
    if dimension is None:
        raise StreamSchemaError(f"{path}: unknown kind {stream.kind!r}")
    z, R, offsets = stream.z, stream.R, stream.offsets
    if (
        z.ndim != 2
        or z.shape[1] != dimension
        or z.dtype != np.float64
        or not np.isfinite(z).all()
    ):
        raise StreamSchemaError(
            f"{path}: z must be finite float64 with shape (M, {dimension})"
        )
    if (
        R.shape != (len(z), dimension, dimension)
        or R.dtype != np.float64
        or not np.isfinite(R).all()
    ):
        raise StreamSchemaError(
            f"{path}: R must be finite float64 with shape (M, {dimension}, {dimension})"
        )
    if (
        offsets.dtype != np.int64
        or offsets.shape != (len(stream.t) + 1,)
        or offsets[0] != 0
        or offsets[-1] != len(z)
        or (offsets[1:] < offsets[:-1]).any()
    ):
        raise StreamSchemaError(
            f"{path}: offsets must be monotonic int64 with shape (F+1,) from 0 to M"
        )
    score = stream.score
    if score is not None and (
        score.shape != (len(z),)
        or score.dtype != np.float32
        or not np.isfinite(score).all()
    ):
        raise StreamSchemaError(f"{path}: score must be finite float32 with shape (M,)")


def _read_npz(path: Path, required: tuple[str, ...]) -> dict[str, NDArray[np.generic]]:
    try:
        archive = np.load(path, allow_pickle=False)
        if not isinstance(archive, np.lib.npyio.NpzFile):
            raise StreamSchemaError(f"{path}: expected an NPZ archive")
        with archive:
            for key in required:
                if key not in archive.files:
                    raise StreamSchemaError(f"{path}: missing {key}")
            return {
                key: cast(NDArray[np.generic], archive[key]) for key in archive.files
            }
    except (BadZipFile, ValueError) as error:
        if isinstance(error, StreamSchemaError):
            raise
        raise StreamSchemaError(f"{path}: {error}") from error


def read_stream(path: Path) -> Stream:
    arrays = _read_npz(path, ("t", "offsets", "z", "R", "kind"))
    kind = arrays["kind"]
    if kind.shape != () or kind.dtype.kind != "U":
        raise StreamSchemaError(f"{path}: kind must be a scalar string")
    stream = Stream(
        cast(NDArray[np.float64], arrays["t"]),
        cast(NDArray[np.int64], arrays["offsets"]),
        cast(NDArray[np.float64], arrays["z"]),
        cast(NDArray[np.float64], arrays["R"]),
        str(kind),
        cast(NDArray[np.float32] | None, arrays.get("score")),
    )
    _validate_stream(path, stream)
    return stream


def write_stream(path: Path, stream: Stream) -> None:
    _validate_stream(path, stream)
    arrays: dict[str, NDArray[np.generic] | str] = {
        "t": stream.t,
        "offsets": stream.offsets,
        "z": stream.z,
        "R": stream.R,
        "kind": stream.kind,
    }
    if stream.score is not None:
        arrays["score"] = stream.score
    np.savez_compressed(path, allow_pickle=False, **arrays)


def read_ground_truth(path: Path) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    arrays = _read_npz(path, ("t", "p"))
    t = cast(NDArray[np.float64], arrays["t"])
    positions = cast(NDArray[np.float64], arrays["p"])
    _validate_time(path, t)
    if (
        positions.shape != (len(t), 3)
        or positions.dtype != np.float64
        or not np.isfinite(positions).all()
    ):
        raise StreamSchemaError(f"{path}: p must be finite float64 with shape (N, 3)")
    return t, positions


def _sensor_scans(sensor: str, stream: Stream, offset_s: float) -> Iterator[Scan]:
    for frame, t in enumerate(stream.t + offset_s):
        rows = range(stream.offsets[frame], stream.offsets[frame + 1])
        yield (
            float(t),
            sensor,
            [
                Measurement(float(t), sensor, stream.kind, stream.z[i], stream.R[i])
                for i in rows
            ],
        )


def scans(
    streams: Mapping[str, Stream], offsets_s: Mapping[str, float]
) -> Iterator[Scan]:
    """Time-ordered scans, keeping empty ones because they count as misses (TRD §5)."""
    return heapq.merge(
        *(
            _sensor_scans(sensor, stream, offsets_s[sensor])
            for sensor, stream in streams.items()
        ),
        key=lambda scan: (scan[0], scan[1]),
    )
