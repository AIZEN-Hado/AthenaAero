import math
import tomllib
from dataclasses import dataclass
from pathlib import Path


class ConfigError(ValueError):
    pass


@dataclass(frozen=True, slots=True)
class TrackerConfig:
    q: float
    gate_prob: float
    confirm: tuple[int, int]
    confirm_with: tuple[str, ...]
    delete_after_s: float
    p_max: float
    sigma_v0: float
    # The defaults reproduce the pre-M10 tracker for run copies of athena.toml that lack these keys.
    sustain_after_s: float = math.inf
    report_min_z_m: float = -math.inf


@dataclass(frozen=True, slots=True)
class SplitConfig:
    calib_fraction: float


@dataclass(frozen=True, slots=True)
class OffsetsConfig:
    lidar: float
    radar: float
    camera: float


@dataclass(frozen=True, slots=True)
class RadarConfig:
    sigma: tuple[float, float, float, float]


@dataclass(frozen=True, slots=True)
class CameraConfig:
    kappa: float
    score_min: float
    drone_diameter_m: float
    train_epochs: int
    train_resolution: int


@dataclass(frozen=True, slots=True)
class DetectConfig:
    voxel_m: float
    static_frac: float
    cluster_radius_m: float
    min_points: int
    sigma_floor_m: float
    max_std_m: float
    # The defaults turn the persistence filter off for run copies of athena.toml from before M11.
    persist_window_s: float = 0.0
    persist_frac: float = 1.0
    persist_cell_m: float = 1.0
    # Off for run copies from before M12; on for the accumulated radar export (ADR-047).
    fresh_only: bool = False


@dataclass(frozen=True, slots=True)
class AlignConfig:
    inlier_m: float
    offset_bound_s: float
    camera_dark: float
    camera_sky: float
    camera_inlier_deg: float
    # Radar clock minus LiDAR clock; 0 for run copies from before M12 (ADR-047).
    radar_latency_s: float = 0.0


@dataclass(frozen=True, slots=True)
class MetricsConfig:
    d_cov: float
    d_match: float


@dataclass(frozen=True, slots=True)
class MonitorConfig:
    radius_m: float
    margin_m: float
    dwell_s: float
    min_height_m: float


@dataclass(frozen=True, slots=True)
class Config:
    tracker: TrackerConfig
    split: SplitConfig
    offsets_s: OffsetsConfig
    radar: RadarConfig
    camera: CameraConfig
    detect: dict[str, DetectConfig]
    align: AlignConfig
    metrics: MetricsConfig
    # None only for run copies of athena.toml written before M9 added [monitor].
    monitor: MonitorConfig | None


def _finite(value: object) -> bool:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(value)
    )


def _validate(config: Config) -> None:
    tracker = config.tracker
    positive = {
        "tracker.delete_after_s": tracker.delete_after_s,
        "tracker.p_max": tracker.p_max,
        "tracker.sigma_v0": tracker.sigma_v0,
        "camera.kappa": config.camera.kappa,
        "camera.drone_diameter_m": config.camera.drone_diameter_m,
        "align.inlier_m": config.align.inlier_m,
        "align.offset_bound_s": config.align.offset_bound_s,
        "align.camera_inlier_deg": config.align.camera_inlier_deg,
        "metrics.d_cov": config.metrics.d_cov,
        "metrics.d_match": config.metrics.d_match,
    }
    for key, value in positive.items():
        if not _finite(value) or value <= 0:
            raise ConfigError(f"{key} must be finite and positive")
    if config.monitor is not None:
        monitor = config.monitor
        if not _finite(monitor.radius_m) or monitor.radius_m <= 0:
            raise ConfigError("monitor.radius_m must be finite and positive")
        for key in ("margin_m", "dwell_s"):
            value = getattr(monitor, key)
            if not _finite(value) or value < 0:
                raise ConfigError(f"monitor.{key} must be finite and nonnegative")
        # -inf is allowed and turns the height gate off.
        if not monitor.min_height_m < float("inf"):
            raise ConfigError("monitor.min_height_m must be below infinity")
    # inf turns the position-sensor deletion timer off; -inf turns the report height gate off.
    if not tracker.sustain_after_s >= tracker.delete_after_s:
        raise ConfigError(
            "tracker.sustain_after_s must be at least tracker.delete_after_s"
        )
    if not tracker.report_min_z_m < math.inf:
        raise ConfigError("tracker.report_min_z_m must be below infinity")
    if not _finite(tracker.q) or tracker.q < 0:
        raise ConfigError("tracker.q must be finite and nonnegative")
    for key, value in {
        "tracker.gate_prob": tracker.gate_prob,
        "split.calib_fraction": config.split.calib_fraction,
    }.items():
        if not _finite(value) or not 0 < value < 1:
            raise ConfigError(f"{key} must be between zero and one, exclusive")
    for key, value in {
        "camera.score_min": config.camera.score_min,
        "align.camera_dark": config.align.camera_dark,
        "align.camera_sky": config.align.camera_sky,
    }.items():
        if not _finite(value) or not 0 <= value <= 1:
            raise ConfigError(f"{key} must be between zero and one, inclusive")
    for key in ("train_epochs", "train_resolution"):
        value = getattr(config.camera, key)
        if type(value) is not int or value < 1:
            raise ConfigError(f"camera.{key} must be a positive integer")
    if config.detect.keys() != {"lidar", "radar"}:
        raise ConfigError("detect must contain lidar and radar sections")
    for sensor, detect in config.detect.items():
        for key, value in {
            "voxel_m": detect.voxel_m,
            "cluster_radius_m": detect.cluster_radius_m,
            "sigma_floor_m": detect.sigma_floor_m,
        }.items():
            if not _finite(value) or value <= 0:
                raise ConfigError(f"detect.{sensor}.{key} must be finite and positive")
        if not _finite(detect.static_frac) or not 0 <= detect.static_frac <= 1:
            raise ConfigError(
                f"detect.{sensor}.static_frac must be between zero and one, inclusive"
            )
        if not _finite(detect.persist_window_s) or detect.persist_window_s < 0:
            raise ConfigError(
                f"detect.{sensor}.persist_window_s must be finite and nonnegative"
            )
        if not _finite(detect.persist_frac) or not 0 < detect.persist_frac <= 1:
            raise ConfigError(f"detect.{sensor}.persist_frac must be in (0, 1]")
        if not _finite(detect.persist_cell_m) or detect.persist_cell_m <= 0:
            raise ConfigError(
                f"detect.{sensor}.persist_cell_m must be finite and positive"
            )
        if type(detect.fresh_only) is not bool:
            raise ConfigError(f"detect.{sensor}.fresh_only must be true or false")
        if type(detect.min_points) is not int or detect.min_points < 1:
            raise ConfigError(f"detect.{sensor}.min_points must be a positive integer")
        # inf is allowed and turns the size filter off.
        if not detect.max_std_m > 0:
            raise ConfigError(f"detect.{sensor}.max_std_m must be positive")
    if not _finite(config.align.radar_latency_s):
        raise ConfigError("align.radar_latency_s must be finite")
    for key, value in {
        "lidar": config.offsets_s.lidar,
        "radar": config.offsets_s.radar,
        "camera": config.offsets_s.camera,
    }.items():
        if not _finite(value):
            raise ConfigError(f"offsets_s.{key} must be finite")
    if (
        len(tracker.confirm) != 2
        or any(type(value) is not int for value in tracker.confirm)
        or not 0 < tracker.confirm[0] <= tracker.confirm[1]
    ):
        raise ConfigError("tracker.confirm must contain integers satisfying 0 < M <= N")
    if any(type(sensor) is not str for sensor in tracker.confirm_with):
        raise ConfigError("tracker.confirm_with must contain sensor names")
    if len(config.radar.sigma) != 4 or any(
        not _finite(value) or value <= 0 for value in config.radar.sigma
    ):
        raise ConfigError("radar.sigma must contain four finite positive values")


def load_config(path: Path = Path("athena.toml")) -> Config:
    try:
        with path.open("rb") as source:
            settings = tomllib.load(source)
        if settings.keys() - {"monitor"} != {
            "tracker",
            "split",
            "offsets_s",
            "radar",
            "camera",
            "detect",
            "align",
            "metrics",
        }:
            raise ConfigError(
                "Expected tracker, split, offsets_s, radar, camera, detect, align and metrics sections, and optionally monitor"
            )
        settings["tracker"]["confirm"] = tuple(settings["tracker"]["confirm"])
        settings["tracker"]["confirm_with"] = tuple(settings["tracker"]["confirm_with"])
        settings["radar"]["sigma"] = tuple(settings["radar"]["sigma"])
        config = Config(
            TrackerConfig(**settings["tracker"]),
            SplitConfig(**settings["split"]),
            OffsetsConfig(**settings["offsets_s"]),
            RadarConfig(**settings["radar"]),
            CameraConfig(**settings["camera"]),
            {
                sensor: DetectConfig(**section)
                for sensor, section in settings["detect"].items()
            },
            AlignConfig(**settings["align"]),
            MetricsConfig(**settings["metrics"]),
            MonitorConfig(**settings["monitor"]) if "monitor" in settings else None,
        )
        _validate(config)
    except (KeyError, TypeError, ValueError) as error:
        raise ConfigError(f"{path}: {error}") from error
    return config
