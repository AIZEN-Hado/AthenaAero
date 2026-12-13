# Architecture: AthenaAero

## 1. Shape of the system

AthenaAero is a **pure-function core** (geometry, models, EKF, alignment, metrics) behind a **thin, deterministic tracker loop**, fed by **adapters** that turn sensor data into one measurement contract (TRD §6). Heavy work (dataset download, point-cloud reduction, detector training, TensorRT) runs **remotely on Kaggle**, orchestrated by **GitHub Actions**. Only compact measurement streams come back.

```mermaid
flowchart LR
  subgraph Sources[MMAUD V1 sequence]
    L[LiDAR .npy]
    RD[Radar .npy]
    IM[Left camera .png]
    GT[Leica GT]
  end
  subgraph FrontEnds[Front-ends, run on Kaggle]
    BG[voxel background + radius clustering]
    DET[RF-DETR Nano ONNX/TensorRT]
  end
  L --> BG
  RD --> BG
  IM --> DET
  BG -->|pos3 / radar| ST[(CSR measurement streams)]
  DET -->|pixel| ST
  GT --> ST
  ST --> MG[time-ordered merge, offsets δs] --> SC[scans]
  SC --> TR[tracker: predict, gate, assign, update, lifecycle]
  TR --> ES[(estimates)]
  ES --> AL[SE3 + δ alignment, calib split] --> MT[metrics, eval split]
  ES --> VZ[Rerun replay]
```

## 2. Design principles

1. **One contract between sensors and the tracker.** Every sensor becomes `Measurement(t, kind, z, R)`. The tracker never knows which dataset it's reading. Adding a sensor means adding one `h(x)` and one adapter.
2. **Math as pure functions, written once.** Each sensor model is a few lines of torch. The Jacobians come from `torch.func.jacfwd`. Nothing is derived by hand, so there's nothing to drift out of sync, and a test checks it against finite differences.
3. **Asynchronous by construction.** Each scan carries its own timestamp. Tracks predict over the exact `Δ`. There's no fixed tick and no resampling. Clock offsets are configuration that is estimated, not hidden constants.
4. **Likelihood-based association.** The cost is `ε + ln det S`, the proper negative log-likelihood, so measurements with different dimensions and noise are compared fairly. Hungarian assignment for the MVP, JPDA as a drop-in stretch.
5. **Evaluation as a first-class subsystem.** Calib and eval splits, alignment fitted only on calib, and a fixed `T_WB` across ablations.
6. **Compute where it's free and fits.** Kaggle for GPU and big data, a 2-core Codespace for the tracker. The laptop runs only a browser.

## 3. Module map and dependencies

```mermaid
flowchart TD
  cli --> tracker & align & metrics & viz & streams & vision
  tracker --> ekf & models & types & config
  ekf --> models
  models --> geometry
  align --> geometry
  metrics --> types
  streams --> types
  detect --> streams
  mmaud --> streams & detect
  sim --> models & types
```

The arrows point one way only: from I/O towards the pure core, never back. `geometry`, `models`, `ekf`, `align` and `metrics` import nothing from `data/`, `cli`, `viz` or `vision`.

| Module | Responsibility | Line budget |
|---|---|---|
| `types.py` | `Measurement`, `Scan`, `Track`, `Estimate` | 60 |
| `config.py` | Load and validate `athena.toml` into a frozen `Config` | 60 |
| `geometry.py` | SE(3), spherical, omni projection and its inverse | 80 |
| `models.py` | CV motion model, `h(x)` and residual per kind, initiation inverse | 100 |
| `ekf.py` | predict, update, NIS | 50 |
| `tracker.py` | gate, assign, initiate, lifecycle, `run()` | 150 |
| `align.py` | Umeyama, δ search, NIS-based offset search | 60 |
| `metrics.py` | TRD §8 metrics | 90 |
| `sim.py` | Synthetic trajectory and sensors | 70 |
| `data/streams.py` | CSR npz I/O, merge, scan grouping | 60 |
| `data/detect.py` | Background model, clustering | 60 |
| `data/mmaud.py` | MMAUD → streams (after M2) | 80 |
| `vision.py` | ONNX Runtime inference → pixel measurements | 50 |
| `viz.py` | Rerun logging | 50 |
| `cli.py` | Subcommands | 80 |

These budgets are guides that keep each file focused. They aren't targets to fill.

## 4. Key data structures

```python
@dataclass(slots=True, frozen=True)
class Measurement:
    t: float
    sensor: str
    kind: str          # registry key: pos3 | radar | pixel | doa
    z: NDArray         # (d,)
    R: NDArray         # (d, d)

@dataclass(slots=True)
class Track:
    id: int
    x: Tensor          # (6,) float64
    P: Tensor          # (6, 6)
    t: float           # time of the last predict or update
    t_update: float
    hits: deque[bool]  # last N initiating-sensor scans
    confirmed: bool
```

A `Scan` is `(t, sensor, list[Measurement])`. An `Estimate` is `(t, track_id, x, P)`.

## 5. Compute topology

```mermaid
flowchart LR
  A[Agent: Claude Code / Codex] -->|git push| GH[GitHub repo]
  A -->|gh workflow run| WF[Actions: kaggle.yml]
  WF -->|kaggle kernels push| K[Kaggle kernel: probe / extract / train / infer]
  K -->|pip install athena at commit SHA| GH
  K -->|internet| HF[Hugging Face: MMAUD]
  K -->|kernel output| WF
  WF -->|allowlisted reports| GH
  K -->|authorized download of private streams| CS[Agent workspace or Codespace]
  CS -->|athena track / eval / bench| R[runs/]
```

- **The `athena` package installs inside Kaggle** from this repo, pinned to the commit SHA the workflow passes in. So the front-ends that run remotely are the same code as the ones tested in CI. This needs a public repo; the fallback is ADR-006.
- **Kernel chaining:** `train` and `infer` list `extract` as a `kernel_sources` input. Big intermediate data (frames, raw points) never leaves Kaggle.
- **What comes back:** the workflow downloads compact measurement streams, GT and calibration into its temporary workspace for validation. GitHub artifacts contain allowlisted reports. Authorized users download private streams from Kaggle for local evaluation (ADR-012).

## 6. Jobs

| Job | Accelerator | Inputs | Outputs |
|---|---|---|---|
| `probe` | GPU | — | `env.json`: Python, CUDA, GPU, TensorRT availability, disk, Kaggle auth OK |
| `extract` | none | HF `Yuan-Shenghai/MMAUD` (V1 Mavic3 + calibration) | `inventory.json` (file patterns, fields, rates), `streams/mavic3/{lidar,radar,gt}.npz`, `calib.json`, sample frames |
| `train` | GPU | `extract` output | `model.onnx`, `train_metrics.json` (calib-split validation only) |
| `infer` | GPU | `extract` + `train` output | `streams/mavic3/camera.npz`, `bench.json` (TensorRT FP16 and ORT CPU latency) |

## 7. Failure handling

- Workflows have a hard `timeout-minutes`. The poll loop stops on Kaggle states `complete`, `error` or `cancelled`. Allowlisted diagnostics are uploaded on success and failure (`if: always()`).
- Adapters validate schemas at load time (`data/streams.py`) and raise `StreamSchemaError` with the file and the key.
- The tracker can't fail silently. Non-finite state raises `FilterDivergence` with the track ID and time.

## 8. Extension points (stretch)

| Extension | Where it plugs in |
|---|---|
| Audio DOA | New `doa` model in `models.py`, plus an adapter for V2/V3 WAV and GT. Nothing in the tracker changes |
| JPDA | Replace the assignment step in `tracker.py`, behind the same scan interface |
| IMM | A model-set wrapper around predict and update in `ekf.py` |
| C++ core | `cpp/` EKF + gating with nanobind bindings, behind the same function signatures. A parity test checks it against the Python core |
| ROS 2 | A node that replays the streams, publishes `Estimate` messages, and adds a reorder buffer for live input |
