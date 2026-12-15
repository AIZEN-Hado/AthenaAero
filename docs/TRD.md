# TRD: AthenaAero

The code follows this document's notation and contracts. If the code and this document disagree, the code is wrong, or this document is updated in the same commit.

## 1. Frames, units, time

| Symbol | Meaning |
|---|---|
| `B` | Rig (body) frame. Fixed, because the sensor rig is static. **Tracking happens in `B`.** For Mavic3, `B` is `W`, because each sensor's extrinsic is fitted directly to Leica (ADR-024). |
| `S` | A sensor frame: `lidar`, `radar` or `cam`. `T_SB` maps points in `B` to `S`. |
| `W` | Leica ground-truth frame. `T_WB` is estimated, not given (DATA §3). |
| units | Metres, seconds, radians, m/s. Pixels only for camera measurements. |
| time | `float64` seconds on one common clock. Each sensor has an offset `δ_s` (config) applied on load: `t = t_raw + δ_s`. |

`T = (R, t)`, and a point maps as `T·p = R p + t`. Rotations are stored as 3×3 matrices. They are parameterised as a rotation vector (`so(3)`) only when optimising.

## 2. State and motion model

State `x = [p; v] ∈ ℝ⁶` in `B`, with covariance `P ∈ ℝ⁶ˣ⁶`.

The motion model is constant velocity with continuous white-noise acceleration. Its spectral density is `q` (m²/s³):

```
F(Δ) = [[I, ΔI], [0, I]]
Q(Δ) = q · [[Δ³/3·I, Δ²/2·I], [Δ²/2·I, Δ·I]]
x⁻ = F x,   P⁻ = F P Fᵀ + Q
```

`Δ = t_scan − t_track ≥ 0`, so time never runs backwards inside a track (§5).

## 3. Measurement models

Each model is a pure torch function `h(x) -> ẑ` plus a residual function `y = r(z, ẑ)`. The residual wraps the angle components to `(−π, π]`. They are kept in a registry keyed by `kind`. Let `p_s = R_SB p + t_SB` and `v_s = R_SB v`.

| kind | z | h(x) | Initiates tracks |
|---|---|---|---|
| `pos3` | `[x, y, z]` in `S` | `p_s` | yes |
| `radar` | `[ρ, α, ε, ρ̇]` | `[‖p_s‖, atan2(p_s.y, p_s.x), asin(p_s.z/‖p_s‖), p_sᵀv_s/‖p_s‖]` | yes |
| `pixel` | `[u, v]` | `omni(p_c)`, see below | no (range is unobservable) |
| `doa` (stretch) | `[α, ε]` in the audio-array frame | azimuth and elevation of `p_s` | no |

`radar` is used only if the radar `.npy` files carry Doppler. Otherwise radar clusters become `pos3` measurements (DATA, open question Q1). The radar axis convention is confirmed in M2 before this model is used.

**Omnidirectional camera.** MMAUD provides "omni + radtan" calibrations, which is Mei's unified model:

```
x_s = p_c / ‖p_c‖
m   = (x_s.x, x_s.y) / (x_s.z + ξ)
m_d = radtan(m; k1, k2, p1, p2)
[u, v] = [fx·m_d.x + cx, fy·m_d.y + cy]
```

**Jacobian.** The innovation uses `torch.func.jacrev` in `float64`. It batches states with `vmap` and returns `ẑ` as an auxiliary value from the same call. Track initiation still differentiates the position inverse with `jacfwd`. A property test checks the innovation's `H` against central finite differences, with relative error ≤ 1e-6.

**Noise `R`:**
- `pos3` from LiDAR: `Σ_cluster + σ_floor² I`.
- `radar`: a diagonal from config.
- `pixel`: `diag((κ·w)², (κ·h)²)` from the box width and height. `κ` comes from config and is tuned on the calib split.

## 4. EKF update (Joseph form)

```
ẑ = h(x⁻),  H = ∂h/∂x|x⁻,  y = r(z, ẑ)
S = H P⁻ Hᵀ + R
K = P⁻ Hᵀ S⁻¹                      (solve; never form S⁻¹)
x = x⁻ + K y
P = (I − K H) P⁻ (I − K H)ᵀ + K R Kᵀ
ε = yᵀ S⁻¹ y                       (NIS)
```

## 5. Tracker

**Scans.** Measurements that share a `(sensor, t)` form one scan. All streams are merged in time order with `heapq.merge` and grouped with `itertools.groupby`. Because recorded streams are already sorted, merging is exact. A reorder buffer for live use is stretch work.

**Per scan:**

1. Predict every live track to the scan time `t`.
2. **Gate:** the pair `(i, j)` is allowed when `ε_ij < χ²_m(γ)`, with `γ = 0.997` by default and `m = dim z`.
3. **Assign:** the cost is `C_ij = ε_ij + ln det S_ij` (the negative log-likelihood, up to a constant). Gated-out pairs get cost `∞`. Solve with `scipy.optimize.linear_sum_assignment`.
4. Update the assigned pairs.
5. **Initiate:** each unassigned measurement from a sensor that can initiate starts a *tentative* track:
   - `p` from the inverse model, mapped into `B`
   - `v = 0`
   - `P₀ = blkdiag(J R Jᵀ, σ_v0² I)`, where `J` is the inverse model's Jacobian
6. **Lifecycle:**
   - A track is *confirmed* once it has `M` hits within its last `N` scans from initiating sensors (default 2 of 3, tuned on the calib split), and has been updated by every fused sensor listed in `confirm_with`.
   - It is *deleted* when `t − t_last_update > τ_del` (default 3.0 s), or when `trace(P_pp) > P_max`.

**Output.** After each scan, every confirmed track emits `Estimate(t, track_id, x, P)`. Track IDs are monotonic integers and are never reused.

**Determinism.** No randomness. Ties in assignment are broken by the order of track IDs.

## 6. Data contracts

All arrays are stored in `.npz` in a CSR layout. Ragged per-scan data is a flat array plus `offsets` of length `n_scans + 1`.

**Measurement stream** `data/streams/<seq>/<sensor>.npz`:

| key | shape | dtype | meaning |
|---|---|---|---|
| `t` | (F,) | f8 | scan time on the sensor's raw clock (offset applied on load) |
| `offsets` | (F+1,) | i8 | the rows of scan `f` are `offsets[f]:offsets[f+1]` |
| `z` | (M, d) | f8 | measurements |
| `R` | (M, d, d) | f8 | noise covariance |
| `kind` | () | str | `pos3`, `radar`, `pixel` or `doa` |
| `score` | (M,) | f4 | optional: detector confidence |

**Ground truth** `data/streams/<seq>/gt.npz`: `t` (N,) f8, `p` (N, 3) f8 in `W`.

**Calibration** `data/streams/<seq>/calib.json`: `T_SB` for each sensor as a 4×4 matrix, and the camera intrinsics `{xi, fx, fy, cx, cy, k1, k2, p1, p2, width, height}`. Each entry records where it came from (file and field). A fitted `T_SB` instead records the calib-split window, the fitted clock offset `time_offset_s` (GT time = sensor time + δ), the inlier and candidate frame counts, and the RMS and median residuals (ADR-021). An unresolved sensor stores `T_SB: null` with its status (ADR-025). The camera entry adds `T_SB` and a `source` holding the intrinsics' provenance and its fit statistics (ADR-029).

**Run output** `runs/<UTC-timestamp>-<name>/`:
- `config.toml`: the resolved configuration
- `run.json`: the sequence, sensors, injected clock offsets, CPU affinity on Linux and PyTorch thread count
- `estimates.npz`: `t, track_id, x (K,6), P (K,6,6)`, and `scan_t` with every processed scan time
- `align.json`: `R, t, δ`, fit window and residual. With `B = W` (ADR-024) it keeps the identity and stores the free refit under `check_fit`.
- `metrics.json`, `latency.json`
- `plots/trajectory.png` from `athena eval`, with aligned confirmed estimates and Leica positions over the eval split
- `replay.rrd` and `replay.gif` from `athena replay`, plus `replay-viewer.gif` with `--viewer-gif`

## 7. Alignment and time sync

**Split.** For each sequence, the calib split is `[t0, t0 + 0.3·T)` and the eval split is the rest.

**Rig to Leica.**
1. Fit on the confirmed LiDAR-only estimates in the calib split.
2. `(R, t; δ) = argmin Σ‖R p_k + t − g(t_k + δ)‖²`, where `g` linearly interpolates the GT.
3. For fixed `δ`, `(R, t)` is the closed-form Umeyama solution without scale.
4. Search `δ` with `scipy.optimize.minimize_scalar` (bounded, ±0.5 s).
5. The same `T_WB` and `δ` are used for every ablation.
6. With `B = W` (ADR-024), `T_WB` is the identity, and this fit only checks it. Over a short, near-linear calib path, a free refit can trade rotation for translation: on the simulator it added a 0.56 m shift.

**Sensor clock offset.**
1. Take one sensor `s` (radar) and a reference set of sensors whose clocks are trusted. DATA §3 says the LiDAR, camera and Leica share a time reference.
2. `δ̂_s = argmin_δ mean NIS of s-updates`, running the tracker with `s` shifted by `δ` over the calib split.
3. Use a bounded scalar search, ±0.3 s.

**Offset-injection experiment:**
1. Add `δ ∈ {0, 20, 50, 100, 200} ms` to the radar.
2. Report the eval RMSE for each value.
3. Estimate `δ̂` and report the recovery error.

## 8. Metrics (eval split, in `W`, after alignment)

| Metric | Definition |
|---|---|
| RMSE | `sqrt(mean ‖p̂_k − g(t_k)‖²)` over estimates of the track matched to GT |
| Coverage | Fraction of eval scan times where a confirmed track lies within `d_cov` (2 m) of GT interpolated to that time. Scan times separate "no confirmed track" from "no scan". |
| ID switches | Number of changes in the ID of the matched track. The match is the nearest confirmed track within `d_match` (3 m) |
| False tracks / min | Confirmed tracks never within `d_match` of GT, per minute of eval time |
| Time to confirm | First confirmation time minus the start of the sequence |
| NEES | `mean (p̂−g)ᵀ P_pp⁻¹ (p̂−g)`, ideally ≈ 3. The error includes alignment error, and the report says so |
| Latency | Per-scan wall time p50, p99, max; throughput as a multiple of real time |

**Synthetic acceptance bounds** (CI, `athena/sim.py`):
- One target flying a smooth 3D trajectory.
- `pos3` noise σ = 0.1 m at 10 Hz, radar at 15 Hz, pixel at 20 Hz.
- 5% clutter.
- Pass when fused RMSE < 0.15 m, coverage = 100% after confirmation, 0 ID switches, mean NEES in [2, 4].

**Ablation sensor sets:**
- `lidar`
- `radar`
- `lidar+radar`
- `radar+camera`
- `lidar+radar+camera`

### Offline warning audit

`athena audit-alerts REVIEW_JSON` reads one fully reviewed time window and the timestamped notices from a recording. The JSON contains `review_window_s` as `[start, end]`, `presence_intervals_s` as ordered disjoint pairs inside the window, and `alert_times_s` as ordered timestamps. Window and presence intervals are half-open. Time between presence intervals counts as reviewed absence.

The first notice in a presence episode counts toward episode recall. Its timestamp minus the episode start measures delay. Later notices in the same episode are repeats. A notice during reviewed absence is false. The report divides false notices by reviewed hours of absence and marks undefined rates and delays as `null`. It saves the review and the metrics together under `runs/`.

## 9. Performance budgets

| Component | Budget | Where measured |
|---|---|---|
| Tracker | p99 ≤ 10 ms per scan; ≥ 5× real time on the Mavic3 sequence | 2-vCPU Codespace (`athena bench`) |
| Detector, TensorRT FP16 | Report p50 latency and FPS; target ≥ 30 FPS | Kaggle T4 (`kaggle/infer`) |
| Detector, ONNX Runtime CPU | Report p50 latency | Same job, CPU provider |
| Memory | Tracker < 1 GB RSS | `athena bench` |

The README states plainly that a T4 is a datacentre GPU, used here as a stand-in for edge hardware.

## 10. Detection front-ends

**LiDAR and radar** (`data/mmaud.py` and `data/detect.py`, run inside the `extract` job):
1. Static background: build voxel occupancy frequency over the **calib split** frames. Drop points in voxels that are occupied in more than `β` of the frames.
2. Range and height gates from config.
3. Clustering: radius graph (`scipy.spatial.cKDTree.query_pairs`), then `scipy.sparse.csgraph.connected_components`. Drop clusters with fewer than `n_min` points.
4. Each surviving cluster becomes a `pos3` measurement: the centroid, with `R = Σ_cluster + σ_floor² I`.

**Camera** (`kaggle/train`, `kaggle/infer`, `athena/vision.py`):
- Model: RF-DETR Nano (Apache-2.0), one class: drone. Trained only on calib-split frames.
- Labels:
  - Use the official MMAUD 2D detection set if the job can reach it.
  - Otherwise, auto-label: project calib-split Leica GT positions into the left camera at each frame's GT time, using the camera's fitted clock offset. Size each box by projecting a nominal drone diameter (config). LiDAR-track labels were displaced at close range (ADR-030).
  - Record which source was used in DATA.md.
- Export: ONNX (opset pinned at build time), then a TensorRT FP16 engine built on the T4.
- Inference: boxes with score ≥ τ become `pixel` measurements `(u, v)` at the box centre, with `R` from the box size.
- Sample replay uses the FP32 RF-DETR export with raw `dets` and `labels` outputs. It runs ONNX Runtime on the CPU and writes native left-camera pixel measurements. See DATA §4 for the input image layout.

## 11. Configuration (`athena.toml`)

```toml
[tracker]
q = 1.0                 # m^2/s^3
gate_prob = 0.997
confirm = [2, 3]        # M of N
confirm_with = []       # sensors that must update a track before it confirms (TRD §5)
delete_after_s = 3.0
p_max = 400.0           # m^2, trace of the position covariance
sigma_v0 = 5.0          # m/s

[split]
calib_fraction = 0.3

[offsets_s]
lidar = 0.0
radar = 0.0
camera = 0.0

[radar]
sigma = [0.3, 0.02, 0.04, 0.2]   # range m, az rad, el rad, range rate m/s

[camera]
kappa = 0.15
score_min = 0.4
drone_diameter_m = 0.5  # nominal Mavic3 span with propellers, for auto-label boxes (TRD §10)
train_epochs = 20
train_resolution = 768  # px, divisible by 32; far drones are ~15 px wide in 1280 px frames

[detect.lidar]
voxel_m = 0.5
static_frac = 0.05      # the Mid360 pattern hits static voxels in few frames (tuning log)
cluster_radius_m = 0.6
min_points = 3
sigma_floor_m = 0.05
max_std_m = 0.25        # m, largest-axis cluster std; drone clusters stay below (tuning log)

[detect.radar]
voxel_m = 0.5
static_frac = 0.6
cluster_radius_m = 0.6
min_points = 3
sigma_floor_m = 0.15    # calib radar fit RMS 0.257 m over 3 axes (tuning log)
max_std_m = inf         # no size filter for radar clusters

[align]
inlier_m = 1.0         # m, extrinsic fit residual for an inlier (ADR-021)
offset_bound_s = 0.5   # s, time-offset search bound (TRD §7)
camera_dark = 0.35     # drone pixels are darker than this (0–1 grey)
camera_sky = 0.5       # where the background is brighter than this (sky)
camera_inlier_deg = 0.5  # bearing residual for an inlier (ADR-029)

[metrics]
d_cov = 2.0
d_match = 3.0
```

These are starting values. Tune them on the calib split and record each change in STATUS.md.

## 12. CLI

```
athena track --seq SEQ --sensors a,b,c [--name NAME] [--offset radar=0.05]
athena align RUN_DIR
athena eval  RUN_DIR
athena bench --seq SEQ --sensors a,b,c [--name NAME]
athena replay RUN_DIR [--viewer-gif]
athena vision --seq SEQ MODEL FRAME [FRAME ...]
athena sim   [--seed N]        # writes synthetic streams for demos and tests
```

`athena track` writes a run directory (§6) and prints its path on the last line.
`athena bench` runs the same tracker on two logical CPUs from the current Linux affinity mask and sets PyTorch to two threads. It writes the run directory and its `latency.json`.
`athena replay` reads an existing run and writes a Rerun recording with one timed entity per track and a headless GIF of track histories. With `--viewer-gif`, it also captures the 3D view from the Rerun recording. Viewer capture requires a working graphics backend such as Vulkan with Mesa lavapipe. The command prints the selected GIF path on the last line.
`athena vision` reads timestamped PNG samples and writes `camera.npz` under a new run directory. It uses the left-camera dimensions in `data/streams/<seq>/calib.json` and the score and covariance settings in `athena.toml`.

## 13. Testing

| Layer | Tests |
|---|---|
| geometry | omni with `ξ = 0` and zero distortion equals pinhole projection; omni is scale-invariant along a ray; SE(3) compose and inverse; spherical round trip |
| models | `H` matches finite differences for every kind (hypothesis); angle wrap |
| ekf | a linear-Gaussian case matches the closed-form KF; P stays symmetric positive definite |
| tracker | gating rejects outliers; IDs are monotonic; tentative tracks are deleted; pixel-only input never initiates |
| align | Umeyama recovers a random SE(3); the δ search recovers an injected offset (synthetic) |
| metrics | hand-computed tiny cases |
| e2e | synthetic scenario meets the §8 bounds |
| data (`-m data`) | stream schema validation; time is monotonic per stream |

CI runs everything except `-m data` on every push.
