# AthenaAero

**Asynchronous 3D tracking with LiDAR, mmWave radar, and a fisheye camera.** AthenaAero updates a drone’s estimated position whenever a sensor delivers a measurement. The project includes a reproducible flight simulator and a separate evaluation on the MMAUD Mavic3 recording against Leica ground truth.

[**Open the interactive flight study ↗**](https://athenaaero-flight-study.zoe199878.workers.dev) · [Mavic3 results](#results) · [Reproduce the project](#reproduce)

[![Animated 3D flight study showing the fused track in green following the simulator’s dotted blue reference trajectory.](docs/showcase/flight.gif)](https://athenaaero-flight-study.zoe199878.workers.dev)

### Inside the simulated flight

The dotted blue line shows the full reference flight. The green trace follows the confirmed track matched to that reference as the flight unfolds. Vertical guides show its height above the displayed reference plane. With seed 3, the simulator recorded **11.95 seconds** of flight. The matched track’s 3D position RMSE was **0.104 m** across sampled timestamps.

![Synchronized sensor arrivals and position error across the same flight. The vertical cursor advances over LiDAR, radar and camera scans while the adjacent chart traces error in metres.](docs/showcase/signals.gif)

Read the two panels at the same timestamp. Each mark on the left is a scan on a sensor’s clock. On the right, the green dot gives the distance between the fused estimate and the simulator’s known position. Scrub the interactive replay to inspect an individual update, or select half speed to follow several in sequence.

The browser interpolates positions for playback. The scan marks and error values come directly from the recorded simulation samples. The Mavic3 results below use a separate field recording. [Simulation source](athena/sim.py) · [Fusion test](tests/test_tracker.py) · [Replay samples](showcase/assets/simulation.json)

## Highlights

- **One measurement contract for every sensor.** Each sensor model is a few lines of torch, and the EKF Jacobians come from autodiff, checked against finite differences.
- **Asynchronous fusion.** Every scan is filtered at its own timestamp. Sensor clock offsets are estimated, not assumed.
- **Honest evaluation.** Alignment, offsets and tuning use the first 30% of the sequence. Tracking accuracy is reported on the remaining 70%.
- **Real-time budget.** Tracker runs are measured against a 10 ms p99 per-scan budget on two CPU cores. Detector latency is measured with TensorRT FP16.

## Results

Mavic3 eval split (the last 70%). All six rows use the same LiDAR-derived alignment and the streams from the RunPod rerun at commit `e71e6ea`. Calibration, clock offsets, tuning and detector training used the first 30% only. The results and individual run paths are in `runs/20261214T221648Z-runpod-m8/ablation.json`.

| Sensors | 3D RMSE (m) | Coverage @2 m | ID switches | False tracks/min | NEES |
|---|---:|---:|---:|---:|---:|
| LiDAR | 0.275 | 0.431 | 2 | 10.1 | 1.1 |
| Radar | 0.977 | 0.279 | 4 | 3.0 | 32.1 |
| LiDAR + radar | 0.656 | 0.718 | 9 | 12.6 | 12.8 |
| LiDAR + camera | 0.729 | 0.562 | 1 | 10.1 | 12.1 |
| Radar + camera | 0.941 | 0.279 | 15 | 2.5 | 25.6 |
| LiDAR + radar + camera | 0.761 | 0.839 | 11 | 12.6 | 16.6 |

- **Three-sensor fusion covers the most scans.** Coverage reaches 83.9%, compared with 43.1% for LiDAR alone. LiDAR alone has the lowest matched position error at 0.275 m RMSE.
- **The camera's effect depends on the other sensors.** Adding it to LiDAR raises coverage from 43.1% to 56.2% and lowers ID switches from two to one. Adding it to radar leaves coverage at 27.9% and raises ID switches from four to 15.
- **Radar calibration is limited by range.** The 95% bootstrap rotation bound is 4.3°. The fit uses observations within 7 m and the median eval range is about 18 m (ADR-032). The raw audit found zero range matches within 1 m in 144 calibration scans with expected range of at least 14 m. See DATA §4.

The calibration-only camera confirmation gate reduced false tracks from 3.54 per minute to zero, with coverage dropping from 68.1% to 64.5% and RMSE rising from 0.198 m to 0.661 m. The preselected rule required preserving baseline coverage, so the held-out ablation leaves the gate off. See `runs/20261214T221648Z-runpod-m8/gate_calibration.json` and ADR-035.

### Tracker benchmark on two RunPod CPU cores

The six runs pin two distinct Intel Xeon Gold 6133 cores and use two PyTorch threads. The reports are in `runs/20261214T221648Z-runpod-m8/summary/tracker/`.

| Sensors | p99 (ms) | Real-time factor | Peak RSS (MiB) |
|---|---:|---:|---:|
| LiDAR | 4.29 | 51.36× | 676.5 |
| Radar | 4.43 | 32.18× | 675.6 |
| LiDAR + radar | 5.91 | 19.33× | 694.4 |
| LiDAR + camera | 14.32 | 3.61× | 708.6 |
| Radar + camera | 12.42 | 4.08× | 702.9 |
| LiDAR + radar + camera | 14.30 | 3.15× | 739.4 |

The camera combinations miss the 10 ms p99 and 5× real-time targets on this host. The LiDAR and radar combinations meet both targets, and all six runs stay below 1 GB peak RSS. Those Xeon runs predate the batched-Jacobian speedup. A rerun on a RunPod AMD EPYC 9654, with the tracker pinned to two CPUs and two PyTorch threads (`runs/20261215T111550Z-runpod-cpu-bench/results.json`), measured p99 at 1.47 ms for LiDAR, 1.10 ms for radar and 1.45 ms for LiDAR + radar, at 126×, 91× and 60× real time, with peak RSS of at most 561 MB. Its metrics and calibration match earlier runs exactly. A camera rerun used the same Xeon Gold 6133 type as the slow runs, with a freshly trained detector (`runs/20261215T141000Z-runpod-camera-bench/results.json`): p99 9.22 ms (LiDAR + camera), 7.31 ms (radar + camera) and 9.41 ms (all three), at 6.4×, 6.9× and 5.1× real time. Every sensor combination now meets the 10 ms and 5× targets. Peak RSS on that GPU host was 1.01–1.04 GB, just over the 1 GB budget, against 0.54–0.56 GB on the CPU-only pod. That detector's accuracy differs from the published ablation (LiDAR + camera RMSE 0.714 m, recall 0.88), so these runs measure timing only. After the speedup, full fusion measures 6.15 ms p99 on two pinned i7 cores. The owner accepted two pinned CPUs on a 16-vCPU host for the two-CPU budget (ADR-041).

### Local tracker rerun after the EKF optimization

On two pinned i7-1255U cores, batched reverse-mode autodiff reduced full-fusion p99 from **12.04 ms to 6.15 ms** and raised throughput from **4.39× to 8.03×** real time. All 26,132 estimates retained their track IDs and timestamps. See `runs/20261215T064244Z-cpu-baseline/` and `runs/20261215T064451Z-cpu-jacrev/` (ADR-037).

| Sensors | p99 (ms) | Real-time factor | Run under `runs/` |
|---|---:|---:|---|
| LiDAR + camera | 5.64 | 9.93× | `20261215T064534Z-cpu-jacrev-lidar-camera` |
| Radar + camera | 5.19 | 10.79× | `20261215T064553Z-cpu-jacrev-radar-camera` |
| LiDAR + radar + camera (repeat) | 5.67 | 8.19× | `20261215T064618Z-cpu-jacrev-lidar-radar-camera` |

### Calibration (calib split; LiDAR and camera agree to the last digit locally, on Kaggle and on RunPod; radar locally and on RunPod)

| Sensor | Method | Clock offset | Fit |
|---|---|---|---|
| LiDAR → Leica | robust Umeyama + offset search (ADR-021) | -51.6 ms | RMS 0.062 m, 91/110 frames |
| Camera (left fisheye) | Wahba rotation on bearings, centre at the LiDAR (ADR-029) | -110 ms | RMS 0.34°, median 2.8 px |
| Radar | 24-mount search + seeded robust Umeyama (ADR-032) | -311 ms | RMS 0.257 m, 144/192 frames |

### Camera detector (RF-DETR Nano, 768 px)

The detector reports are in `runs/20261214T221648Z-runpod-m8/summary/`.

- **Training.** The calib split has 865 labelled frames. Labels are Leica GT projected through the fitted camera (ADR-030). The final detector matches 42 of 50 held-back calibration labels at the configured score threshold (84% recall).
- **TensorRT 11.5 FP16 on the NVIDIA RTX A4000.** p50 is 5.66 ms, about 177 FPS against a 30 FPS target. ModelOpt converted 1,380 of 1,422 nodes to FP16.
- **TensorRT 11.5 FP16 on the Kaggle Tesla T4, the planned target** ([run](https://github.com/AIZEN-Hado/AthenaAero/actions/runs/49513243890); `runs/20261215T100022Z-kaggle-infer/`). p50 is 10.44 ms and p90 10.64 ms, about 96 FPS against a 30 FPS target. That Kaggle training run matched 46 of 50 held-back calibration labels (92% recall). Its ONNX Runtime CPU p50 on two threads is 923 ms. It produced 4,162 detections in 4,162 of 5,091 frames, and the ONNX sample through `athena/vision.py` found the drone in 7 of 8 eval frames.
- **ONNX Runtime on two pinned Xeon cores.** p50 is 1,266 ms.
- **Camera stream.** 4,170 detections in 4,170 of 5,091 frames.

### Time sync: LiDAR clock offset injection

`runs/20261214T121822Z-offset-injection/`. A known shift is added to the LiDAR clock. `athena align` recovers it on the calib split, and `athena eval` reports eval RMSE with no correction applied.

| injected δ (ms) | eval RMSE (m) | coverage | recovered δ̂ − δ̂₀ (ms) | recovery error (ms) |
|---|---|---|---|---|
| 0 | 0.275 | 0.431 | 0.0 | 0.0 |
| 20 | 0.277 | 0.431 | 20.0 | 0.0 |
| 50 | 0.282 | 0.431 | 50.0 | 0.0 |
| 100 | 0.296 | 0.431 | 100.0 | 0.0 |
| 200 | 0.339 | 0.431 | 200.0 | 0.0 |

With one sensor, a clock shift moves every estimate's timestamp by exactly δ, so recovery is exact by construction. The table shows the cost of an uncorrected offset. The baseline δ̂₀ = −50 ms is the tuned filter's lag behind the drone, not a clock error: the measured clock offset is already applied. Recovering one sensor's offset against another needs a second fused sensor (ADR-025, ADR-028).

## Reproduce

GitHub Actions dispatches the Kaggle jobs. Retrieve the private measurement streams, including `camera.npz` from the inference output, before running the tracker and replay locally. See `docs/RUNBOOK.md`.

```bash
gh workflow run kaggle.yml -f job=extract      # dataset → measurement streams
uv sync && uv run pytest -q
uv run athena track --seq mavic3 --sensors lidar,radar,camera --name fused
uv run athena align runs/<run-id>
uv run athena eval runs/<run-id>                # metrics.json and plots/trajectory.png
uv run athena replay runs/<run-id> --viewer-gif # includes replay-viewer.gif
uv run athena bench --seq mavic3 --sensors lidar,radar
```

Run ONNX Runtime on timestamped PNGs with `uv run athena vision --seq mavic3 model.onnx path/to/sample/*.png`. Use the private FP32 RF-DETR export from Kaggle and the sequence's `calib.json`. The command writes a separate `camera.npz` under `runs/`.

## Docs

- `docs/PRD.md`: the problem, the goals and the scope
- `docs/TRD.md`: the math, the contracts, the metrics, the budgets
- `docs/ARCHITECTURE.md`: system design
- `docs/DATA.md`: what is known about the dataset
- `docs/DECISIONS.md`: why each design choice was made

## Civilian warning audit

`athena audit-alerts` evaluates previously recorded notices against independently reviewed presence intervals. It measures missed episodes, first-alert delay, repeats, and false alerts per reviewed hour of absence. Evaluating intervals captures whether a warning arrived during each episode. [Range-based evaluation research](https://proceedings.neurips.cc/paper/2018/hash/8f468c873a32bb0619eaeb2050ba45d1-Abstract.html)

Save a review as JSON. All times use seconds on the same clock. This example is synthetic.

```json
{
  "review_window_s": [0, 3600],
  "presence_intervals_s": [[600, 660], [1200, 1260], [1800, 1860]],
  "alert_times_s": [300, 610, 614, 1200, 1260, 2000]
}
```

```bash
uv run athena audit-alerts review.json
```

The command saves the input and `alert_metrics.json` under `runs/`. Each window must be fully reviewed. Use separate reviews for periods separated by unreviewed time. With zero reviewed time in the absence class, the false-alert rate is `null`. The existing Mavic3 tracker runs do not establish a field false-alert rate for civilian warnings.

## Data and licence

The code is MIT. MMAUD is © its authors under **CC BY-NC-SA 4.0**. It isn't redistributed here.

If you use the dataset, cite: Yuan et al., *MMAUD: A Comprehensive Multi-Modal Anti-UAV Dataset for Modern Miniature Drone Threats*, ICRA 2024.

This project covers detection and tracking research only. It includes no countermeasures.
