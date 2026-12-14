# AthenaAero

**Asynchronous multi-sensor drone tracking on real recordings.** AthenaAero fuses LiDAR, mmWave radar and a fisheye camera from the [MMAUD](https://github.com/ntu-aris/MMAUD) anti-UAV dataset into one 3D track per drone. It's evaluated against Leica ground truth, which is accurate to the millimetre.

```
LiDAR / radar points ─► background model + clustering ─┐
Fisheye camera ─► RF-DETR (ONNX / TensorRT FP16) ───────┼─► time-ordered scans ─► EKF tracker ─► tracks
                                                        │     (per-sensor clock offsets)  (likelihood gating,
Leica GT ──────────────────────────────────────────────┘                               Hungarian, M-of-N)
                                    └─► SE(3) + time alignment (calib split) ─► metrics (eval split)
```

## Highlights

- **One measurement contract for every sensor.** Each sensor model is a few lines of torch, and the EKF Jacobians come from autodiff, checked against finite differences.
- **Asynchronous fusion.** Every scan is filtered at its own timestamp. Sensor clock offsets are estimated, not assumed.
- **Honest evaluation.** Alignment, offsets and tuning are fitted on the first 30% of each sequence. Every metric is reported on the remaining 70%.
- **Real-time budget.** p99 ≤ 10 ms per scan on 2 vCPU. Detector latency is measured with TensorRT FP16.

## Results

Mavic3 eval split (the last 70%). The radar-only row comes from `runs/20261214T214807Z-bench-local-radar/metrics.json`. The other completed rows come from `runs/20261214T213432Z-runpod-m7/results.json`. Calibration, clock offsets, tuning and detector training used the first 30% only.

| Sensors | 3D RMSE (m) | Coverage @2 m | ID switches | False tracks/min | NEES | Tracker p99 (ms) |
|---|---|---|---|---|---|---|
| LiDAR | 0.275 | 0.431 | 2 | 10.1 | 1.1 | 2.1 |
| Radar | 0.977 | 0.279 | 4 | 3.0 | 32.1 | 1.5 |
| LiDAR + radar | 0.656 | 0.718 | 9 | 12.6 | 12.8 | 2.0 |
| LiDAR + camera | 0.410 | 0.524 | 1 | 10.1 | 9.4 | 5.8 |
| LiDAR + radar + camera | 0.638 | 0.801 | 13 | 12.6 | 15.1 | 6.4 |
| Radar + camera | pending | pending | pending | pending | pending | pending |

**What the table shows:**
- **Each sensor added more coverage.** LiDAR sees the drone in about half the eval frames. Radar fills its gaps (coverage 0.43 → 0.72), and all three sensors reach 0.80.
- **The camera is the most accurate addition.** It raises coverage, cuts ID switches to 1, and keeps p99 under the 10 ms budget.
- **Radar trades accuracy for coverage.** Its rotation is known only to ±4.3° (95% bootstrap). It was fitted at near range (≤ 7 m) and is used at about 18 m in the eval split, which amounts to about 1.35 m of error and explains the higher RMSE, ID switches and NEES (ADR-032). Calibrating the radar at longer range is the clear next step.
- **Runs with LiDAR produce about 10–13 false tracks per minute.** `tracker.confirm_with` can require camera evidence before confirmation. Its Mavic3 calibration-split comparison is pending.

### Tracker benchmark on two local CPU cores

The `bench-local-*` runs pin two distinct i7-1255U cores and use two PyTorch threads. Each run meets the tracker budgets of p99 ≤ 10 ms, ≥ 5× real time and peak RSS < 1 GB. A separate Codespace measurement is pending.

| Sensors | p99 (ms) | Real-time factor | Peak RSS (MiB) | Run under `runs/` |
|---|---:|---:|---:|---|
| LiDAR | 2.03 | 111.4× | 381.5 | `20261214T214800Z-bench-local-lidar` |
| Radar | 1.51 | 80.0× | 381.3 | `20261214T214807Z-bench-local-radar` |
| LiDAR + radar | 1.95 | 51.9× | 400.6 | `20261214T214815Z-bench-local-lidar-radar` |

### Calibration (calib split; LiDAR and camera agree to the last digit locally, on Kaggle and on RunPod; radar locally and on RunPod)

| Sensor | Method | Clock offset | Fit |
|---|---|---|---|
| LiDAR → Leica | robust Umeyama + offset search (ADR-021) | -51.6 ms | RMS 0.062 m, 91/110 frames |
| Camera (left fisheye) | Wahba rotation on bearings, centre at the LiDAR (ADR-029) | -110 ms | RMS 0.34°, median 2.8 px |
| Radar | 24-mount search + seeded robust Umeyama (ADR-032) | -311 ms | RMS 0.257 m, 144/192 frames |

### Camera detector (RF-DETR Nano, 768 px)

- **Training:** 865 labelled calib frames. Labels are Leica GT projected through the fitted camera (ADR-030). The validation recall is 0.92 on far, small drones (median 15 px).
- **TensorRT 11.5 FP16 (NVIDIA RTX A4000):** p50 5.14 ms, about 195 FPS (target ≥ 30). An RTX A4000 on RunPod stands in for the planned T4.
- **ONNX Runtime CPU, 2 threads:** p50 1021 ms. At 768 px the detector needs a GPU; the tracker does not.
- **Camera stream:** 4202 detections in 4195 of 5091 frames.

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

Everything runs in the cloud (GitHub Actions → Kaggle, plus a Codespace). See `docs/RUNBOOK.md`.

```bash
gh workflow run kaggle.yml -f job=extract      # dataset → measurement streams
uv sync && uv run pytest -q
uv run athena track --seq mavic3 --sensors lidar,radar,camera --name fused
uv run athena align runs/<run-id> && uv run athena eval runs/<run-id>
uv run athena replay runs/<run-id>             # replay.rrd and replay.gif
uv run athena bench --seq mavic3 --sensors lidar,radar
```

## Docs

- `docs/PRD.md`: the problem, the goals and the scope
- `docs/TRD.md`: the math, the contracts, the metrics, the budgets
- `docs/ARCHITECTURE.md`: system design
- `docs/DATA.md`: what is known about the dataset
- `docs/DECISIONS.md`: why each design choice was made

## Data and licence

The code is MIT. MMAUD is © its authors under **CC BY-NC-SA 4.0**. It isn't redistributed here.

If you use the dataset, cite: Yuan et al., *MMAUD: A Comprehensive Multi-Modal Anti-UAV Dataset for Modern Miniature Drone Threats*, ICRA 2024.

This project covers detection and tracking research only. It includes no countermeasures.
