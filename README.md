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

Mavic3, eval split (the last 70%), from `runs/20261213T193208Z-lidar-sizefilter/`. Every number comes from a recorded run in `runs/`.

| Sensors | 3D RMSE (m) | Coverage @2 m | ID switches | False tracks/min | NEES |
|---|---|---|---|---|---|
| LiDAR | 0.275 | 0.431 | 2 | 10.1 | 1.08 |
| Radar | blocked: no verified radar extrinsic (ADR-025) | | | | |
| LiDAR + radar | blocked (ADR-025) | | | | |
| Radar + camera | blocked (ADR-025, camera extrinsic pending) | | | | |
| LiDAR + radar + camera | blocked (ADR-025, camera extrinsic pending) | | | | |

- **Extrinsic:** the LiDAR is fitted to Leica on the calib split with an RMS of 0.062 m and a clock offset of −51.6 ms. Kaggle and a local run give identical values.
- **Where it falls short:** LiDAR detects the drone in about half the eval frames, which limits coverage. The remaining false tracks are drone-sized clusters, so geometry can't reject them; camera classification is the planned fix. NEES below 3 means the filter is conservative.
- **Latency and memory:** on 2 pinned cores of an i7-1255U (`taskset -c 0,1`, 2 torch threads; `runs/20261214T185749Z-bench-2core/`): p50 0.13 ms and p99 2.83 ms per scan, 64.6× real time, 378 MB peak RSS. That meets the TRD §9 budgets (≤ 10 ms, ≥ 5×, < 1 GB). This is not yet measured on a 2-vCPU Codespace, whose cores are likely slower. The first scan adds a one-off PyTorch warm-up of about 1.4 s.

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
