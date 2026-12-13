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

*Pending. Every number here will come from a recorded run in `runs/`.*

| Sensors | 3D RMSE (m) | Coverage @2 m | ID switches | False tracks/min | NEES |
|---|---|---|---|---|---|
| LiDAR | pending | pending | pending | pending | pending |
| Radar | pending | pending | pending | pending | pending |
| LiDAR + radar | pending | pending | pending | pending | pending |
| Radar + camera | pending | pending | pending | pending | pending |
| LiDAR + radar + camera | pending | pending | pending | pending | pending |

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
