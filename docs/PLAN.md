# PLAN: one-day build

The times are wall-clock targets for an agent working with the owner nearby. Kaggle jobs run in parallel with local work wherever the dependencies allow. Each milestone ends with its acceptance criteria shown by commands that actually ran, and with `docs/STATUS.md` updated.

## 0. Owner actions (before M1)

| # | Action | Where |
|---|---|---|
| O1 | Verify your phone number on Kaggle (needed for GPU and internet in kernels) | kaggle.com › Settings |
| O2 | Add secret `KAGGLE_API_TOKEN` (the `KGAT_…` token) | GitHub repo › Settings › Secrets and variables › Actions › Secrets |
| O3 | Add variable `KAGGLE_USERNAME` (your Kaggle handle, not secret) | same page › Variables |
| O4 | Make the repo public, or approve the private fallback (ADR-006) | GitHub repo › Settings |
| O5 | Allow the agent to run `gh workflow run` / `gh run download`, or be ready to press "Run workflow" | — |

## 1. Milestones

### M0: Scaffold (0:00–0:30)

Build:
- `pyproject.toml` (uv, Python 3.11), with deps from AGENTS.md
- ruff and pyright configs, a pytest marker `data`
- `athena.toml`
- `.github/workflows/ci.yml` (ruff, pyright, pytest on push)
- `.devcontainer/devcontainer.json` (Python 3.11 + uv)

Accept: `uv sync && uv run ruff check . && uv run pyright && uv run pytest -q` passes locally and in CI, with a placeholder test removed once real tests exist.

### M1: Kaggle bridge (0:30–1:15)

Build:
- `.github/workflows/kaggle.yml` (RUNBOOK §2)
- `kaggle/probe/{kernel-metadata.json.tmpl, main.py}`
- `main.py` writes `env.json`

Accept:
- The `probe` run succeeds.
- The artifact `env.json` shows the GPU name, the CUDA version, whether TensorRT can be imported or installed, and free disk.
- Auth works with `KAGGLE_API_TOKEN`, or the fallback is recorded in DECISIONS.

### M2: Data discovery and extraction (1:15–2:45)

Build:
- `kaggle/extract/main.py`, which:
  1. downloads V1 Mavic3 and the calibration files (DATA §2)
  2. writes `inventory.json`, answering Q1–Q4 and Q7
- Then `athena/data/mmaud.py`, `athena/data/detect.py`, `athena/data/streams.py`. The job produces `lidar.npz`, `radar.npz`, `gt.npz` and `calib.json`, plus 20 sample frames.

Accept:
- DATA §4 is filled with evidence.
- `pytest -m data` passes on the streams downloaded into the workflow's temporary workspace (schema valid, time monotonic).
- The private Kaggle streams output is under 200 MB.

### M3: Core math (parallel with M2's Kaggle wait; 1:15–2:45)

Build: `types.py`, `config.py`, `geometry.py`, `models.py`, `ekf.py`, `sim.py`, with property tests.

Accept:
- The Jacobian finite-difference test passes for `pos3`, `radar` and `pixel`.
- The linear-Gaussian EKF matches the closed-form KF.
- The omni invariants hold.

### M4: Tracker (2:45–4:15)

Build: `tracker.py`, `cli.py track`, run-directory output, `viz.py`.

Accept:
- The synthetic end-to-end test meets the TRD §8 bounds.
- `athena track --seq mavic3 --sensors lidar` produces confirmed estimates on real data.

### M5: Alignment and evaluation (4:15–5:30)

Build: `align.py`, `metrics.py`, `cli.py align|eval`, plots.

Accept:
- Umeyama and δ property tests pass.
- On Mavic3, `align.json` reports a residual, and `metrics.json` has every TRD §8 metric on the eval split for the `lidar`, `radar` and `lidar+radar` runs.

### M6: Time sync (5:30–6:15)

Build: the GT-based LiDAR–Leica offset search, the LiDAR offset-injection experiment, and the mean-NIS estimator kept as a tool (TRD §7, ADR-028).

Accept:
- The synthetic GT-based recovery error is ≤ 5 ms.
- On real data, a table with the injected δ, the eval RMSE and the recovery error goes into `runs/` and the README.

### M7: Camera detector (Kaggle, starts once M5 gives a calib-split LiDAR track; 4:30–7:30 wall time)

Build:
- `kaggle/train/main.py`: labels from TRD §10, RF-DETR Nano, ONNX export
- `kaggle/infer/main.py`: TensorRT FP16 engine and benchmark, `camera.npz` pixel stream
- `athena/vision.py` for running ONNX Runtime locally on sample frames

Accept:
- `train_metrics.json` (calib-split validation only)
- `bench.json` with TensorRT FP16 and ORT CPU latency
- `camera.npz` passes the schema test

### M8: Fusion, ablation, report (7:30–9:00)

Build: runs for all TRD §8 ablation sets, `athena bench`, the README results section, `replay.rrd`, and a short demo GIF made from the Rerun replay.

Accept:
- Every number in the README comes from `runs/`.
- `athena bench` meets TRD §9, or the README states the measured shortfall.

### M9: Airspace Monitor showcase (after M8)

Build: `athena monitor <run>` exports the aligned confirmed tracks, a protected zone (a vertical cylinder about the rig's LiDAR origin, set in `[monitor]` of `athena.toml`), zone notices (ADR-044) and a measured alert audit (ADR-038) to `monitor.json`. Presence episodes come from Leica inside the zone, and alerts are confirmed-track entries. Both use the eval split only. `showcase/monitor.html` replays the file as a monitoring console with a plan map, zone, track list, event log, audit card, sensor activity and a JSON incident report.

Accept:
- A unit test covers zone intervals: entry, exit, re-entry and a track that starts inside.
- `monitor.json` comes from a recorded run, and every number on the console page is read from it or from `field-study.json`.
- The page states that it replays recorded data, and that a radius changed in the browser re-scores the display only. The measured audit applies to the exported radius.
- Ruff, Pyright and pytest pass. The page renders without console errors at desktop and phone width.

### M10: Clutter suppression and a second recording (after M9)

Build: two tracker rules for clutter, tuned on the Mavic3 calib split only. `tracker.sustain_after_s` deletes a track that no position sensor (LiDAR or radar) has updated within that time, so camera bearings alone cannot keep it alive. `tracker.report_min_z_m` withholds confirmed estimates below that height in `B`. Then V1 M300 streams are extracted locally (LiDAR, radar, Leica). The extrinsics are fitted on its own calib split with the unchanged ADR-021/032 procedure, and the LiDAR, radar and LiDAR + radar runs use the final `athena.toml` with no retuning.

Accept:
- Unit tests cover both rules.
- The calib sweep is recorded under `runs/`. Its preregistered rule: minimise calib false tracks per minute while calib coverage stays within 0.01 of the baseline, with ties going to the lighter setting.
- Every Mavic3 ablation row is re-run with the chosen values and reported on the eval split beside the M8 numbers.
- The M300 eval-split metrics are reported as they come out, including any failure.
- Ruff, Pyright and pytest pass.

### M11: Adaptive clutter rejection and a clean third recording (after M10)

Build: a causal persistence filter on LiDAR and radar detections. A detection is dropped when its cell of `detect.<sensor>.persist_cell_m` held detections in more than `persist_frac` of the frames in the trailing `persist_window_s`. Settings come from the Mavic3 and M300 calib splits only. M300's eval split showed the failure mode: persistent ground-level detections that were absent during its calib split. It is therefore labelled design data, not a test. V1 Phantom4 (`Pham4`) is extracted only after the settings are frozen and is scored once with no changes.

Accept:
- A unit test covers the filter: a persistent cell is removed, while a moving target and a first visit are kept.
- The calib sweep is under `runs/`. Its preregistered rule: remove the most calib non-drone detections (more than 3 m from Leica), while each calib split's LiDAR and LiDAR + radar coverage stays within 0.01 of its baseline. Ties go to the milder setting.
- The Mavic3 sets, the M300 sets (design data) and the Phantom4 sets (clean test) are reported on their eval splits as they come out.
- Ruff, Pyright and pytest pass.

### M12: Joint radar calibration across recordings (after M11)

Build: `align.joint_fit` estimates one radar pose shared by the Mavic3, M300 and Phantom4 calib splits, with one clock offset per recording. It alternates robust Umeyama on the pooled pairs with an offset search that holds the pose fixed. The seed is the axis-aligned mount that hits the most pooled calib frames. Each recording's calib split alone sees the drone only within 7 m, so its rotation is weakly constrained: the per-recording radar fits disagree by 26–146° while the LiDAR fits agree within 1.3°. V1 Mavic2 is extracted and scored only after the joint calibration is committed.

Accept:
- A unit test recovers a shared pose and two clock offsets among clutter.
- Preregistered adoption rule: each leave-one-recording-out pose agrees with the all-recording pose within 5° and 0.3 m. If it does not, the joint fit is reported and not adopted.
- If adopted, the radar sets on Mavic3, M300 and Phantom4 are re-scored on their eval splits. Their calib splits fed the fit, and their eval splits informed the diagnosis. Mavic2 is the clean test.
- Ruff, Pyright and pytest pass.

Outcome and revision (M12b): the joint fit failed its rule (leave-one-out 8.4° and 6.0°), and every clock offset ran to the ±0.5 s bound. A second preregistered attempt, a dedicated calibration flight on M300 whose two halves had to agree within 5° and 0.3 m, also failed (21.8°, 2.1 m). Every disagreement turned out to be roll about the radar boresight (axis alignment 0.89–0.99): the radar sees the drone almost only near boresight. The M300 long-range fits put the radar axes parallel to the LiDAR axes within 1.4–1.5°. M12b therefore fixes the radar rotation to the recording's LiDAR rotation (parallel mount) and fits only the radar translation and clock offset on each calib split. Preregistered adoption rule for M12b: on every calib split, the fixed-rotation fit keeps at least 90% of the free fit's inlier frames at an RMS of 0.35 m or less. Mavic2 stays the clean test.

## 2. Critical path

```
O1–O4 → M1 → M2 ──────────────► M4 → M5 → M6 → M8
             M3 (parallel) ──┘          └► M7 (Kaggle, parallel) ┘
```

## 3. Cut lines (if the day runs short)

1. **The minimum demo:** M0–M5 with LiDAR and radar. It shows fusion, alignment and an honest evaluation.
2. **Next:** M6, the time sync. Cheap, and it maps directly to "calibrate and time-sync sensors".
3. **Then:** M7 and M8 with the camera.

Never cut tests, evaluation discipline, or the honesty of the README to make a time box.

## 4. Stretch backlog (after day one)

| ID | Item | Value |
|---|---|---|
| S1 | Phantom4 sequence, no retuning | Generalisation evidence |
| S2 | Audio DOA from V2/V3 WAV + GT, `doa` model | Acoustic modality |
| S3 | JPDA association | Clutter robustness |
| S4 | IMM (CV + coordinated turn) | Manoeuvring drones |
| S5 | C++ EKF and gating core with nanobind, parity tests | C++ skills, speed |
| S6 | ROS 2 replay node with a reorder buffer, in a Codespace devcontainer | ROS 2 skills, live-style input |
| S7 | Extrinsic refinement of `T_radar,B` by least squares on matched detections | Calibration depth |
| S8 | RF classifier on DroneRF, labelled as not fused | Covers the RF modality honestly |
