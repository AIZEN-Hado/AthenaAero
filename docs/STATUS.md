# STATUS

**Updated:** 2026-12-13
**Milestone:** M2 extraction with fitted extrinsics (ADR-021). M4's synthetic criterion passed on `main` (ADR-022).
**Branch:** `m2-extract` (validation)

## Done

- Agent guide (`AGENTS.md`, `CLAUDE.md`), PRD, TRD, architecture, data notes, plan, runbook, decisions.
- Python 3.11 package and locked dependencies, TRD §11 defaults, push CI, devcontainer and package import smoke test.
- M0 passed locally and in [push CI](https://github.com/AIZEN-Hado/AthenaAero/actions/runs/49113448084).
- GitHub reports public visibility (O4), so ADR-006's public-repo path applies.
- The `KAGGLE_API_TOKEN` Actions secret and `KAGGLE_USERNAME` variable are present (O2 and O3). The owner authorized workflow dispatch (O5).
- The Kaggle workflow pins the CLI and the source commit, polls a specific kernel version, and allowlists the probe reports and logs. ADR-012 keeps streams in private Kaggle outputs.
- M1 local checks: Ruff format reported `3 files left unchanged`, Ruff lint reported `All checks passed!`, Pyright reported `0 errors, 0 warnings, 0 informations`, and pytest reported `1 passed in 0.15s`. The package wheel imports on Python 3.12, and the workflow's render step produced valid probe metadata and Python source.
- [M1 push CI](https://github.com/AIZEN-Hado/AthenaAero/actions/runs/49114603089) succeeded. GitHub CLI dispatch, run monitoring, and artifact download worked.
- After the CLI dependency fix, Ruff format reported `3 files left unchanged`, Ruff lint reported `All checks passed!`, Pyright reported `0 errors, 0 warnings, 0 informations`, and pytest reported `1 passed in 0.08s`.
- The CLI fix passed [push CI](https://github.com/AIZEN-Hado/AthenaAero/actions/runs/49120647945), and the refreshed token authenticated successfully. The package wheel built and imported on Python 3.13 after updating the version constraint. The full local check chain repeated the same summary lines.
- M1 acceptance passed. The Kaggle probe recorded two Tesla T4 GPUs, CUDA 13.0 driver support, 20,940,558,336 free bytes and a successful TensorRT 11.5.0.63 installation and import. [Probe run](https://github.com/AIZEN-Hado/AthenaAero/actions/runs/49121056615)
- M2 inventory resolved Q1–Q4 and checked TF in both Mavic3 bags. `athena/data/` has CSR read/write validation, calib-frame voxel occupancy and radius clustering. Local tests passed, and the [M2 validation branch CI](https://github.com/AIZEN-Hado/AthenaAero/actions/runs/49123760167) passed.
- M3 adds frozen TOML configuration, SE(3) and camera geometry, CV motion, three measurement models, the Joseph-form EKF, and a seeded simulator. The finite-difference Jacobian, linear Kalman filter, covariance and geometric invariant tests passed. [M3 push CI](https://github.com/AIZEN-Hado/AthenaAero/actions/runs/49126105631) succeeded on `main`.
- The owner resolved OQ-9: fit the Mavic3 sensor extrinsics on the calib split (ADR-021). The owner also approved starting M4's synthetic criterion before M2 finishes (ADR-022).
- M4 adds `athena/tracker.py`, with tests for outlier gating, monotonic IDs, deletion of tentative tracks, pixel-only non-initiation, and the TRD §8 synthetic bounds on seed 3. The simulator drops pixel detections outside the camera's view (ADR-023). Locally, pytest reported `19 passed, 1 warning in 7.22s`, and [M4 push CI](https://github.com/AIZEN-Hado/AthenaAero/actions/runs/49129130613) succeeded on `main`.
- `main` (M3 and M4) is merged into `m2-extract`.
- M2 acceptance passed in the [extract run](https://github.com/AIZEN-Hado/AthenaAero/actions/runs/49129822450): `pytest -m data` reported `1 passed, 24 deselected in 5.22s`, and the private streams total 5,615,522 bytes. DATA §4 records the evidence. The extrinsic fits are provisional: LiDAR has 186 of 509 inlier frames with a 0.540 m RMS residual, and radar has 196 of 334 with 0.531 m. The reports are in `runs/20261213T154708Z-m2-extract/`.
- ADR-021 is implemented: `athena/align.py` (Umeyama plus seeded RANSAC with one inlier per frame) and an `[align] inlier_m` config section. Property tests cover recovering a random SE(3) and rejecting clutter. In a local synthetic smoke run of the extract functions, the fit recovered the sensor pose within 0.025° and 2.3 mm. Tracking uses `B = W` (ADR-024).
- The extract job now writes `lidar.npz`, `radar.npz`, `gt.npz`, `calib.json` and 20 sample frames to its private output. The workflow downloads the streams into the runner workspace, checks that they are under 200 MB, and runs `pytest -m data`. Local checks: Pyright reported `0 errors, 0 warnings, 0 informations`, and pytest reported `24 passed, 1 skipped, 1 warning in 7.26s`.

## Next

- Improve the provisional extrinsic fit on the calib split. Look at LiDAR clutter first (about 53 detections per frame suggests the background model leaks), then search the time offset per TRD §7, and record each change in the tuning log.
- Merge `m2-extract` into `main` once the owner accepts M2.
- After the M2 streams exist: `athena track`, the run directory and `viz.py`, then the real-data M4 criterion (`--sensors lidar`).

## Results so far

The [successful probe](https://github.com/AIZEN-Hado/AthenaAero/actions/runs/49121056615) verified `KAGGLE_API_TOKEN`, Python 3.13.16, two Tesla T4 GPUs, driver CUDA support through 13.0, and 20,940,558,336 free bytes. TensorRT 11.5.0.63 installed and imported. The run reports are in `runs/20261213T142332Z-kaggle-probe/`.

Tracking results are pending.

The [M2 inventory](https://github.com/AIZEN-Hado/AthenaAero/actions/runs/49124444995) is recorded in `runs/20261213T145615Z-m2-inventory/`. See DATA §4 for its file and frame evidence. Real streams passed validation in the extract run.

## Tuning log

*(Write each parameter change here with its run id and the calib-split metric that justified it.)*
