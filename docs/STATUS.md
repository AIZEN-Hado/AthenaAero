# STATUS

**Updated:** 2026-12-14
**Milestone:** M6 time sync done (ADR-028). M2–M5 are done for LiDAR. `main` is at the CI- and Kaggle-verified `c6173a4`.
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
- The owner asked for more precision. On a local copy of the pinned revision, a time-shifted GT null showed that the first LiDAR fit was chance. Per-sensor detector settings (ADR-026) and the TRD §7 offset search give an RMS of 0.062 m, with 95% bootstrap bounds of 0.62° and 4.1 cm. Radar has no verified fit, and the owner chose LiDAR-only fusion for Mavic3 (ADR-025). Evidence: `runs/20261213T185454Z-extrinsic-diagnostics/`. LiDAR has detections in 27% of calib frames and 48% of eval frames.
- The [Kaggle extract run](https://github.com/AIZEN-Hado/AthenaAero/actions/runs/49150205105) reproduced the local LiDAR fit exactly: δ = −0.0517 s, 93 of 138 inlier frames, an RMS of 0.0623 m and a median of 0.0537 m. Its `pytest -m data` reported `1 passed, 25 deselected in 4.98s`, and the private streams total 138,596 bytes. The reports are in `runs/20261213T185910Z-m2-extract/`.
- M4's real-data criterion passed locally. `athena track --seq mavic3 --sensors lidar --name lidar` wrote `runs/20261213T190248Z-lidar/`, with 1504 confirmed estimates over the whole sequence. A sanity check, not the M5 metrics: estimates within 3 m of GT have a 0.093 m median error, but only 35% of eval-split estimates are within 3 m. The run has 34 confirmed tracks, and 3 different tracks covered the drone. `scans()` in `streams.py` and `athena/cli.py` were added. Local checks: Pyright reported `0 errors, 0 warnings, 0 informations`, and pytest reported `28 passed, 1 deselected, 1 warning in 13.99s`, with `-m data` reporting `1 passed`. `viz.py` is deferred.
- M5 passed for LiDAR, with metrics in `runs/20261213T192116Z-lidar/`. `athena align` checks the identity (ADR-024): its residual is 0.143 m over 156 calib inliers, against 0.136 m for a free refit. `athena eval` reported, on the eval split, an RMSE of 0.145 m, coverage of 0.40, 2 ID switches, 13.6 false tracks per minute, 11.1 s to confirm, a NEES of 0.95, and latency of 0.16 ms p50, 14.4 ms p99 and 35× real time. The radar and `lidar+radar` M5 runs are blocked by ADR-025. pytest reported `29 passed, 1 deselected, 1 warning in 14.79s`.
- Tracker tuning: a 240-config calib-split sweep (`runs/20261213T192321Z-tune-sweep/`) chose 2-of-3 confirmation, a 3.0 s deletion time and q = 1.0. One eval run (`runs/20261213T192548Z-lidar-tuned/`) against the untuned baseline: false tracks fell from 13.6 to 9.6 per minute and coverage rose from 0.40 to 0.43, with ID switches unchanged at 2. RMSE rose from 0.145 to 0.270 m, because longer coasting keeps drifting predictions, and p99 latency rose from 14.4 to 20.0 ms. The eval split was not used to choose the values. RunPod wasn't used: no credentials are available, and the local sweep took 27 s.
- The owner kept the tuned values. Profiling showed that 72% of tracker time went to per-pair `jacfwd` setup and 12% to `chi2.ppf`. Innovation and gating now batch all track × measurement pairs per scan. `runs/20261213T192853Z-lidar-vectorised/` reproduces the tuned run's estimates within 5e-14, with identical IDs and metrics. p99 latency fell from 19.9 to 6.1 ms, meeting the 10 ms budget, and the real-time factor rose from 28× to 53×.
- Size filter (tuning log): eval run `runs/20261213T193208Z-lidar-sizefilter/`. False tracks went from 9.6 to 10.1 per minute and coverage from 0.429 to 0.431, while p99 latency fell to 3.5 ms. The calib gain didn't carry over, so the eval false tracks are compact objects. The local re-extraction refitted the LiDAR extrinsic: 91 of 110 inliers, an RMS of 0.062 m and δ = −0.0516 s.
- The [Kaggle extract run](https://github.com/AIZEN-Hado/AthenaAero/actions/runs/49153891018) with the size filter reproduced the local fit exactly (698 detections, 91 of 110 inliers, RMS 0.0621 m, δ = −0.0516 s). `pytest -m data` reported `1 passed, 30 deselected in 4.47s`, and the streams total 126,376 bytes. CI passed on `c6173a4`, and `main` was fast-forwarded to it.
- M6 is re-scoped by the owner (ADR-028). `athena track --offset` and the `run()` NIS log are added, with `sensor_offset` kept and tested at its measured limit. The synthetic GT-based recovery test meets ≤ 5 ms. Real-data injection (`runs/20261214T121822Z-offset-injection/`, also in the README): eval RMSE goes 0.275 → 0.277 → 0.282 → 0.296 → 0.339 m for 0, 20, 50, 100 and 200 ms. Recovery is exact by construction with one sensor. δ̂₀ = −50 ms is filter lag, not clock error. pytest reported `31 passed, 1 deselected, 1 warning in 17.00s`.
- ADR-021 is implemented: `athena/align.py` (Umeyama plus seeded RANSAC with one inlier per frame) and an `[align] inlier_m` config section. Property tests cover recovering a random SE(3) and rejecting clutter. In a local synthetic smoke run of the extract functions, the fit recovered the sensor pose within 0.025° and 2.3 mm. Tracking uses `B = W` (ADR-024).
- The extract job now writes `lidar.npz`, `radar.npz`, `gt.npz`, `calib.json` and 20 sample frames to its private output. The workflow downloads the streams into the runner workspace, checks that they are under 200 MB, and runs `pytest -m data`. Local checks: Pyright reported `0 errors, 0 warnings, 0 informations`, and pytest reported `24 passed, 1 skipped, 1 warning in 7.26s`.

## Next

- Merge `m2-extract` into `main` once the owner accepts M2.
- Remaining false tracks are drone-sized, so geometry can't separate them. Camera classification (M7) is the fix, and it needs a verified camera extrinsic first.
- M7 needs a camera extrinsic before it can build labels. Options: fit the camera to Leica on the calib split from detections in sample frames, or ask the MMAUD authors.

## Results so far

The [successful probe](https://github.com/AIZEN-Hado/AthenaAero/actions/runs/49121056615) verified `KAGGLE_API_TOKEN`, Python 3.13.16, two Tesla T4 GPUs, driver CUDA support through 13.0, and 20,940,558,336 free bytes. TensorRT 11.5.0.63 installed and imported. The run reports are in `runs/20261213T142332Z-kaggle-probe/`.

Tracking results are pending.

The [M2 inventory](https://github.com/AIZEN-Hado/AthenaAero/actions/runs/49124444995) is recorded in `runs/20261213T145615Z-m2-inventory/`. See DATA §4 for its file and frame evidence. Real streams passed validation in the extract run.

## Tuning log

*(Write each parameter change here with its run id and the calib-split metric that justified it.)*

| Change | Run | Calib-split evidence |
|---|---|---|
| `detect.lidar.static_frac` 0.6 → 0.05 (ADR-026) | `runs/20261213T185454Z-extrinsic-diagnostics/` | LiDAR clusters per frame dropped from a median of 52 to 0. The fit went from 186 inliers with a 0.466 m median residual, indistinguishable from the time-shifted null (114–314), to 93 inliers with 0.070 m against a null of 24–28. |
| LiDAR extrinsic fit gains the TRD §7 time-offset search (`align.offset_bound_s = 0.5`) | `runs/20261213T185454Z-extrinsic-diagnostics/` | A sharp RMS minimum at δ ≈ −0.06 s. A local pipeline run gave δ = −0.052 s, an RMS of 0.062 m and a median of 0.054 m. |
| `tracker.confirm` [3, 5] → [2, 3], `delete_after_s` 1.0 → 3.0, `q` 4.0 → 1.0 | `runs/20261213T192321Z-tune-sweep/`: 240 configs in 27 s on 12 local cores | On the calib split, coverage rose from 0.30 to 0.50 and ID switches fell from 2 to 1. False tracks stayed at 2.4 per minute in every config, and RMSE went from 0.143 to 0.177 m. Gate probability and `p_max` had no effect, so they keep their defaults. |
| `detect.lidar.max_std_m` = 0.25 (new size filter; radar `inf`) | `runs/20261213T193208Z-lidar-sizefilter/` | On the calib split, the two false tracks were ground-level, near-static objects about 23 m from the drone. Drone clusters had a largest-axis std of at most 0.26 m (p95 0.22 m), against a median of 0.31 m for others. 0.25 m kept 98% of drone detections and 32% of other detections. Calib false tracks fell from 2.36 to 1.18 per minute, with every other calib metric unchanged. |
