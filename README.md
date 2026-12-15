# AthenaAero

**Asynchronous 3D tracking with LiDAR, mmWave radar, and a fisheye camera.** AthenaAero updates a drone’s estimated position whenever a sensor delivers a measurement. The project includes a reproducible flight simulator and a separate evaluation on the MMAUD Mavic3 recording against Leica ground truth.

[**Open the interactive flight study ↗**](https://athenaaero.fizzmoth.dev) · [Mavic3 results](#results) · [Reproduce the project](#reproduce)

[![Recorded Mavic3 flight reconstructed in 3D. The orange fused track traces the dotted indigo Leica reference, with breaks at missing matches and ID changes.](docs/showcase/flight.gif)](https://athenaaero.fizzmoth.dev)

### Inside the Mavic3 recording

This replay covers **118.9 seconds of held-out field data**. The indigo line follows the Leica reference. Orange shows the nearest confirmed estimate within 3 m of that reference. When the match disappears, the line breaks. When a different track becomes the closest match, its segment starts with its own ID.

The interactive study offers **oblique, plan, and elevation views**. Use **ID change**, **Match gap**, and **Match returns** to jump directly to examples in the recording. Pause to compare the reference and estimated XYZ displacements at the displayed scan.

![Recorded LiDAR, radar and camera scan counts alongside the matched position error. Empty sections of the error chart mark times without a match.](docs/showcase/signals.gif)

| Reading | What it represents |
| --- | --- |
| Sensor arrivals | Clock-corrected scan counts in quarter-second bins. The held-out interval contains 1,112 LiDAR scans, 1,779 radar scans, and 3,560 camera frames. A frame can have zero detections. |
| Position error | 3D distance between the nearest matched estimate and interpolated Leica position at the bin’s last scan. A blank means no match within 3 m. |
| Reference and fused XYZ | Displacement in metres from the reference position at the eval boundary. The height component is relative to that position. |

The previews compress the recording in time. The interactive player defaults to real-time playback. Rendering uses 476 display bins, while the results table below uses the full evaluation run. [Rendered samples and provenance](showcase/assets/field-study.json) · [Evaluation method](docs/TRD.md)

The field replay, derived display samples and both animations adapt MMAUD by Yuan et al. (ICRA 2024) and are shared under [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/). [Original dataset](https://github.com/ntu-aris/MMAUD)

## Airspace Monitor

[**Open the monitor console ↗**](https://athenaaero.fizzmoth.dev/monitor) A site-monitoring view of the same fused run. It shows every confirmed track on a plan map around the rig, a protected zone, a live track table, an event log and a downloadable JSON incident report. It replays recorded data and is not a live feed.

A notice fires when a 12 m cylinder about the rig turns from clear to occupied by a confirmed track at least 2 m above the rig (ADR-044). Leica ground truth defines when the drone was really inside. The height gate was chosen on the calib split, where it caught the one incursion with no false notice (`runs/20261215T160329Z-monitor-tune-site/`). `athena monitor <run>` scored it once on the eval split:

| Rule | Incursions alerted | False notices | Repeats | Absence reviewed |
|---|---:|---:|---:|---:|
| Per-track entries, no gate (ADR-043) | 3 of 3 | 22 | 13 | 42 s |
| Site-level, 2 m height gate (ADR-044) | 0 of 3 | 4 | 0 | 42 s |

The audit counts a notice only inside an incursion. Each incursion's nearest notice came before Leica showed the drone entering, by 0.14 s, 4.62 s and 0.04 s. The fused estimate (0.76 m RMSE) crosses the zone line first. The per-track rule's 3 of 3 came from repeat notices that happened to fall inside the episodes. The next step is a tolerance for early notices, fixed in advance and tested on a second recording. Source: `monitor.json` in the fused run directory listed under Results.

## Why this exists

**The problem.** A small drone near a site looks different to every sensor. Radar sees it at range but is noisy and cluttered, LiDAR is precise but sparse at distance, and a camera gives an exact bearing with no range. The sensors also run on different clocks, at different rates and in different frames. An operator needs one trustworthy track per aircraft, with a position, a velocity, an honest uncertainty and a stable ID. Counter-UAS perception teams build exactly this, but there are few public, end-to-end examples that run on real recordings and are scored against real ground truth.

**What this project solves.** It fuses LiDAR, radar and camera measurements into one 3D track per drone, updating whenever any sensor reports. It scores the result against Leica survey-grade ground truth on held-out data, runs inside a 10 ms per-scan budget on two CPU cores, and ships the evidence: tests, recorded runs, decision records and a live replay.

**Why the engineering mattered.** Building it exposed problems that tuning alone could not fix, and the repository records each one:

- **Stale radar.** The radar export republishes an accumulated cloud, so 95–99% of every frame repeated the last one. The tracker treated stale returns as fresh measurements. Keeping only new points, plus a parallel-mount calibration, took Phantom4 radar NEES from 307 to 4.1 (ADR-047).
- **An unobservable roll.** The radar sees the drone mostly near boresight, so per-recording calibrations disagreed by up to 150°. Two preregistered alternatives failed before the cause was found.
- **Clutter.** Ground-level and persistent clutter caused false tracks. A height gate and a persistence filter, both chosen on calibration data only, cut Mavic3 LiDAR false tracks from 10.1 to 1.0 per minute (ADR-045, ADR-046).
- **Generalisation.** One recording proves little. The LiDAR tracker, with settings frozen first, scored 0.38 m RMSE and no false tracks on the unseen Phantom4 flight. The same settings failed on M300's clutter, and that failure is published too.
- **Honest scoring.** The monitor's strict alert audit scored 0 of 3 incursions, because the fused estimate crosses the zone line before Leica does. The page reports that, instead of loosening the scoring afterwards (ADR-044).

**Why that need was real.** A tracker is only worth trusting if you know when it fails. Here every number comes from a recorded run, tuning never touches the evaluation split, and open problems are named in the docs, not hidden.

The speculative follow-up, where a large language or multimodal model could help if hardware were unlimited, is in [`docs/PRD.md` §10](docs/PRD.md#10-beyond-the-build-where-a-large-model-could-help-unbuilt).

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

### Clutter suppression (M10)

Two tracker rules were tested on the Mavic3 calib split only (`runs/20261215T175000Z-clutter-sweep/`), with the selection rule fixed in advance: fewest calib false tracks while calib coverage stays within 0.01 of the baseline. A 1.5 m report height gate (`tracker.report_min_z_m`) cut calib false tracks from 3.54 to 2.36 per minute with no coverage change. A deletion timer for tracks without LiDAR or radar updates (`tracker.sustain_after_s`) did not reduce calib false tracks, so it stays off (ADR-045). All six sets were re-run on the eval split with the gate:

| Sensors | 3D RMSE (m) | Coverage @2 m | ID switches | False tracks/min (M8 → M10) | NEES | Run under `runs/` |
|---|---:|---:|---:|---:|---:|---|
| LiDAR | 0.276 | 0.428 | 2 | 10.1 → 1.0 | 1.1 | `20261215T175036Z-m10-mavic3-lidar` |
| Radar | 0.977 | 0.279 | 4 | 3.0 → 3.0 | 32.1 | `20261215T175043Z-m10-mavic3-radar` |
| LiDAR + radar | 0.656 | 0.717 | 9 | 12.6 → 4.5 | 12.8 | `20261215T175052Z-m10-mavic3-lidar-radar` |
| LiDAR + camera | 0.730 | 0.560 | 1 | 10.1 → 1.0 | 12.1 | `20261215T175109Z-m10-mavic3-lidar-camera` |
| Radar + camera | 0.941 | 0.279 | 15 | 2.5 → 2.5 | 25.6 | `20261215T175123Z-m10-mavic3-radar-camera` |
| LiDAR + radar + camera | 0.762 | 0.838 | 11 | 12.6 → 4.5 | 16.7 | `20261215T175141Z-m10-mavic3-lidar-radar-camera` |

False tracks fell by 90% with LiDAR and 64% with full fusion, for a coverage cost of at most 0.003. Ground-level clutter near the rig accounted for most of them. The remaining radar false tracks are stationary returns at altitude, which a height gate does not remove. These runs overlapped a CPU-heavy extraction, so their latency is not reported.

### Second recording: V1 M300 with no retuning (M10)

The same `athena.toml` was run on V1 M300, a larger drone flown on the same rig. Only the ADR-021/032 extrinsic fits ran on M300's own calib split (`runs/20261215T175049Z-m300-extract/`): LiDAR 72 of 100 frames at 0.127 m RMS, and radar 119 of 193 at 0.282 m. M300 has no camera detector run, so the camera is left out. Eval split, 2.4 minutes:

| Sensors | 3D RMSE (m) | Coverage @2 m | ID switches | False tracks/min | NEES | Align residual (m) | Run under `runs/` |
|---|---:|---:|---:|---:|---:|---:|---|
| LiDAR | 0.631 | 0.396 | 2 | 59.6 | 57.4 | 0.317 | `20261215T175208Z-m10-m300-lidar` |
| Radar | 1.958 | 0.094 | 2 | 5.4 | 202.1 | 11.467 | `20261215T175216Z-m10-m300-radar` |
| LiDAR + radar | 1.189 | 0.489 | 5 | 28.8 | 87.7 | 0.435 | `20261215T175231Z-m10-m300-lidar-radar` |

**The pipeline does not transfer without retuning.** The LiDAR track on the drone stays accurate, with a 0.18 m median matched error and a mean bias under 0.1 m. However, 143 false tracks appear in 2.4 minutes. They move by up to 30 m at a median height of 2.5 m, between 11 and 43 m from the rig, which fits people or moving vegetation. The background model is built from the first 30% of the recording, and the Mavic3 height gate is too low for this site. Radar alone fails, consistent with the unverified radar rotation (OQ-12). Retuning on M300's eval split would void this test. A site-adaptive clutter model, tuned on calib splits and checked on a third recording, is the next step.

### Radar fix (M12)

Radar failed on every recording for two reasons, both now addressed (ADR-047):

1. **The radar export accumulates.** In `radar_enhance_pcl`, 95–99% of each file's points repeat the previous file. The median file holds no new point at all. The tracker had been fusing stale returns as fresh, independent measurements. Extraction now keeps only rows that are new since the previous file (`detect.radar.fresh_only`).
2. **The radar roll was unobservable.** The radar sees the drone almost only near its boresight, so every per-recording fit disagreed by a roll about that axis: 26° to 150°, with axis alignment 0.89–0.99. A joint fit across recordings and a dedicated calibration-flight fit both failed their preregistered stability rules. The long-range M300 fits put the radar axes parallel to the LiDAR within 1.5°. The radar rotation is now the LiDAR's (parallel mount). Its clock is the LiDAR clock plus a −0.324 s latency measured once on the M300 calibration flight. Only the lever arm is fitted on each calib split: 0.11–0.15 m, with RMS 0.11–0.18 m against 0.26–0.32 m before.

M11 → M12 on the eval splits:

| Recording | Sensors | 3D RMSE (m) | Coverage @2 m | ID switches | False tracks/min | NEES | Run under `runs/` |
|---|---|---:|---:|---:|---:|---:|---|
| Mavic3 | Radar | 1.026 → 0.588 | 0.281 → 0.299 | 3 → 2 | 2.0 → 18.7 | 26.0 → 1.7 | `20261215T212739Z-m12-mavic3-radar` |
| Mavic3 | LiDAR + radar | 0.688 → 0.435 | 0.719 → 0.737 | 8 → 5 | 3.0 → 20.7 | 10.5 → 1.3 | `20261215T212748Z-m12-mavic3-lidar-radar` |
| Mavic3 | Radar + camera | 0.747 → 0.736 | 0.395 → 0.384 | 9 → 0 | 2.0 → 18.7 | 18.7 → 22.4 | `20261215T212803Z-m12-mavic3-radar-camera` |
| Mavic3 | LiDAR + radar + camera | 0.729 → 0.690 | 0.862 → 0.915 | 10 → 1 | 3.5 → 21.2 | 14.2 → 16.4 | `20261215T212831Z-m12-mavic3-lidar-radar-camera` |
| Phantom4 | Radar | 2.379 → 0.606 | 0.028 → 0.361 | 3 → 1 | 2.3 → 0.9 | 307.1 → 4.1 | `20261215T212910Z-m12-pham4-radar` |
| Phantom4 | LiDAR + radar | 1.055 → 0.493 | 0.451 → 0.802 | 6 → 4 | 2.7 → 0.9 | 54.0 → 3.5 | `20261215T212918Z-m12-pham4-lidar-radar` |
| M300 (calibration flight) | Radar | 1.887 → 0.628 | 0.094 → 0.416 | 4 → 2 | 6.3 → 7.1 | 153.0 → 4.7 | `20261215T212843Z-m12-m300-radar` |
| M300 (calibration flight) | LiDAR + radar | 1.101 → 0.632 | 0.479 → 0.800 | 8 → 7 | 25.8 → 23.3 | 71.3 → 23.9 | `20261215T212902Z-m12-m300-lidar-radar` |

Radar now tracks on its own across recordings. Its NEES is 1.7–4.7, against 26–307 before. Fused with LiDAR, it reaches 0.80 coverage on Phantom4 and M300, about twice LiDAR alone. Mavic3 full fusion reaches 0.915 coverage with one ID switch. **The open problem is false tracks on Mavic3**, which rose from 3.5 to 21.2 per minute. The new points include transient Mavic3 clutter that the persistence filter does not remove. M300's eval split is now calibration data, so its rows are not a test. Mavic3 and Phantom4 eval data informed the diagnosis. The clean test is Mavic2 (below).

### Third recording: Phantom4 clean test (M11)

**The LiDAR tracker transfers to an unseen recording.** V1 Phantom4 was downloaded and extracted only after the M11 configuration was committed (`f2bf6e2`). It was scored once with no changes. Its extrinsics were fitted on its own calib split with the same procedure: LiDAR 136 of 168 frames at 0.155 m RMS, radar 133 of 210 at 0.278 m (`runs/20261215T181904Z-pham4-extract/`). Eval split:

| Sensors | 3D RMSE (m) | Coverage @2 m | ID switches | False tracks/min | NEES | p99 (ms) | Real-time factor | Run under `runs/` |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| LiDAR | 0.382 | 0.446 | 2 | 0.0 | 3.7 | 1.53 | 125× | `20261215T205042Z-m11-pham4-lidar` |
| Radar | 2.379 | 0.028 | 3 | 2.3 | 307.1 | 1.16 | 122× | `20261215T205050Z-m11-pham4-radar` |
| LiDAR + radar | 1.055 | 0.451 | 6 | 2.7 | 54.0 | 1.64 | 75× | `20261215T205058Z-m11-pham4-lidar-radar` |

LiDAR alone stays close to its Mavic3 result (0.276 m RMSE, 0.428 coverage) with no false tracks. Radar alone fails again, and adding it to LiDAR raises RMSE from 0.382 to 1.055 m for almost no coverage gain, consistent with the unverified radar rotation (OQ-12). The radar clock offsets also differ in sign across flights: −311 ms (Mavic3), −145 ms (M300) and +277 ms (Phantom4). Latency here is a local run on unpinned cores, not the two-CPU benchmark.

### Persistence filter for clutter (M11)

M300's eval split showed persistent detections that its calib split never had. A causal filter now drops a LiDAR or radar detection when its 1 m cell held detections in more than 20% of the frames of the trailing 20 s (ADR-046). The setting came from a 16-setting sweep on the Mavic3 and M300 calib splits (`runs/20261215T180529Z-persist-sweep/`). The rule, fixed in advance, was to remove the most calib non-drone detections while every calib coverage stays within 0.01. More aggressive settings cut Mavic3 calib LiDAR coverage from 0.497 to 0.420 and were excluded. Mavic3 eval split, M10 → M11:

| Sensors | 3D RMSE (m) | Coverage @2 m | ID switches | False tracks/min | NEES | Run under `runs/` |
|---|---:|---:|---:|---:|---:|---|
| LiDAR | 0.276 → 0.276 | 0.428 → 0.428 | 2 → 2 | 1.0 → 1.0 | 1.1 → 1.1 | `20261215T180615Z-m11-mavic3-lidar` |
| Radar | 0.977 → 1.026 | 0.279 → 0.281 | 4 → 3 | 3.0 → 2.0 | 32.1 → 26.0 | `20261215T180622Z-m11-mavic3-radar` |
| LiDAR + radar | 0.656 → 0.688 | 0.717 → 0.719 | 9 → 8 | 4.5 → 3.0 | 12.8 → 10.5 | `20261215T180631Z-m11-mavic3-lidar-radar` |
| LiDAR + camera | 0.730 → 0.730 | 0.560 → 0.560 | 1 → 1 | 1.0 → 1.0 | 12.1 → 12.1 | `20261215T180645Z-m11-mavic3-lidar-camera` |
| Radar + camera | 0.941 → 0.747 | 0.279 → 0.395 | 15 → 9 | 2.5 → 2.0 | 25.6 → 18.7 | `20261215T180659Z-m11-mavic3-radar-camera` |
| LiDAR + radar + camera | 0.762 → 0.729 | 0.838 → 0.862 | 11 → 10 | 4.5 → 3.5 | 16.7 → 14.2 | `20261215T180715Z-m11-mavic3-lidar-radar-camera` |

Full fusion improves on every metric, and radar + camera improves most. On M300, which served as design data for the failure mode rather than as a test, the filter does not remove the LiDAR clutter:

| Sensors | 3D RMSE (m) | Coverage @2 m | ID switches | False tracks/min | NEES | Run under `runs/` |
|---|---:|---:|---:|---:|---:|---|
| LiDAR | 0.631 → 0.639 | 0.396 → 0.386 | 2 → 4 | 59.6 → 60.0 | 57.4 → 57.4 | `20261215T180727Z-m11-m300-lidar` |
| Radar | 1.958 → 1.887 | 0.094 → 0.094 | 2 → 4 | 5.4 → 6.3 | 202.1 → 153.0 | `20261215T180735Z-m11-m300-radar` |
| LiDAR + radar | 1.189 → 1.101 | 0.489 → 0.479 | 5 → 8 | 28.8 → 25.8 | 87.7 → 71.3 | `20261215T180750Z-m11-m300-lidar-radar` |

The M300 clutter cells are hit in fewer than 20% of frames, because the Mid360's scan pattern is sparse. The lower fractions that would catch them also cut Mavic3 calib coverage.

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
uv run athena monitor runs/<run-id>            # monitor.json for the console ([monitor] in athena.toml)
uv run athena bench --seq mavic3 --sensors lidar,radar
```

Run ONNX Runtime on timestamped PNGs with `uv run athena vision --seq mavic3 model.onnx path/to/sample/*.png`. Use the private FP32 RF-DETR export from Kaggle and the sequence's `calib.json`. The command writes a separate `camera.npz` under `runs/`.

## Docs

- `docs/PRD.md`: the problem, the goals, the scope and an unbuilt LLM proposal (§10)
- `docs/TRD.md`: the math, the contracts, the metrics, the budgets
- `docs/ARCHITECTURE.md`: system design
- `docs/DATA.md`: what is known about the dataset
- `docs/DECISIONS.md`: why each design choice was made
- `docs/PLAN.md`: milestones and acceptance criteria
- `docs/RUNBOOK.md`: running the Kaggle jobs through GitHub Actions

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

The code is MIT. MMAUD is © its authors under **CC BY-NC-SA 4.0**. The raw dataset and extracted streams aren't redistributed here. The derived showcase samples (`showcase/assets/field-study.json` and `showcase/assets/monitor.json`) and the animations in `docs/showcase/` are shared under CC BY-NC-SA 4.0, not MIT.

If you use the dataset, cite: Yuan et al., *MMAUD: A Comprehensive Multi-Modal Anti-UAV Dataset for Modern Miniature Drone Threats*, ICRA 2024.

This project covers detection and tracking research only. It includes no countermeasures.
