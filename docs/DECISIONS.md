# DECISIONS: ADRs and open questions

Format: `ADR-NNN: title`, followed by the decision, why, and what it costs. Add new ADRs at the end. To change one, add a new ADR that supersedes it; never edit an accepted ADR in place.

## Accepted

**ADR-001: Dataset and first sequence.** Use MMAUD V1 Mavic3 (321 s), from `V1/filesystem_format`.
- *Why:* real recordings from LiDAR, radar and camera, with Leica GT accurate to the millimetre; a moderate size (about 13 GB extracted); no ROS needed.
- *Cost:* V1 has no audio, so audio waits for V2/V3 (stretch S2).

**ADR-002: Track in the rig frame `B` (the left camera) and evaluate in `W` after an estimated SE(3).**
- *Why:* the rig is static and `B` is where the sensor extrinsics are defined. V1 requires a trajectory-based alignment to Leica.
- *Cost:* alignment error goes into the metrics. That's controlled by fitting on the calib split only, using one transform for every ablation, and saying so in the report.

**ADR-003: EKF with autodiff Jacobians (`torch.func.jacfwd`, float64).**
- *Why:* each sensor model is written once, with no hand-derived Jacobians to drift, and a finite-difference test proves it. The omni camera model would be error-prone to differentiate by hand.
- *Cost:* torch overhead per update. That's within budget at these sensor rates (TRD §9). The C++ core (S5) is the path if it isn't.

**ADR-004: Association uses the likelihood cost `ε + ln det S` with Hungarian assignment. JPDA is a stretch goal.**
- *Why:* it compares measurements of different dimensions and noise fairly, it's deterministic, and it's cheap. MMAUD sequences have one drone, so the main danger is clutter, which gating and the lifecycle handle.
- *Cost:* hard decisions in dense clutter (S3 addresses that).

**ADR-005: Streams are CSR `.npz` measurements; raw data stays on Kaggle.**
- *Why:* small artifacts, fast loading, one contract for every sensor, and it respects the licence (no raw redistribution).
- *Cost:* retuning a front-end means re-running the `extract` job.

**ADR-006: Compute topology. GitHub Actions orchestrates Kaggle through the CLI; kernels `pip install` the package at the commit SHA.**
- *Why:* zero cost, nothing on the laptop, and the code that runs remotely is the code that's tested.
- *Cost:* needs a public repo. *Fallback if private:* the workflow builds a wheel and uploads it as a private Kaggle dataset (`kaggle datasets version`). Kernels install it from `/kaggle/input`.

**ADR-007: Detector is RF-DETR Nano (Apache-2.0), not Ultralytics YOLO (AGPL-3.0).**
- *Why:* a licence that's safe to show employers, and a modern DETR-family model.
- *Cost:* fewer tutorials than YOLO.

**ADR-008: Python first. The C++ core and ROS 2 come after day one, behind the same interfaces, with parity tests.**
- *Why:* deliver a working, evaluated tracker in one day; port the hot path only where it's measured to matter.

**ADR-009: Licences.** Code MIT. MMAUD (CC BY-NC-SA 4.0) is never committed or redistributed. Derived artefacts stay private or non-commercial with attribution.

**ADR-010: Distribution name `athenaaero`, import package `athena`.**
- *Why:* avoids clashing with existing PyPI names, and keeps imports short.

**ADR-011: Lock the Python 3.11 environment with uv and use CPU PyTorch wheels.**
- *Why:* the devcontainer and CI use the same locked dependencies. The explicit PyTorch CPU index supplies the Linux and Windows wheels, and PyPI supplies the CPU-capable macOS wheels.
- *Cost:* dependency updates require regenerating `uv.lock`.

**ADR-012: Keep MMAUD streams in private Kaggle outputs.**
- *Why:* GitHub Actions artifacts in the public repository are available to signed-in readers. The workflow can download private streams into its temporary workspace to validate them and upload explicitly allowed reports.
- *Cost:* local runs require an authorized download from Kaggle. Frames and trained weights stay in private Kaggle outputs.

**ADR-013: Support package installation on the Kaggle image's Python 3.12.**
- *Why:* the Kaggle image uses Python 3.12, and kernels install AthenaAero from its source commit. Local development, CI and the Python language target use 3.11. [Kaggle image releases](https://github.com/Kaggle/docker-python/releases)
- *Cost:* the lockfile covers both interpreter versions.

**ADR-014: Pin `six` in the Kaggle CLI environment.**
- *Why:* Kaggle CLI 2.2.5 imports `six` without declaring it. A version check runs before the authenticated commands so CLI startup failures have their own diagnostic. [Kaggle CLI changelog](https://github.com/Kaggle/kaggle-cli/blob/main/CHANGELOG.md)
- *Cost:* the workflow installs one additional CLI dependency.

**ADR-015: Include Python 3.13 in the package's supported versions.**
- *Why:* the first submitted Kaggle GPU probe ran on Python 3.13.16, which the package constraint in ADR-013 excluded. The development environment, CI and Python syntax target use 3.11. [Kaggle probe run](https://github.com/AIZEN-Hado/AthenaAero/actions/runs/49120661612)
- *Cost:* the lockfile also resolves dependencies for Python 3.13.

**ADR-016: Use the milestone ownership and scheduled overlaps in PLAN.**
- *Why:* the owner approved following the plan. M2 establishes the source files, schema and calibration. Q5 needs the M6 clock-offset experiment, and Q6 needs the M7 detector input check.
- *Cost:* the M2 inventory leaves Q5 and Q6 open for those experiments. M3 may overlap the Kaggle wait, and M4 depends on successful M2 and M3 runs.

**ADR-017: Keep MMAUD download and YAML parsing dependencies in the extract kernel.**
- *Why:* `huggingface_hub` accesses the versioned MMAUD source and PyYAML parses its supplied calibration. These tools are needed during extraction.
- *Cost:* the private Kaggle kernel installs both dependencies before accessing the dataset.

**ADR-018: Inspect the Leica bag's recorded transforms with Rosbags in the extract kernel.**
- *Why:* the source sensor bag's index contains no TF topic, while the separate Leica bag contains `/tf`. Rosbags reads the message frame names without requiring a ROS installation. [Rosbags documentation](https://ternaris.gitlab.io/rosbags/topics/rosbag1.html)
- *Cost:* the discovery kernel downloads the Leica bag privately and installs Rosbags. Its public report contains only frame names and counts from the bag.

**ADR-019: Install official SciPy type stubs for strict Pyright.**
- *Why:* the M2 connected-components and radius graph code uses SciPy, whose runtime distribution lacks the stubs that Pyright needs to check those interfaces. [SciPy stubs](https://pypi.org/project/scipy-stubs/1.17.1.5/)
- *Cost:* the stubs are a development dependency matched to the locked SciPy 1.17.1 version.

**ADR-020: Generate the synthetic trajectory from the CV process in TRD §2.**
- *Why:* the seeded simulator samples the position and velocity increments jointly so they have the covariance used by the filter. It generates the TRD §8 sensor rates and adds one clutter measurement to one scan in twenty for each sensor.
- *Cost:* simulator geometry and noise settings describe the synthetic scenario. Real calibration and detector settings are fitted on the Mavic3 calibration split.

**ADR-021: Fit the Mavic3 sensor extrinsics on the calib split (resolves OQ-9).**
- *Why:* the owner chose this on 2026-12-13. The mirror has no verified Mavic3 Mid360 or radar transforms, and the Mavic3 bags carry only Leica TF. Each sensor's SE(3) is fitted to Leica ground truth with Umeyama on the first 30% of the sequence, as rule 2 allows. `calib.json` records each fit and its residual as the source.
- *Cost:* the extrinsics are estimated rather than factory-verified, and fitting them against ground truth leaves the alignment error in the eval-split metrics.

**ADR-022: Build the M4 tracker and its synthetic test before M2 finishes.**
- *Why:* the owner approved this on 2026-12-13, while OQ-9 blocked M2. The synthetic criterion needs no real data. This amends ADR-016 only for that criterion.
- *Cost:* the real-data M4 criterion, `athena track`, the run directory and `viz.py` wait for the M2 streams.

**ADR-023: The simulator emits pixel detections only for rays the camera can image.**
- *Why:* the CV random walk can carry the target behind the camera. At x_s.z = −ξ, Mei's projection is singular, and an update there collapsed the position covariance on seed 1, with NEES about 1.6e7. A detector reports only rays with x_s.z > −ξ that land on the sensor.
- *Cost:* the camera rate drops below 20 Hz whenever the target is out of view. On seed 7 that removes 53 of 240 pixel scans.

**ADR-024: Track Mavic3 in the Leica frame (`B = W`), which supersedes ADR-002's camera frame for this sequence.**
- *Why:* ADR-021 fits each sensor directly to Leica, and no camera extrinsic exists to define the camera frame. Using `W` as `B` turns each fit into `T_SB` without chaining transforms. The TRD §7 rig-to-Leica fit then checks for a near-identity transform and reports its residual.
- *Cost:* the camera extrinsic is still needed before pixel updates (M6/M7). The evaluation frame is no longer independent of the extrinsic fit, but that fit uses only the calib split.

**ADR-025: Fuse only LiDAR on Mavic3 until a verified radar extrinsic exists.**
- *Why:* the owner chose this on 2026-12-14. On the calib split, no radar setting gave a verified fit. Real inliers (about 197) barely beat a time-shifted GT null (114–138). The radar-to-LiDAR transform came out at 22–127° and 0.2–6.5 m, against the expected 120° and a few centimetres for a parallel mount. Under the parallel-mount prior, no radar cluster fell within 0.6 m of the drone position the LiDAR fit predicts. The drone is never within 7 m of the rig in the eval split. Evidence: `runs/20261213T185454Z-extrinsic-diagnostics/`.
- *Cost:* `calib.json` stores `radar.T_SB = null`, and the radar, `lidar+radar` and camera-fusion ablations wait for a verified radar extrinsic. `radar.npz` is still extracted.

**ADR-026: Give each sensor its own detector settings (`[detect.lidar]`, `[detect.radar]`).**
- *Why:* the Mid360's non-repetitive pattern hits a static voxel in only a few frames. At `static_frac = 0.6` the LiDAR background leaked about 52 clusters per frame, and its extrinsic fit was indistinguishable from chance. LiDAR needs 0.05, but 0.05 leaves radar detections in only 8 calib frames.
- *Cost:* there are two sections to tune and record, both on the calib split.

**ADR-027: No line budget; the rule is minimal code.**
- *Why:* the owner clarified on 2026-12-14 that the old ~900-line figure was meant as "use less code", not a limit. Each change should be the smallest that fully works.
- *Cost:* nothing caps growth, so reviews have to judge whether each line is needed.

**ADR-028: M6 time sync re-scoped to the LiDAR–Leica clock (owner, 2026-12-14).**
- *Why:* the radar half of M6 is blocked by ADR-025. The mean-NIS estimator can't meet 5 ms on the simulator: the target moves at about 1.7 m/s, so a 50 ms offset shifts it about 9 cm under about 0.7 m of radar angle noise at 35 m. The objective is flat (mean NIS 3.6–4.0 over ±0.25 s) and non-convex, and recovery missed by 12 ms. The GT-based search recovers synthetic offsets within 0.01–1.5 ms, and on real LiDAR it has a sharp minimum.
- *Cost:* the injection experiment uses one sensor, so recovery is exact by construction. It measures the RMSE cost of an uncorrected offset, not recovery between sensors. `sensor_offset` (mean NIS) stays as a tool with its measured limit, ready for when a second sensor is fused.

**ADR-029: Fit the left fisheye's rotation to Leica on the calib split, with its centre at the LiDAR origin (owner chose fitting, 2026-12-14).**
- *Why:* MMAUD gives no Mavic3 camera extrinsic, and the CAD parallel-mount prior is wrong because the fisheyes point at the sky. With the centre fixed by the verified LiDAR fit, only the rotation remains, which is a closed-form Wahba problem on bearings and is well conditioned along the near-linear calib path. Near-black blobs on bright sky are the drone candidates, and a 2-point RANSAC keeps one inlier per frame. A 10 ms sweep finds the camera clock offset. Calib-split evidence: a sharp peak at δ = −0.11 s (79 inlier frames against a chance floor of 3–4 across ±2 s); RMS bearing error 0.34°, median reprojection 2.7 px, bootstrap 95% rotation 0.16°; Leica projected into unseen calib frames lands on the drone. Evidence: `runs/20261214T-camera-diagnostics/`.
- *Cost:* the camera–LiDAR lever arm (centimetres) is not estimated, and a shifted-GT null still reaches 50 inliers against 79, because the drone flies back and forth.

**ADR-030: Camera training labels come from calib-split Leica GT projected into the left camera, not from LiDAR tracks.**
- *Why:* the mirror has no official 2D labels (DATA Q6). On the 346 local calib frames, LiDAR-track labels covered 92 frames, sat about half a box off the drone at close range (filter lag and coasting drift), and sometimes labelled frames without a drone. GT labels covered 195 frames and were tight on the drone at every range checked. Training only on the calib split stays within rule 2. Evidence: `runs/20261214T-label-diagnostics/`.
- *Cost:* the detector learns from a GT-derived source that a deployment would not have. Its eval-split performance still comes from the tracker, which never sees GT.

**ADR-031: `rfdetr`, `tensorrt-cu13` and `nvidia-modelopt[onnx]` are installed only inside the Kaggle `train` and `infer` kernels.**
- *Why:* AGENTS keeps heavy, GPU-only dependencies out of `athena/`. TensorRT 11 removed the FP16 builder flags (networks are always strongly typed), so FP16 means an offline ModelOpt AutoCast of the ONNX and then a normal build. [TensorRT 10→11 migration](https://docs.nvidia.com/deeplearning/tensorrt/latest/api/migration/tensorrt-10x-to-11x-python-api-patterns.html). The probe verified that `tensorrt-cu13` installs and imports on Kaggle.
- *Cost:* each kernel installs these at run time, and the FP16 engine's precision is whatever AutoCast chooses.

**ADR-032: Fit the radar by searching its mount and clock instead of assuming them (supersedes ADR-025).**
- *Why:* the owner asked for a real radar calibration on 2026-12-14, not a made-up one. The CAD parallel-mount prior had already failed for the cameras, which point at the sky. Placing the radar at the LiDAR origin, the method scores all 24 axis-aligned mounts against Leica on the calib split. One mount (a 180° rotation about vertical) hit 115 cluster frames; the others hit at most 101, and a shifted-GT null hit 0–28. A seeded robust Umeyama, pre-gated at `inlier_m` with a robust gate of `inlier_m / 2` (a looser gate kept every pair and drove δ to its bound), plus the TRD §7 offset search, gives δ = −311 ms (answering DATA Q5: the radar does not share the clock), 144 of 192 inlier frames, RMS 0.257 m, a radar origin 0.197 m from the LiDAR, and 95% bootstrap bounds of 4.3° and 6 cm. Evidence: `runs/20261214T-radar-calibration/`.
- *Cost:* the rotation is fitted at near range (≤ 7 m) and extrapolated to eval ranges (median 18 m), where 4.3° is about 1.35 m. LiDAR + radar gains coverage but loses accuracy.

**ADR-033: Record the tracker benchmark's CPU affinity and PyTorch thread count.**
- *Why:* `athena bench` uses the same tracking and timing path as `athena track`. On Linux it selects two CPUs from the allowed affinity mask and uses two PyTorch threads. `run.json` records the actual affinity and thread count.
- *Cost:* CPU IDs represent logical CPUs. Pin two distinct cores with `taskset` when benchmarking physical cores.

**ADR-034: Build the Rerun recording and Matplotlib GIF from one saved run.**
- *Why:* The portfolio replay can be regenerated headlessly from the confirmed estimates already under `runs/`. The Rerun recording keeps the sample times, and the GIF shows the accumulated track histories on a compressed timeline.
- *Cost:* The GIF shows the Matplotlib view. OQ-10 tracks the viewer-capture requirement.

**ADR-035: Keep camera confirmation off by default on Mavic3.**
- *Why:* the calibration-only comparison required fewer false tracks per minute while preserving baseline coverage. Requiring a camera update reduced false tracks from 3.54 per minute to zero, reduced coverage from 0.681 to 0.645, and raised RMSE from 0.198 m to 0.661 m. Evidence is in `runs/20261214T221648Z-runpod-m8/gate_calibration.json`.
- *Cost:* the held-out ablation keeps the ungated tracker. The optional gate remains available for experiments that accept reduced coverage.

**ADR-036: Run the approved M8 rerun on one Secure Cloud RTX A4000 pod.**
- *Why:* the owner approved a temporary RunPod rerun of the GPU detector and two-core CPU benchmarks with a $0.75 compute cap. The run used commit `e71e6ea` and the image's matched PyTorch 2.8 and torchvision 0.23 builds, with ModelOpt 0.48.0. The run directory records the exact installed packages, constraints and billing.
- *Cost:* the pod was terminated after the camera stream and reports were copied back. RunPod billed $0.7395 for compute and $0.0243 for disk. The Codespace and Kaggle T4 checks in OQ-11 were later settled by ADR-041.

**ADR-037: Use reverse-mode autodiff in the EKF innovation (amends ADR-003).**
- *Why:* the measurement has fewer dimensions than the six-state input. The baseline cProfile run attributed 52.2 of 64.4 tracker seconds to the innovation. Batched `jacrev` computes the Jacobian and returns the predicted measurement as an auxiliary value from the same evaluation. On two pinned local cores, p99 fell from 12.04 ms to 6.15 ms and throughput rose from 4.39× to 8.03× real time. Evidence: `runs/20261215T064244Z-cpu-baseline/` and `runs/20261215T064451Z-cpu-jacrev/`.
- *Cost:* floating-point differences reached 2.46e-10 in the state and 1.83e-9 in the covariance on the recorded Mavic3 replay. All estimate and scan timestamps and track IDs matched. Track initiation still uses forward-mode autodiff.

**ADR-038: Evaluate civilian warnings from reviewed recordings.**
- *Why:* tracker RMSE and false-track counts do not measure missed warning episodes or false notices in reviewed time without presence. The audit scores timestamped notice logs against human-reviewed intervals and records the negative exposure used for the rate.
- *Cost:* the evaluator requires independent review of presence and absence. The Mavic3 tracker runs alone cannot establish a field false-alert rate for warnings. The audit works on recorded timestamps and has no connection to live sensors or response systems.

**ADR-039: Export eval-split plots and capture the replay from the Rerun viewer.**
- *Why:* The trajectory plot uses the same aligned estimates and Leica time window as the evaluation. The optional viewer GIF samples the recording through Rerun's screenshot API with a fixed camera and a one-second history for each track.
- *Cost:* The viewer capture needs a local graphics backend and a loopback connection. The default Matplotlib export in ADR-034 still works on CI without a graphics backend.

**ADR-040: Keep RF-DETR sample inference in the CPU package.**
- *Why:* ONNX Runtime can process recorded PNGs with the private FP32 export. The local path applies RF-DETR input normalization and uses the foreground class score to emit the same pixel stream schema as Kaggle inference.
- *Cost:* The model must use the single-class RF-DETR export contract. Reproduction requires authorized access to both the private weights and the sample images.

**ADR-041: The TRD §9 two-CPU tracker budget is measured with two pinned CPUs on a 16-vCPU host (resolves OQ-11).**
- *Why:* on 2026-12-15 the owner accepted `athena bench` (two pinned CPUs, two PyTorch threads; ADR-033) on a RunPod 16-vCPU host in place of a dedicated two-vCPU Codespace. Evidence: an AMD EPYC 9654 gave LiDAR 1.47 ms, radar 1.10 ms and LiDAR + radar 1.45 ms p99 (`runs/20261215T111550Z-runpod-cpu-bench/`). The camera sets on a Xeon Gold 6133 gave 9.22, 7.31 and 9.41 ms (`runs/20261215T141000Z-runpod-camera-bench/`). Every set meets the 10 ms p99 and 5× targets, and the detector benchmark ran on the Kaggle T4.
- *Cost:* pinned CPUs share cache, memory bandwidth and turbo headroom with the idle host, so a dedicated two-vCPU VM may run somewhat slower.

**ADR-043: The Airspace Monitor alerts on confirmed-track entry into a cylinder about the rig.**
- *Why:* M9 turns the tracker output into a site-monitoring demo. The protected zone is a vertical cylinder about the rig's LiDAR origin, so height does not matter. A notice is any confirmed track's transition from outside to inside, including a track confirmed inside. Leica inside the zone defines presence. `athena monitor` scores both with the ADR-038 audit on the eval split only. The 12 m radius is a site setting chosen from the Leica horizontal-range percentiles (0.4–16.5 m) before the audit ran, and nothing was tuned on the audit. On the fused Mavic3 run it alerted 3 of 3 incursions with a 3.1 s median first-notice delay, but gave 22 false notices and 13 repeats in 42 s of absence (`runs/20261214T221648Z-runpod-m8/eval/runs/20261215T063508Z-lidar-radar-camera/monitor.json`).
- *Cost:* the rule inherits the tracker's clutter tracks near the rig and flickers at the zone edge. A dwell time or edge hysteresis, tuned on the calib split, is the follow-up. The browser re-scores other radii from quarter-second display samples only, and the page labels those as unmeasured.

**ADR-044: Monitor notices are site-level incursion onsets with a 2 m height gate (amends ADR-043).**
- *Why:* the per-track rule raised a notice for every track entering, so one incursion produced several notices, and ground clutter near the rig produced false ones. A notice now fires only when the zone turns from clear to occupied. A track counts only from `monitor.min_height_m` above the rig, and `margin_m` and `dwell_s` provide edge hysteresis and a minimum stay. A 100-setting sweep on the calib split (`runs/20261215T160329Z-monitor-tune-site/`) chose a 2 m height with no dwell or margin: 1 of 1 incursions, 0 false notices and 0 repeats. One eval-split scoring gave 0 of 3 incursions and 4 false notices. Each incursion's nearest notice came 0.14 s, 4.62 s and 0.04 s before the Leica entry. The owner delegated the choice, and the strict result is published unchanged.
- *Cost:* the strict audit penalises notices that lead the ground truth, which the fused estimate's 0.76 m RMSE makes likely at the boundary. Any tolerance for early notices must be fixed before it is scored and tested on another recording. The calib split holds a single incursion, so the gate rests on thin evidence. `athena.toml` copies in older run directories have no `[monitor]` section, which `load_config` accepts.

**ADR-045: Withhold confirmed estimates below 1.5 m in `B`, and keep the position-sensor deletion timer off.**
- *Why:* calib-split false tracks included ground-level, near-static clutter at about 0.3 m and frozen tracks at a fixed altitude. A 24-setting calib sweep (`runs/20261215T175000Z-clutter-sweep/`), selected by the rule fixed in PLAN M10, chose `report_min_z_m = 1.5`: calib false tracks fell from 3.54 to 2.36 per minute with unchanged coverage. `sustain_after_s` removed no calib false track, because the frozen tracks still receive LiDAR or radar updates. It stays at `inf`, although a 3 s timer lowered calib RMSE from 0.197 to 0.162 m. On the Mavic3 eval split, false tracks fell from 10.1 to 1.0 per minute (LiDAR) and from 12.6 to 4.5 (full fusion), with coverage down by at most 0.003.
- *Cost:* the gate is in `B`, which equals the Leica frame with the rig near z = 0 on Mavic3 and M300. A drone flying below 1.5 m is not reported. On V1 M300, with no retuning, moving objects at about 2.5 m produced 59.6 false tracks per minute with LiDAR, so the gate does not generalise to that site (README, M10). Run copies of `athena.toml` from before M10 lack both keys; the dataclass defaults reproduce the old tracker.

**ADR-046: Drop detections in persistently occupied cells before tracking.**
- *Why:* M300's eval split had 10,177 non-drone LiDAR detections, against 41 in its calib split. 96% of them sat in cells hit in at least four separate 5 s windows, which a background frozen at the calib split cannot remove. `athena track` therefore drops a LiDAR or radar detection when its `persist_cell_m` cell held detections in more than `persist_frac` of the frames in the trailing `persist_window_s`. The rule is causal and starts after one full window. A 16-setting sweep on the Mavic3 and M300 calib splits (`runs/20261215T180529Z-persist-sweep/`), selected by the rule fixed in PLAN M11, chose 20 s, 0.2 and 1 m: 351 calib non-drone detections removed, with every calib coverage within 0.01. On the Mavic3 eval split, full fusion went from 0.762 to 0.729 m RMSE, 0.838 to 0.862 coverage and 4.5 to 3.5 false tracks per minute. The streams keep every detection, so the extrinsic fits are unchanged.
- *Cost:* intermittent clutter, such as M300's cells hit in fewer than 20% of frames, passes the filter. A drone that stays in one cell and is detected in more than 20% of the frames of a 20 s window would be dropped; the sweep excluded settings that cost Mavic3 calib coverage. Older run copies of `athena.toml` lack the keys, and the defaults turn the filter off. The Phantom4 clean test was scored once after the setting was committed (`f2bf6e2`).

**ADR-047: Fuse only fresh radar points, with the radar parallel to the LiDAR (resolves OQ-12).**
- *Why:* `radar_enhance_pcl` republishes an accumulated cloud at 15 Hz. 95–99% of a file repeats the previous one, and only 8–62% of files contain any new row. Fusing the repeats made radar overconfident (NEES 26–307) and left its clock unidentifiable. Per-recording fits disagreed by a roll about the boresight of up to 150°, because the radar sees the drone mostly near boresight. Two preregistered alternatives failed. A joint fit over three calib splits had leave-one-out disagreements of 8.4° and 6.0°, with every clock offset at the ±0.5 s bound (`runs/20261215T210041Z-radar-joint/`). The two halves of an M300 calibration flight disagreed by 21.8° and 2.1 m (`runs/20261215T210151Z-radar-calflight/`). The long-range M300 fits put the radar axes parallel to the LiDAR within 1.4–1.5° (`runs/20261215T210514Z-radar-parallel/`). Therefore: `detect.radar.fresh_only = true`; the radar rotation is the recording's LiDAR rotation; its clock is the LiDAR clock plus `align.radar_latency_s = -0.324`, from fresh M300 radar after the calib split (halves −0.27 and −0.37 s; `runs/20261215T212550Z-radar-fresh/`); and only the lever arm is fitted on each calib split. The parallel-mount fit met its rule: at least 90% of the free fit's inlier frames, with RMS ≤ 0.35 m, on every calib split.
- *Cost:* M300's whole flight is now radar calibration data, so M300 radar results are not a test. The fix was diagnosed with Mavic3 and Phantom4 eval data, so Mavic2, extracted after commit `d83c0cf`, is the clean test. The same latency is assumed for every flight. On Mavic3, fresh points raised radar false tracks from 2.0 to 18.7 per minute.

## Open questions

| ID | Question | Owner | Status |
|---|---|---|---|
| OQ-1 | Does the pinned Kaggle CLI accept `KAGGLE_API_TOKEN`, or does it need `KAGGLE_USERNAME` + `KAGGLE_KEY`? | M1 `probe` | The corrected CLI authenticated with `KAGGLE_API_TOKEN` and submitted [probe v1](https://github.com/AIZEN-Hado/AthenaAero/actions/runs/49120661612). |
| OQ-2 | Is the repo public (ADR-006 main path) or private (fallback)? | Owner | Public, verified through the GitHub repository API on 2026-12-13 |
| OQ-3 | Can the agent run `gh workflow run` in its session? | M1 | Yes. Verified dispatch, watch and artifact download in [run 49115159056](https://github.com/AIZEN-Hado/AthenaAero/actions/runs/49115159056). |
| OQ-4 | Is the Hugging Face repo id `Yuan-Shenghai/MMAUD` reachable from Kaggle, and is it the complete mirror? | M2 `extract` | Kaggle verified the Mavic3 exports and both bags at the inventoried revision. The mirror lacks a verified set of Mavic3 rig extrinsics (OQ-9). |
| OQ-5 | DATA §3 Q1–Q7 | M2, M6 and M7 | Q1–Q4 recorded in DATA §4. Q7 follows ADR-021. Q5 and Q6 are scheduled for M6 and M7. |
| OQ-6 | Which milestone sequencing rule applies? | Owner | Follow PLAN's scheduled overlaps (ADR-016). |
| OQ-7 | Which milestone owns each discovery question? | Owner | M2 owns Q1–Q4 and Q7, M6 owns Q5, and M7 owns Q6 (ADR-016). |
| OQ-8 | Which private route carries the streams from Kaggle to validation and local evaluation? | Owner | Resolved by ADR-012 |
| OQ-9 | Where can we get verified Mavic3 Mid360 and radar transforms to the left optical camera? PLAN M2 and TRD §6 require these transforms in `calib.json`. The mirror provides a Mavic2 radar CAD estimate, and the Mavic3 bag inspection found only Leica TF records. | Owner | Resolved by ADR-021: fit on the calib split. [Mavic3 inventory](https://github.com/AIZEN-Hado/AthenaAero/actions/runs/49124444995) |
| OQ-10 | PLAN M8 calls for a GIF made from the Rerun replay. The handoff in STATUS calls for a Matplotlib GIF. | Owner | Resolved by `athena replay --viewer-gif` (ADR-039). |
| OQ-11 | TRD §9 names a Codespace and Kaggle T4 for the tracker and detector benchmarks. The owner requested a RunPod rerun of both tests. May the RunPod benchmarks replace those hardware-specific checks? | Owner | Resolved by ADR-041: two pinned CPUs on a 16-vCPU host stand in for a dedicated two-vCPU machine. |
| OQ-12 | Which independent recording has usable long-range radar returns and ground truth for extrinsic calibration? | Dataset discovery | Resolved by ADR-047: the radar export accumulates, and the radar is parallel to the LiDAR. Fresh points with that mount and an M300-measured latency calibrate radar on every recording. |
