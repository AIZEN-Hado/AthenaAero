# PRD: AthenaAero

## 1. Problem

A small drone near a site is seen differently by every sensor:

- **Radar** gives range and Doppler, but it's noisy and cluttered.
- **LiDAR** is precise, but returns only a few points at distance.
- **A camera** gives a precise bearing but no range.
- **A microphone array** gives a rough direction in any light.

The sensors run on different clocks, at different rates, and in different frames. An operator needs **one reliable track per object**: a position, a velocity and an honest uncertainty, kept with a stable ID. Counter-UAS perception teams build exactly this. Public examples that show it end to end, on real recordings, with real ground truth, are rare.

## 2. Product

AthenaAero is an open, reproducible sensor-fusion tracker built on the MMAUD dataset:

- **Input:** recorded LiDAR, mmWave radar and fisheye camera data from MMAUD V1 (audio is a stretch goal).
- **Output:** 3D tracks with covariance, evaluated against Leica ground truth accurate to the millimetre.
- **Runs on:** a 2-core CPU in real time. The camera detector is exported to ONNX and TensorRT.

## 3. Users

| User | Needs | Success looks like |
|---|---|---|
| Hiring reviewer (perception or robotics lead) | To judge depth in 5 minutes | Clear README: diagram, results table, ablation, replay video, readable code |
| Engineer reading the code | To trust the method | Math in the TRD, the same notation in the code, tests that prove each piece |
| Owner (Yash) | A strong, honest portfolio piece built in a day for ₹0 | Every number reproducible from `runs/` |

## 4. Goals

- **G1 Fusion:** asynchronous EKF fusion of LiDAR, radar and camera into one track per drone.
- **G2 Calibration and time sync:**
  - Estimate the sensor-to-Leica SE(3) and the time offset.
  - Estimate the radar clock offset.
  - Show what a wrong offset costs.
- **G3 Detection:** a camera drone detector trained on calib-split frames, exported to ONNX and TensorRT FP16.
- **G4 Evaluation:**
  - Metrics on the held-out eval split: RMSE, coverage, ID switches, false tracks, NEES, latency.
  - An ablation over sensor subsets.
- **G5 Real time:** latency budgets met and measured (TRD §9).
- **G6 Presentation:** a README with real numbers, plots and a Rerun replay.

## 5. Non-goals

- Collecting new sensor data, or running on live hardware in the MVP.
- Effectors, countermeasures, targeting, or any action against a drone.
- Commercial use. The dataset is CC BY-NC-SA 4.0.
- Full JPDA, IMM, the C++ core and the ROS 2 node in the MVP. These are stretch goals (PLAN §4).
- Training a recogniser for many object classes. The MVP detects one class: drone.

## 6. Success metrics

| Metric | Target | Notes |
|---|---|---|
| Fused vs. best single sensor | Lower 3D RMSE on the eval split | A hypothesis to test. If it fails, report the result honestly |
| Coverage (confirmed track within 2 m of GT) | Report it. Aim for ≥ 90% | |
| ID switches on the eval split | Report it. Aim for ≤ 1 per sequence | |
| Radar offset recovery | Injected offset recovered to within 10 ms on real data, 5 ms on synthetic | |
| Tracker latency | p99 ≤ 10 ms per scan on 2 vCPU | |
| Detector speed | Measured FPS with TensorRT FP16 on a T4, plus ONNX Runtime on CPU | |
| Reproducibility | `athena track` + `athena eval` gives identical metrics run to run | |
| Cost | ₹0 | Kaggle, GitHub Actions and Codespaces free tiers |

## 7. Scope

**MVP (one day):** milestones M0–M8 in `docs/PLAN.md`, on the MMAUD V1 Mavic3 sequence.

**Stretch (after day one):**
- a second sequence (Phantom4) for generalisation
- audio direction of arrival from V2/V3
- JPDA and IMM
- a C++ EKF core with Python bindings and parity tests
- a ROS 2 replay node

## 8. Constraints

- Nothing runs on the owner's laptop. All execution happens in GitHub Actions, Kaggle and Codespaces, or in an agent's cloud workspace.
- Zero cost. RunPod only with the owner's explicit approval.
- Licences:
  - code: MIT
  - data: CC BY-NC-SA 4.0, never redistributed
  - detector: Apache-2.0 (RF-DETR), never AGPL

## 9. Risks

| Risk | Mitigation |
|---|---|
| MMAUD file layout and radar fields unknown | M2 probe and discovery step first. Contracts in DATA.md are finalised after it |
| Sparse LiDAR returns at range | The fusion story: radar and camera fill the gaps. Ablation quantifies it |
| No 2D labels for the detector | Official 2D set if reachable, otherwise auto-labels from LiDAR tracks projected into the camera (calib split only) |
| Kaggle quota or auth problems | `probe` job checks auth and GPU first. Fallback auth documented in RUNBOOK |
| A day is too short | Cut lines in PLAN §3. The minimum demo is LiDAR + radar fusion with alignment and metrics |

## 10. Beyond the build: where a large model could help (unbuilt)

This section is a proposal. None of it is implemented or measured, and no number here comes from a run. It assumes no hardware limit, and asks where a large language or multimodal model would improve this system, and where it would not.

**Where it would help**

1. **A stronger camera detector.** Far drones are about 15 px wide, and the shipped RF-DETR Nano runs at 768 px so that it fits the latency budget. Without that limit, a large vision foundation model at full 1280 px resolution, or an ensemble, would detect smaller and fainter drones. It could also label frames directly, replacing the Leica-projected auto-labels (ADR-030).
2. **Rejecting clutter by meaning.** The main open problem is false tracks from people and moving vegetation (M300: 60 per minute). A vision-language model looking at a camera crop around each track could classify it as drone, bird, person or vegetation, a cue that no geometric filter has. The tracker would stay in charge, and the model would only veto or confirm tracks.
3. **An operator layer.** A language model could turn `monitor.json` into incident reports, answer questions such as "which tracks entered the zone after minute two", and explain why a notice fired. It would have to be grounded in the exported data, quote its numbers, and never decide alerts itself.
4. **Learned association at scale.** A transformer tracker could replace gating and assignment, learning how to separate clutter from targets. That needs far more labelled flights than MMAUD V1 offers, which is why the classical filter is the right choice today.
5. **Synthetic data.** Generative models and a sensor simulator could produce many clutter scenarios, to stress-test thresholds that were tuned on three recordings.

**Where it would not help**

- **The real-time core.** The filter must finish in 10 ms per scan, and a language model in that loop cannot. A model belongs on a slow path, outside the per-scan loop.
- **Calibration and time sync.** The radar roll problem was an observability problem: the data did not constrain it. A bigger model cannot recover information that the sensor never measured, and it would risk a confident wrong answer.
- **Uncertainty and evaluation.** The EKF's covariance is checked by NEES, and the held-out discipline is what makes results trustworthy. A learned component would have to pass the same tests, and would be harder to certify.

**Risks to manage:** hallucinated alerts, loss of calibrated uncertainty, higher latency, and dependence on large labelled data. The sensible design keeps the classical tracker and adds a model as a checker on the slow path.

