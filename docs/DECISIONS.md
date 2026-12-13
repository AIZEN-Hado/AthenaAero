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

## Open questions

| ID | Question | Owner | Status |
|---|---|---|---|
| OQ-1 | Does the pinned Kaggle CLI accept `KAGGLE_API_TOKEN`, or does it need `KAGGLE_USERNAME` + `KAGGLE_KEY`? | M1 `probe` | The corrected CLI authenticated with `KAGGLE_API_TOKEN` and submitted [probe v1](https://github.com/AIZEN-Hado/AthenaAero/actions/runs/49120661612). |
| OQ-2 | Is the repo public (ADR-006 main path) or private (fallback)? | Owner | Public, verified through the GitHub repository API on 2026-12-13 |
| OQ-3 | Can the agent run `gh workflow run` in its session? | M1 | Yes. Verified dispatch, watch and artifact download in [run 49115159056](https://github.com/AIZEN-Hado/AthenaAero/actions/runs/49115159056). |
| OQ-4 | Is the Hugging Face repo id `Yuan-Shenghai/MMAUD` reachable from Kaggle, and is it the complete mirror? | M2 `extract` | open |
| OQ-5 | DATA §3 Q1–Q7 | M2 | open |
| OQ-6 | AGENTS.md requires completing each milestone before starting the next. PLAN §1 schedules M3 during the M2 Kaggle wait, and PLAN §2 shows the same overlap. Which sequencing rule applies? | Owner | open |
| OQ-7 | DATA §3 and OQ-5 assign Q1–Q7 to M2. PLAN §1 limits the M2 inventory to Q1–Q4 and Q7, schedules the Q5 clock-offset measurement in M6, and schedules the Q6 camera-label work in M7. Which milestone owns each answer? | Owner | open |
| OQ-8 | Which private route carries the streams from Kaggle to validation and local evaluation? | Owner | Resolved by ADR-012 |
