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

## Open questions

| ID | Question | Owner | Status |
|---|---|---|---|
| OQ-1 | Does the pinned Kaggle CLI accept `KAGGLE_API_TOKEN`, or does it need `KAGGLE_USERNAME` + `KAGGLE_KEY`? | M1 `probe` | open |
| OQ-2 | Is the repo public (ADR-006 main path) or private (fallback)? | Owner | open |
| OQ-3 | Can the agent run `gh workflow run` in its session? | M1 | open |
| OQ-4 | Is the Hugging Face repo id `Yuan-Shenghai/MMAUD` reachable from Kaggle, and is it the complete mirror? | M2 `extract` | open |
| OQ-5 | DATA §3 Q1–Q7 | M2 | open |
