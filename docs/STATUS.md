# STATUS

**Updated:** 2026-12-13
**Milestone:** M2 discovery and local adapters. Real-stream acceptance is blocked on Mavic3 calibration (OQ-9).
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
- The refreshed token authenticated successfully. The package wheel built and imported on Python 3.13. The full local check chain repeated the same summary lines, and the final probe commit passed [push CI](https://github.com/AIZEN-Hado/AthenaAero/actions/runs/49121042929).
- M2 inventory resolved Q1–Q4 and checked TF in both Mavic3 bags. `athena/data/` has CSR read/write validation, calib-frame voxel occupancy and radius clustering. Local tests passed, and the [M2 validation branch CI](https://github.com/AIZEN-Hado/AthenaAero/actions/runs/49123760167) passed.

## Next

- Resolve OQ-9, then implement the private Mavic3 stream extraction, write `calib.json`, run the real-data tests, and verify the output size.

## Results so far

The [successful probe](https://github.com/AIZEN-Hado/AthenaAero/actions/runs/49121056615) verified `KAGGLE_API_TOKEN`, Python 3.13.16, two Tesla T4 GPUs, driver CUDA support through 13.0, and 20,940,558,336 free bytes. TensorRT 11.5.0.63 installed and imported. The run reports are in `runs/20261213T142332Z-kaggle-probe/`.

Tracking results are pending.

The [M2 inventory](https://github.com/AIZEN-Hado/AthenaAero/actions/runs/49124444995) is recorded in `runs/20261213T145615Z-m2-inventory/`. See DATA §4 for its file and frame evidence. Real streams and their size check are pending.

## Tuning log

*(Write each parameter change here with its run id and the calib-split metric that justified it.)*
