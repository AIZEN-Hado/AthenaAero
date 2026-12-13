# STATUS

**Updated:** 2026-12-13
**Milestone:** M3 core math implemented and verified locally. M2 calibration is tracked separately on `m2-extract`.
**Branch:** `main`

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
- M3 adds frozen TOML configuration, SE(3) and camera geometry, CV motion, three measurement models, the Joseph-form EKF, and a seeded simulator. The finite-difference Jacobian, linear Kalman filter, covariance and geometric invariant tests passed.
- M3 local checks: Ruff format reported `13 files left unchanged`, Ruff lint reported `All checks passed!`, Pyright reported `0 errors, 0 warnings, 0 informations`, and pytest reported `15 passed, 1 warning in 5.33s`. The warning is a PyTorch `torch.jit.script` deprecation emitted by its differentiation path.

## Next

- M4 tracker acceptance depends on passing M3 push CI and finishing M2. The [M2 validation branch](https://github.com/AIZEN-Hado/AthenaAero/tree/m2-extract) records the missing Mavic3 rig extrinsics.

## Results so far

The successful Kaggle environment report is recorded in `runs/20261213T142332Z-kaggle-probe/`. Tracking results are pending.

## Tuning log

*(Write each parameter change here with its run id and the calib-split metric that justified it.)*
