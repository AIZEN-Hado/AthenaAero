# STATUS

**Updated:** 2026-12-13
**Milestone:** M1 Kaggle bridge implemented. Local checks and push CI passed. The corrected CLI install still needs a remote probe.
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

## Next

- Retry and verify the M1 `probe` job with the corrected CLI install, then start **M2 Data discovery and extraction** (`docs/PLAN.md` §1).

## Waiting on the owner

- O1: Kaggle phone verification. The probe checks the GPU and internet access that depend on it.

## Results so far

The [first probe](https://github.com/AIZEN-Hado/AthenaAero/actions/runs/49114634798), [retry](https://github.com/AIZEN-Hado/AthenaAero/actions/runs/49115159056), and [probe after the token refresh](https://github.com/AIZEN-Hado/AthenaAero/actions/runs/49118571817) stopped at the auth check before kernel submission. The latest runner installed `python-dateutil` 4.0.0, the same version in the local reproduction of the CLI startup crash. With `six==1.17.0` installed, `kaggle --version` reported `Kaggle CLI 2.2.5`. Token validity is pending a corrected run.

Kaggle environment and tracking results are pending.

## Tuning log

*(Write each parameter change here with its run id and the calib-split metric that justified it.)*
