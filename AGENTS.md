# AGENTS.md: AthenaAero

This is the single source of truth for coding agents (Claude Code, Codex, and any other). `CLAUDE.md` imports it. If you change a rule, change it here.

## Mission

Fuse LiDAR, mmWave radar and camera detections (audio is a stretch goal) from the MMAUD anti-UAV dataset into **one 3D track per drone**. Evaluate against Leica ground truth, run in real time on a 2-core CPU, and accelerate the detector with TensorRT. This is a portfolio project for perception and sensor-fusion roles, so every number it shows must come from a real run.

## Read first, in this order

1. `docs/STATUS.md`: current milestone, next task, blockers. Update it in every commit that moves work forward.
2. `docs/PLAN.md`: milestones, acceptance criteria and cut lines for the one-day build.
3. `docs/ARCHITECTURE.md`: system shape, module map, data flow, compute topology.
4. `docs/TRD.md`: the math, the contracts, the metrics, the budgets. The code follows its notation.
5. `docs/DATA.md`: what is known about MMAUD, what is not, and the stream format.
6. `docs/DECISIONS.md`: the ADRs and open questions. Read them before changing a design choice.
7. `docs/RUNBOOK.md`: how jobs run on Kaggle through GitHub Actions.

If two documents disagree, stop. Add the conflict to the open questions in `docs/DECISIONS.md` and don't pick one silently.

## Commands

```bash
uv sync                                   # install (Python 3.11)
uv run ruff format . && uv run ruff check --fix .
uv run pyright                            # strict on athena/
uv run pytest -q                          # unit, property and synthetic end-to-end tests
uv run pytest -q -m data                  # needs streams under data/streams/
uv run athena track --seq mavic3 --sensors lidar,radar,camera --name fused
uv run athena eval runs/<run-id>
uv run athena align runs/<run-id>         # SE(3) + time offset against Leica, calib split only
gh workflow run kaggle.yml -f job=extract # remote GPU/CPU job; see RUNBOOK
```

## Repository map

```text
athena/
  config.py        frozen Config dataclasses loaded from athena.toml
  types.py         Measurement, Scan, Track, Estimate
  geometry.py      SE(3), spherical, Mei omnidirectional projection (torch, differentiable)
  models.py        constant-velocity motion model; sensor models h(x), residuals, registry
  ekf.py           predict, update (autodiff Jacobian, Joseph form), NIS
  tracker.py       gating, assignment, track lifecycle, run(scans) -> estimates
  align.py         Umeyama SE(3), time-offset search
  metrics.py       RMSE, coverage, ID switches, false tracks, NEES, latency
  sim.py           synthetic scenarios for tests and demos
  data/
    streams.py     CSR .npz read/write, heapq merge into scans
    detect.py      LiDAR/radar point clouds -> pos3 measurements (background model, clustering)
    mmaud.py       MMAUD files -> streams (written after the M2 discovery step)
  vision.py        ONNX Runtime detector -> pixel measurements
  viz.py           Rerun logging
  cli.py           athena track | eval | align | bench
kaggle/<job>/      kernel-metadata.json.tmpl + main.py (probe, extract, train, infer)
.github/workflows/ ci.yml, kaggle.yml
tests/
docs/
athena.toml        default configuration
```

Heavy dependencies that only Kaggle needs (rfdetr, tensorrt) go in `kaggle/*/main.py`, never in `athena/`.

## Code standards (non-negotiable)

The quality bar is **minimal and exact**: as little code as the problem needs, and no less. A short line that is clear beats a clever one. A clever one-liner that a reader has to decode is wrong too.

- Python 3.11, full type hints, `pyright --strict` on `athena/`, ruff for lint and format.
- **Functions over classes.** Use a class only for state with invariants (`Track`). Prefer `@dataclass(slots=True, frozen=True)`.
- **The math in `athena/` is pure:** `geometry`, `models`, `ekf`, `align` and `metrics` do no I/O, no logging, and use no globals.
- **Vectorise.** No Python loops over points, pixels or samples. Loops over tracks and scans are fine.
- **One way to do each thing:** one config (`athena.toml` into a frozen `Config`), one logger (`logging`), one CLI (`athena`), one data layout (CSR `.npz`, see TRD §6).
- **Notation follows TRD §2:** `x, P, F, Q, z, h, H, R, S, K, y`. These are the only short names allowed. Everywhere else, use names that say what the thing is.
- **Comments explain *why*, never *what*:** a sign convention, a unit, an equation reference. Remove any comment that restates the code. A docstring is one line, and only where the name and types don't already say it.
- **None of these:** dead code, commented-out code, `print`, bare `except`, silent fallbacks, speculative parameters, or a wrapper that only forwards a call.
- **Fail early with specific exceptions.** Validate inputs once, at the boundary (`config`, `data/`).
- **Dependencies:** the standard library, numpy, scipy, torch (CPU), onnxruntime, rerun-sdk and matplotlib. A new dependency needs an ADR.
- **No line budget:** the owner set no limit on total lines (ADR-027). Write the least code that fully does the job. If one line works, don't write a hundred.
- **Determinism:** the same streams and the same config give the same estimates and metrics. The tracker has no randomness.

## Tests

- Property tests (hypothesis) for the math:
  - Jacobians match finite differences
  - omni projection invariants (pinhole limit, scale along a ray)
  - Umeyama recovers a known SE(3)
  - time-offset search recovers an injected offset
- A synthetic end-to-end test (`athena/sim.py`) proves the tracker meets the TRD §8 bounds without the real data.
- Tests that need the real data are marked `@pytest.mark.data` and skip when the streams are missing.
- Never mock the code under test. Test doubles may only stand in for external services, and they must be named as doubles.

## Rules

1. **No fabricated results.** Every metric, plot, latency number and table cell must come from a recorded run in `runs/`. If a number is missing, write `pending`, never an estimate.
2. **Evaluation discipline:**
   - Fit alignment, time offsets, background models and tuning on the **calib split** (the first 30% of each sequence) only.
   - Report metrics on the **eval split** (the remaining 70%) only.
   - Train the detector only on calib-split frames.
3. **Data licence:** MMAUD is CC BY-NC-SA 4.0. Never commit dataset files, extracted streams, frames or weights trained on them. Keep shared derived data non-commercial, attributed and under the same licence.
4. **Secrets:** never put tokens or keys in files, logs or chat. Kaggle credentials live only in GitHub Actions secrets.
5. **Compute:** remote jobs run only through `kaggle.yml`, with a timeout. Don't launch paid compute (RunPod) without the owner's explicit approval.
6. **Scope:** tracking and detection research on a public dataset. No effectors, no countermeasures, no targeting features.
7. **Unknown data facts:** discover them with the `probe` or `extract` job and record them in `docs/DATA.md`. Never guess a file layout, unit, frame or field.

## Workflow

- Meet each milestone's acceptance criteria before starting a dependent milestone. Use the overlaps explicitly scheduled in `docs/PLAN.md`.
- Before coding, write down which files and contracts the change touches. After coding, run format, lint, pyright and tests, and report the actual results.
- Use small Conventional Commits (`feat(tracker): ...`). Docs and tests change in the same commit as the code.
- Record every design decision or owner decision as an ADR in `docs/DECISIONS.md`.

## Definition of done (per milestone)

- The acceptance criteria in `docs/PLAN.md` are met and shown by commands that actually ran.
- ruff, pyright and pytest are clean in CI.
- `docs/STATUS.md` is updated. `docs/DATA.md` and `docs/TRD.md` are updated if a contract changed.
- No rule above is broken.
