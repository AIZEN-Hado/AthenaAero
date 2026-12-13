# RUNBOOK: remote jobs on Kaggle through GitHub Actions

Nothing runs on the owner's laptop. GitHub Actions sends each job to Kaggle, waits for it, and stores the small outputs as an artifact.

## 1. One-time setup (owner)

1. **Kaggle:** verify your phone number (Settings). Without it, kernels get no GPU and no internet.
2. **Kaggle API token:** Kaggle › Settings › API Tokens › Generate New Token. Copy the `KGAT_…` value. It's shown only once.
3. **GitHub secret:** repo › Settings › Secrets and variables › Actions › New repository secret.
   - Name: `KAGGLE_API_TOKEN`
   - Secret: the token
4. **GitHub variable:** same page › Variables tab › New repository variable.
   - Name: `KAGGLE_USERNAME`
   - Value: your Kaggle handle
5. **Repo visibility:** public, so Kaggle can `pip install` the package at a commit (ADR-006).

## 2. `kaggle.yml` contract

- **Trigger:** `workflow_dispatch`, with inputs:
  - `job`: one of `probe`, `extract`, `train` or `infer`
  - `timeout_min`: default 180
- **Concurrency:** one run per job name.

**Steps:**
1. Check out the repo; set up Python 3.11; `pip install kaggle` (pinned).
2. **Render the metadata:** substitute `${KAGGLE_USERNAME}` and `${GITHUB_SHA}` into `kaggle/<job>/kernel-metadata.json.tmpl` and `main.py`, writing to `build/<job>/`.
3. **Auth check:** run `kaggle kernels list --mine --page-size 1`, with `KAGGLE_API_TOKEN` taken from the secret. If that fails, the job fails with a clear message (see §5).
4. Run `kaggle kernels push -p build/<job>`.
5. **Poll:** every 60 s, run `kaggle kernels status <user>/athena-<job>`. Stop on `complete`; fail on `error` or `cancelled`; fail after `timeout_min`.
6. Run `kaggle kernels output <user>/athena-<job> -p out/`.
7. **Upload the artifact:** `out/summary/**` plus the log, always (`if: always()`). Retention is 7 days.

**Kernel metadata template:**

```json
{
  "id": "${KAGGLE_USERNAME}/athena-<job>",
  "title": "athena-<job>",
  "code_file": "main.py",
  "language": "python",
  "kernel_type": "script",
  "is_private": true,
  "enable_gpu": true,
  "enable_internet": true,
  "kernel_sources": []
}
```

- `extract` sets `enable_gpu: false`.
- `train` lists `${KAGGLE_USERNAME}/athena-extract` in `kernel_sources`.
- `infer` lists both `extract` and `train`.

**Kernel conventions:**
- The first line of `main.py` installs the package:

  ```
  pip install "athenaaero @ git+https://github.com/AIZEN-Hado/athenaaero@${GITHUB_SHA}"
  ```

  The distribution is named `athenaaero`; the import package is `athena`.

- Large outputs go to `/kaggle/working/`, where the next kernels can chain from them.
- Small outputs meant for GitHub go to `/kaggle/working/summary/`, kept under 200 MB.
- Every kernel writes `summary/run.json` with `job`, `sha`, the start and end time, and its status.

## 3. Running jobs

**Agent:**

```bash
gh workflow run kaggle.yml -f job=extract
gh run watch "$(gh run list -w kaggle.yml -L 1 --json databaseId -q '.[0].databaseId')"
gh run download <run-id> -D data/remote/extract
```

**Owner:** Actions tab › "kaggle" › Run workflow › choose a job › Run.

**Order:** `probe` → `extract` → `train` → `infer`. `train` and `infer` reuse the latest `extract` output.

## 4. Quotas and cost

- Kaggle gives a free weekly GPU quota with session limits. `probe` reports the remaining quota where the API exposes it. Don't run GPU jobs speculatively.
- GitHub Actions: on a public repo, standard runners are free. The runner only waits while Kaggle does the work.
- RunPod is **not** part of the MVP. Use it only with the owner's explicit approval for a specific run.

## 5. Troubleshooting

| Symptom | Fix |
|---|---|
| Auth check fails with `KAGGLE_API_TOKEN` | The installed CLI may need the legacy key. Add secrets `KAGGLE_USERNAME` + `KAGGLE_KEY` (Settings › API › Legacy credentials), switch the workflow env, and record it as an ADR |
| Kernel has no GPU or no internet | The phone number isn't verified, or the quota is used up. Check `env.json` from `probe` |
| `pip install git+…` fails in the kernel | The repo is private. Use the ADR-006 fallback (a wheel uploaded as a Kaggle dataset) |
| `snapshot_download` is slow or fails | Keep `HF_HUB_DISABLE_XET=1` set; narrow `allow_patterns`; retry once |
| Artifact too large | Write only measurement streams to `summary/`, never raw points or frames |
