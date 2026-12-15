# RUNBOOK: remote jobs on Kaggle through GitHub Actions

GitHub Actions sends each job to Kaggle, waits for it, and uploads allowlisted reports. Dataset-derived outputs stay in private Kaggle kernels (ADR-012).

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
1. Check out the repo, set up Python 3.11, and run `pip install kaggle==2.2.5 six==1.17.0`. Check `kaggle --version` before loading credentials. [Kaggle CLI changelog](https://github.com/Kaggle/kaggle-cli/blob/main/CHANGELOG.md)
2. **Render the metadata:** substitute `${KAGGLE_USERNAME}` and `${GITHUB_SHA}` into `kaggle/<job>/kernel-metadata.json.tmpl` and `main.py`, writing to `build/<job>/`.
3. **Auth check:** run `kaggle kernels list --mine --page-size 1`, with `KAGGLE_API_TOKEN` taken from the secret. If that fails, the job fails with a clear message (see §5).
4. Run `kaggle kernels push -p build/<job>` with the requested timeout in seconds.
5. **Poll the pushed version** every 60 s with `kaggle kernels status <user>/athena-<job>/v<version>`. Stop on `complete`, fail on `error` or `cancelled`, and fail after `timeout_min`.
6. Use `kaggle kernels output` for that version. For `probe`, fetch the environment and run reports and the log. For `extract`, download streams to the runner's temporary workspace and run `pytest -m data` there.
7. **Upload allowlisted reports** with a 7-day retention and `if: always()`. The `probe` artifact contains `env.json`, `run.json` and its logs. Public artifacts for data jobs are limited to safe reports such as test results. Measurement streams, frames and trained weights stay in private Kaggle outputs.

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
- Each `main.py` installs the package from the source commit at startup:

  ```
  pip install "athenaaero @ git+https://github.com/AIZEN-Hado/athenaaero@${GITHUB_SHA}"
  ```

  The distribution is named `athenaaero`; the import package is `athena`.

- Large outputs go to `/kaggle/working/`, where the next kernels can chain from them.
- Each kernel's reports go to `/kaggle/working/summary/`. The private streams output stays under 200 MB.
- Every kernel writes `summary/run.json` with `job`, `sha`, the start and end time, and its status.

## 3. Running jobs

**Agent:**

```bash
gh workflow run kaggle.yml -f job=probe
gh run watch "$(gh run list -w kaggle.yml -L 1 --json databaseId -q '.[0].databaseId')"
gh run download <run-id> -n probe -D data/remote/probe
```

**Owner:** Actions tab › "kaggle" › Run workflow › choose a job › Run.

**Order:** `probe` → `extract` → `train` → `infer`. `train` and `infer` reuse the latest `extract` output.

For local runs, download the streams from the private `athena-extract` kernel as an authorized Kaggle user.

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
| Private streams output too large | Keep the compact CSR streams below 200 MB and store frames separately in the private kernel |

## Hugging Face token (optional, faster downloads)

Anonymous MMAUD downloads are rate-limited (HTTP 429), with pauses of about 3–4 minutes. The kernels pass `token=None`, so `huggingface_hub` uses `HF_TOKEN` when it is set and stays anonymous otherwise.

1. On huggingface.co, go to **Settings → Access Tokens** and create a **Read** token.
2. Store it in **RunPod → Secrets** as `hf_token`. Pods receive it as `HF_TOKEN={{ RUNPOD_SECRET_hf_token }}`.
3. Never put the token in this repository, in logs or in chat (AGENTS rule 4).
