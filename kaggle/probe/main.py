import json
import logging
import platform
import re
import shutil
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path


def probe_tensorrt(cuda_major: str) -> dict[str, str | int | bool | None]:
    version_command = [
        sys.executable,
        "-c",
        "import sys, tensorrt; sys.stdout.write(tensorrt.__version__)",
    ]
    imported = subprocess.run(
        version_command, stdout=subprocess.PIPE, text=True, check=False
    )
    if imported.returncode == 0:
        return {
            "preinstalled": True,
            "version": imported.stdout.strip(),
            "install": None,
        }

    try:
        installed = subprocess.run(
            [
                sys.executable,
                "-m",
                "pip",
                "install",
                "--no-cache-dir",
                f"tensorrt-cu{cuda_major}",
            ],
            check=False,
            timeout=600,
        )
    except subprocess.TimeoutExpired:
        logging.getLogger(__name__).warning("TensorRT installation timed out")
        return {"preinstalled": False, "version": None, "install": "timed_out"}
    imported = subprocess.run(
        version_command, stdout=subprocess.PIPE, text=True, check=False
    )
    return {
        "preinstalled": False,
        "version": imported.stdout.strip() if imported.returncode == 0 else None,
        "install": installed.returncode,
    }


def main() -> None:
    start = datetime.now(UTC)
    sha = "${GITHUB_SHA}"
    summary = Path("/kaggle/working/summary")
    summary.mkdir(parents=True, exist_ok=True)
    status = "error"
    try:
        subprocess.run(
            [
                sys.executable,
                "-m",
                "pip",
                "install",
                "--no-deps",
                f"athenaaero @ git+https://github.com/AIZEN-Hado/athenaaero@{sha}",
            ],
            check=True,
        )
        gpu_names = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"], text=True
        ).splitlines()
        driver = subprocess.check_output(["nvidia-smi"], text=True)
        cuda = re.search(r"CUDA Version: (([0-9]+)\.[0-9]+)", driver)
        if not gpu_names or cuda is None:
            raise RuntimeError("nvidia-smi did not report a GPU name and CUDA version")
        report = {
            "python": platform.python_version(),
            "gpu_names": gpu_names,
            "cuda_driver_max": cuda[1],
            "free_disk_bytes": shutil.disk_usage(summary).free,
            "tensorrt": probe_tensorrt(cuda[2]),
        }
        (summary / "env.json").write_text(json.dumps(report, indent=2) + "\n")
        status = "complete"
    finally:
        run = {
            "job": "probe",
            "sha": sha,
            "start": start.isoformat(),
            "end": datetime.now(UTC).isoformat(),
            "status": status,
        }
        (summary / "run.json").write_text(json.dumps(run, indent=2) + "\n")


if __name__ == "__main__":
    main()
