import json
import os
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path
from traceback import extract_tb

import numpy as np

SEQUENCE = "V1/filesystem_format/Mavic3"
REPO = "Yuan-Shenghai/MMAUD"


def label_boxes(
    positions: np.ndarray, camera: dict, intrinsics, diameter: float
) -> np.ndarray:
    """Box `[x, y, w, h]` per frame for drone positions in W, NaN where off-image (ADR-030)."""
    import torch

    from athena.geometry import omni_project

    T = np.array(camera["T_SB"])
    centre = positions @ T[:3, :3].T + T[:3, 3]
    half = (
        diameter
        / 2
        * np.array([[0, 0, 0], [1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0]])
    )
    corners = omni_project(torch.tensor(centre[:, None] + half), intrinsics).numpy()
    low, high = corners.min(axis=1), corners.max(axis=1)
    visible = (centre[:, 2] / np.linalg.norm(centre, axis=1) > -intrinsics.xi) & (
        (low >= 0).all(1) & (high < (intrinsics.width, intrinsics.height)).all(1)
    )
    return np.where(visible[:, None], np.c_[low, high - low], np.nan)


def train(sha: str, working: Path) -> dict[str, object]:
    from urllib.request import urlopen

    from huggingface_hub import HfApi, snapshot_download
    from PIL import Image
    from rfdetr import RFDETRNano

    from athena.align import interpolate
    from athena.config import load_config
    from athena.types import CameraIntrinsics

    calib_path = next(Path("/kaggle/input").rglob("streams/mavic3/calib.json"))
    config_path = working / "athena.toml"
    with urlopen(
        f"https://raw.githubusercontent.com/AIZEN-Hado/athenaaero/{sha}/athena.toml"
    ) as source:
        config_path.write_bytes(source.read())
    config = load_config(config_path)
    calib = json.loads(calib_path.read_text())
    gt = np.load(calib_path.parent / "gt.npz")
    gt_t, gt_p = gt["t"], gt["p"]
    calib_end = gt_t[0] + config.split.calib_fraction * (gt_t[-1] - gt_t[0])

    api = HfApi()
    revision = api.dataset_info(REPO, token=False).sha
    images = sorted(
        (
            path
            for path in api.list_repo_files(
                REPO, repo_type="dataset", revision=revision, token=False
            )
            if path.startswith(f"{SEQUENCE}/image/")
            and gt_t[0] <= float(Path(path).stem) < calib_end
        ),
        key=lambda path: float(Path(path).stem),
    )
    raw = working / "raw"
    snapshot_download(
        REPO,
        repo_type="dataset",
        revision=revision,
        allow_patterns=images,
        local_dir=raw,
        token=False,
    )

    camera = calib["camera"]
    intrinsics = CameraIntrinsics(
        *(
            camera[key]
            for key in (
                "xi",
                "fx",
                "fy",
                "cx",
                "cy",
                "k1",
                "k2",
                "p1",
                "p2",
                "width",
                "height",
            )
        )
    )
    times = np.array([float(Path(path).stem) for path in images])
    # Calib-split Leica positions at each frame's GT time label it (ADR-030).
    positions = interpolate(gt_t, gt_p, times + camera["source"]["time_offset_s"])
    boxes = label_boxes(positions, camera, intrinsics, config.camera.drone_diameter_m)
    # Split by time so neighbouring frames never straddle train and valid.
    split = int(0.8 * len(images))
    dataset = working / "dataset"
    for name, part in (("train", range(split)), ("valid", range(split, len(images)))):
        folder = dataset / name
        folder.mkdir(parents=True)
        coco = {
            "images": [],
            "annotations": [],
            "categories": [{"id": 1, "name": "drone"}],
        }
        for index in part:
            file_name = f"{Path(images[index]).stem}.jpg"
            # The left camera is the first `width` columns of the stereo image (DATA §4).
            Image.open(raw / images[index]).convert("RGB").crop(
                (0, 0, intrinsics.width, intrinsics.height)
            ).save(folder / file_name, quality=95)
            coco["images"].append(
                {
                    "id": index,
                    "file_name": file_name,
                    "width": intrinsics.width,
                    "height": intrinsics.height,
                }
            )
            if not np.isnan(boxes[index]).any():
                box = boxes[index]
                coco["annotations"].append(
                    {
                        "id": len(coco["annotations"]),
                        "image_id": index,
                        "category_id": 1,
                        "bbox": box.tolist(),
                        "area": float(box[2] * box[3]),
                        "iscrowd": 0,
                    }
                )
        (folder / "_annotations.coco.json").write_text(json.dumps(coco))

    output = working / "model"
    resolution = config.camera.train_resolution
    RFDETRNano(resolution=resolution).train(
        dataset_dir=str(dataset),
        epochs=config.camera.train_epochs,
        # Effective batch 8 at 768 px within 16 GB of GPU memory.
        batch_size=4,
        grad_accum_steps=2,
        output_dir=str(output),
        run_test=False,
    )
    model = RFDETRNano(
        pretrain_weights=str(output / "checkpoint_best_total.pth"),
        resolution=resolution,
    )
    model.export(output_dir=str(output))

    found = matched = predicted = 0
    for index in range(split, len(images)):
        detections = model.predict(
            Image.open(dataset / "valid" / f"{Path(images[index]).stem}.jpg"),
            threshold=config.camera.score_min,
        )
        centres = (detections.xyxy[:, :2] + detections.xyxy[:, 2:]) / 2
        predicted += len(centres)
        if np.isnan(boxes[index]).any():
            continue
        x, y, w, h = boxes[index]
        found += 1
        # A detection counts when its centre falls inside the label box.
        matched += bool(
            ((centres >= (x, y)) & (centres <= (x + w, y + h))).all(1).any()
        )
    labelled = boxes[~np.isnan(boxes).any(axis=1)]
    return {
        "label_source": "auto: calib-split Leica GT projected into the left camera (ADR-030; no official 2D labels, DATA Q6)",
        "calib_frames": len(images),
        "labelled_frames": len(labelled),
        "median_box_px": float(np.median(labelled[:, 2:])),
        "train_frames": split,
        "valid_frames": len(images) - split,
        "valid_labels": found,
        "valid_recall_at_score_min": matched / found if found else None,
        "valid_detections": predicted,
        "onnx": sorted(path.name for path in output.glob("*.onnx")),
    }


def main() -> None:
    start = datetime.now(UTC)
    sha = "${GITHUB_SHA}"
    working = Path("/kaggle/working")
    summary = working / "summary"
    summary.mkdir(parents=True, exist_ok=True)
    status = "error"
    failure: dict[str, object] | None = None
    try:
        subprocess.run(
            [
                sys.executable,
                "-m",
                "pip",
                "install",
                "--force-reinstall",
                "--no-deps",
                f"athenaaero @ git+https://github.com/AIZEN-Hado/athenaaero@{sha}",
            ],
            check=True,
        )
        subprocess.run(
            [
                sys.executable,
                "-m",
                "pip",
                "install",
                "rfdetr[train,loggers,onnx]",
                "torchvision",
                "huggingface_hub",
            ],
            check=True,
        )
        os.environ["HF_HUB_DISABLE_XET"] = "1"
        metrics = train(sha, working)
        (summary / "train_metrics.json").write_text(
            json.dumps(metrics, indent=2) + "\n"
        )
        status = "complete"
    except Exception as error:
        failure = {
            "type": type(error).__name__,
            "locations": [
                f"{Path(frame.filename).name}:{frame.lineno} in {frame.name}"
                for frame in extract_tb(error.__traceback__)[-5:]
            ],
        }
        raise
    finally:
        run = {
            "job": "train",
            "sha": sha,
            "start": start.isoformat(),
            "end": datetime.now(UTC).isoformat(),
            "status": status,
        }
        if failure is not None:
            run["failure"] = failure
        (summary / "run.json").write_text(json.dumps(run, indent=2) + "\n")


if __name__ == "__main__":
    main()
