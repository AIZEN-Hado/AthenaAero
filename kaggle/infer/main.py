import json
import os
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path
from time import perf_counter
from traceback import extract_tb

import numpy as np

SEQUENCE = "V1/filesystem_format/Mavic3"
REPO = "Yuan-Shenghai/MMAUD"


def tensorrt_fp16(onnx: Path, work: Path) -> dict[str, object]:
    import tensorrt as trt
    import torch

    # TensorRT 11 removed precision flags; FP16 comes from an offline AutoCast of the ONNX (ADR-031).
    fp16 = work / "model_fp16.onnx"
    subprocess.run(
        [
            sys.executable,
            "-m",
            "modelopt.onnx.autocast",
            "--onnx_path",
            str(onnx),
            "--output_path",
            str(fp16),
        ],
        check=True,
    )
    logger = trt.Logger(trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(0)
    parser = trt.OnnxParser(network, logger)
    if not parser.parse_from_file(str(fp16)):
        raise RuntimeError(
            f"ONNX parse failed: {[str(parser.get_error(i)) for i in range(parser.num_errors)]}"
        )
    plan = builder.build_serialized_network(network, builder.create_builder_config())
    if plan is None:
        raise RuntimeError("TensorRT engine build failed")
    engine = trt.Runtime(logger).deserialize_cuda_engine(plan)
    context = engine.create_execution_context()
    buffers = []
    for index in range(engine.num_io_tensors):
        name = engine.get_tensor_name(index)
        shape = tuple(engine.get_tensor_shape(name))
        if min(shape) < 0:
            raise ValueError(
                f"Dynamic shape {shape} for {name}; the benchmark needs a static export"
            )
        dtype = torch.from_numpy(
            np.empty(0, dtype=trt.nptype(engine.get_tensor_dtype(name)))
        ).dtype
        buffers.append(torch.zeros(shape, dtype=dtype, device="cuda"))
        context.set_tensor_address(name, buffers[-1].data_ptr())
    stream = torch.cuda.Stream()
    for _ in range(20):
        context.execute_async_v3(stream.cuda_stream)
    stream.synchronize()
    milliseconds = []
    for _ in range(200):
        start, end = (
            torch.cuda.Event(enable_timing=True),
            torch.cuda.Event(enable_timing=True),
        )
        start.record(stream)
        context.execute_async_v3(stream.cuda_stream)
        end.record(stream)
        end.synchronize()
        milliseconds.append(start.elapsed_time(end))
    p50 = float(np.percentile(milliseconds, 50))
    return {
        "tensorrt_version": trt.__version__,
        "gpu": torch.cuda.get_device_name(),
        "input_shape": list(buffers[0].shape),
        "p50_ms": p50,
        "p90_ms": float(np.percentile(milliseconds, 90)),
        "fps_at_p50": 1000 / p50,
        "runs": len(milliseconds),
    }


def onnxruntime_cpu(onnx: Path) -> dict[str, object]:
    import onnxruntime

    # Two threads match the TRD §9 2-core CPU budget; the default oversubscribes shared hosts.
    options = onnxruntime.SessionOptions()
    options.intra_op_num_threads, options.inter_op_num_threads = 2, 1
    session = onnxruntime.InferenceSession(
        str(onnx), options, providers=["CPUExecutionProvider"]
    )
    inputs = {
        item.name: np.random.default_rng(0).random(
            [int(size) for size in item.shape], dtype=np.float32
        )
        for item in session.get_inputs()
    }
    session.run(None, inputs)
    milliseconds = []
    for _ in range(30):
        started = perf_counter()
        session.run(None, inputs)
        milliseconds.append(1000 * (perf_counter() - started))
    return {
        "p50_ms": float(np.percentile(milliseconds, 50)),
        "threads": 2,
        "runs": len(milliseconds),
    }


def camera_stream(
    checkpoint: Path, onnx: Path, streams: Path, sha: str, raw: Path
) -> dict[str, object]:
    from urllib.request import urlopen

    from huggingface_hub import HfApi, snapshot_download
    from PIL import Image
    from rfdetr import RFDETRNano

    from athena.config import load_config
    from athena.data.streams import Stream, read_ground_truth, write_stream
    from athena.vision import camera_stream as onnx_camera_stream

    config_path = raw / "athena.toml"
    raw.mkdir(parents=True, exist_ok=True)
    with urlopen(
        f"https://raw.githubusercontent.com/AIZEN-Hado/athenaaero/{sha}/athena.toml"
    ) as source:
        config_path.write_bytes(source.read())
    config = load_config(config_path)
    camera = json.loads((streams / "calib.json").read_text())["camera"]
    width, height = camera["width"], camera["height"]

    api = HfApi()
    revision = api.dataset_info(REPO, token=False).sha
    images = sorted(
        (
            path
            for path in api.list_repo_files(
                REPO, repo_type="dataset", revision=revision, token=False
            )
            if path.startswith(f"{SEQUENCE}/image/")
        ),
        key=lambda path: float(Path(path).stem),
    )
    snapshot_download(
        REPO,
        repo_type="dataset",
        revision=revision,
        allow_patterns=images,
        local_dir=raw,
        token=False,
        max_workers=16,
    )

    gt_t, _ = read_ground_truth(streams / "gt.npz")
    eval_start = gt_t[0] + config.split.calib_fraction * (gt_t[-1] - gt_t[0])
    evaluation = [
        raw / path
        for path in images
        if eval_start <= float(Path(path).stem) <= gt_t[-1]
    ]
    if not evaluation:
        raise ValueError("No camera samples in the evaluation split")
    samples = [
        evaluation[index]
        for index in np.linspace(
            0, len(evaluation) - 1, min(8, len(evaluation)), dtype=int
        )
    ]
    onnx_sample = onnx_camera_stream(onnx, samples, width, height, config.camera)

    model = RFDETRNano(
        pretrain_weights=str(checkpoint), resolution=config.camera.train_resolution
    )
    z, R, score, counts = [], [], [], []
    for path in images:
        # The left camera is the first `width` columns of the stereo image (DATA §4).
        image = Image.open(raw / path).convert("RGB")
        detections = model.predict(
            image.crop((0, 0, width, image.height)), threshold=config.camera.score_min
        )
        size = detections.xyxy[:, 2:] - detections.xyxy[:, :2]
        z.append((detections.xyxy[:, :2] + detections.xyxy[:, 2:]) / 2)
        # TRD §3: pixel noise scales with the box, R = diag((κw)², (κh)²).
        R.append(((config.camera.kappa * size) ** 2)[:, :, None] * np.eye(2))
        score.append(detections.confidence)
        counts.append(len(detections.xyxy))
    stream = Stream(
        np.array([float(Path(path).stem) for path in images]),
        np.concatenate(([0], np.cumsum(counts))).astype(np.int64),
        np.concatenate(z).astype(np.float64).reshape(-1, 2),
        np.concatenate(R).astype(np.float64),
        "pixel",
        np.concatenate(score).astype(np.float32),
    )
    write_stream(streams / "camera.npz", stream)
    return {
        "frames": len(images),
        "detections": int(sum(counts)),
        "frames_with_detection": int(np.count_nonzero(counts)),
        "onnx_sample": {"frames": len(onnx_sample.t), "detections": len(onnx_sample.z)},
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
                "rfdetr",
                # Same resolver run, so torchvision is built for the torch rfdetr installs.
                "torchvision",
                "huggingface_hub",
                "onnxruntime",
                "tensorrt-cu13",
            ],
            check=True,
        )
        subprocess.run(
            [
                sys.executable,
                "-m",
                "pip",
                "install",
                "--extra-index-url",
                "https://pypi.nvidia.com",
                "nvidia-modelopt[onnx]",
            ],
            check=True,
        )
        os.environ["HF_HUB_DISABLE_XET"] = "1"
        model_dir = next(
            Path("/kaggle/input").rglob("model/checkpoint_best_total.pth")
        ).parent
        onnx = min(model_dir.glob("*.onnx"))
        # The train report travels with inference, so a failed report download loses nothing.
        (summary / "train_metrics.json").write_bytes(
            (model_dir.parent / "summary" / "train_metrics.json").read_bytes()
        )
        bench = {
            "model": onnx.name,
            "tensorrt_fp16": tensorrt_fp16(onnx, working),
            "onnxruntime_cpu": onnxruntime_cpu(onnx),
        }
        (summary / "bench.json").write_text(json.dumps(bench, indent=2) + "\n")
        streams = working / "streams" / "mavic3"
        streams.mkdir(parents=True, exist_ok=True)
        extract = next(Path("/kaggle/input").rglob("streams/mavic3/calib.json")).parent
        for name in ("calib.json", "gt.npz", "lidar.npz", "radar.npz"):
            (streams / name).write_bytes((extract / name).read_bytes())
        report = camera_stream(
            model_dir / "checkpoint_best_total.pth",
            onnx,
            streams,
            sha,
            Path("/kaggle/tmp/MMAUD"),
        )
        (summary / "camera.json").write_text(json.dumps(report, indent=2) + "\n")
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
            "job": "infer",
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
