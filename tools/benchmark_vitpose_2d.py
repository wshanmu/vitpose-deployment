#!/usr/bin/env python
"""Benchmark true cross-frame ViTPose batches on real images."""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from mmcv.parallel import collate, scatter
from mmdet.apis import inference_detector, init_detector
from mmpose.apis import init_pose_model, process_mmdet_results
from mmpose.apis.inference import _box2cs
from mmpose.datasets import DatasetInfo
from mmpose.datasets.pipelines import Compose


IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def parse_args():
    parser = argparse.ArgumentParser(
        description="Benchmark ViTPose with true batches containing different frames."
    )
    parser.add_argument("--img-root", required=True)
    parser.add_argument("--pose-config", required=True)
    parser.add_argument("--pose-checkpoint", required=True)
    parser.add_argument("--det-config")
    parser.add_argument("--det-checkpoint")
    parser.add_argument("--bbox-json")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--bbox-thr", type=float, default=0.5)
    parser.add_argument(
        "--batch-sizes",
        type=int,
        nargs="+",
        default=[1, 2, 4, 8, 16],
    )
    parser.add_argument(
        "--det-batch-sizes",
        type=int,
        nargs="+",
        default=[1, 2, 4, 8],
    )
    parser.add_argument("--num-images", type=int, default=64)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--iterations", type=int, default=20)
    parser.add_argument("--det-iterations", type=int, default=10)
    parser.add_argument(
        "--flip-test",
        choices=["on", "off", "both"],
        default="both",
        help="Benchmark test-time horizontal flip augmentation.",
    )
    parser.add_argument("--out-json")
    args = parser.parse_args()
    if not args.bbox_json and (not args.det_config or not args.det_checkpoint):
        parser.error(
            "provide --bbox-json or both --det-config and --det-checkpoint"
        )
    return args


def collect_images(root, limit):
    images = sorted(
        path
        for path in Path(root).iterdir()
        if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES
    )
    if not images:
        raise FileNotFoundError(f"no images found in {root}")
    return images[:limit]


def detect_boxes(detector, image_paths, bbox_thr):
    """Detect one highest-scoring person per frame outside timed pose tests."""
    samples = []
    detection_times = []
    for image_path in image_paths:
        torch.cuda.synchronize()
        start = time.perf_counter()
        result = inference_detector(detector, str(image_path))
        torch.cuda.synchronize()
        detection_times.append(time.perf_counter() - start)

        people = process_mmdet_results(result, cat_id=1)
        people = [
            person for person in people if float(person["bbox"][4]) >= bbox_thr
        ]
        if not people:
            continue
        person = max(people, key=lambda item: float(item["bbox"][4]))
        x1, y1, x2, y2, score = map(float, person["bbox"])
        samples.append(
            {
                "image": str(image_path),
                "bbox_xywh": np.array(
                    [x1, y1, x2 - x1 + 1, y2 - y1 + 1, score],
                    dtype=np.float32,
                ),
            }
        )
    return samples, detection_times


def load_bbox_samples(path, image_paths, bbox_thr):
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    images = data.get("images", {})
    samples = []
    for image_path in image_paths:
        people = images.get(str(image_path.resolve()), [])
        people = [
            person
            for person in people
            if float(person["bbox"][4]) >= bbox_thr
        ]
        if not people:
            continue
        person = max(people, key=lambda item: float(item["bbox"][4]))
        x1, y1, x2, y2, score = map(float, person["bbox"])
        samples.append(
            {
                "image": str(image_path),
                "bbox_xywh": np.array(
                    [x1, y1, x2 - x1 + 1, y2 - y1 + 1, score],
                    dtype=np.float32,
                ),
            }
        )
    return samples, data.get("timing")


def benchmark_detector(detector, image_paths, batch_sizes, warmup, iterations):
    rows = []
    for batch_size in batch_sizes:
        paths = [
            str(image_paths[index % len(image_paths)])
            for index in range(batch_size)
        ]
        try:
            for _ in range(warmup):
                inference_detector(detector, paths)
            torch.cuda.synchronize()

            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
            start = time.perf_counter()
            for _ in range(iterations):
                inference_detector(detector, paths)
            torch.cuda.synchronize()
            elapsed = time.perf_counter() - start

            batch_ms = elapsed * 1000.0 / iterations
            rows.append(
                {
                    "batch_size": batch_size,
                    "batch_ms": batch_ms,
                    "ms_per_frame": batch_ms / batch_size,
                    "fps": batch_size * 1000.0 / batch_ms,
                    "peak_memory_mib": (
                        torch.cuda.max_memory_allocated() / (1024**2)
                    ),
                }
            )
        except RuntimeError as error:
            if "out of memory" not in str(error).lower():
                raise
            torch.cuda.empty_cache()
            rows.append({"batch_size": batch_size, "oom": True})
    return rows


def print_detector_rows(rows):
    print("\nFaster R-CNN detector batching")
    print("batch | ms/frame | FPS | peak MiB")
    for row in rows:
        if row.get("oom"):
            print(f"{row['batch_size']:>5} | OOM")
            continue
        print(
            f"{row['batch_size']:>5} | "
            f"{row['ms_per_frame']:>8.2f} | "
            f"{row['fps']:>5.2f} | "
            f"{row['peak_memory_mib']:>8.0f}"
        )


class PoseBatchBuilder:
    def __init__(self, model):
        self.model = model
        self.cfg = model.cfg
        self.pipeline = Compose(self.cfg.test_pipeline)
        dataset_info_cfg = self.cfg.data["test"].get("dataset_info")
        if dataset_info_cfg is None:
            raise ValueError("pose config does not contain dataset_info")
        dataset_info = DatasetInfo(dataset_info_cfg)
        self.dataset_name = dataset_info.dataset_name
        self.flip_pairs = dataset_info.flip_pairs
        self.device = next(model.parameters()).device

    def build(self, samples):
        batch = []
        for bbox_id, sample in enumerate(samples):
            bbox = sample["bbox_xywh"]
            center, scale = _box2cs(self.cfg, bbox)
            data = {
                "center": center,
                "scale": scale,
                "bbox_score": bbox[4],
                "bbox_id": bbox_id,
                "dataset": self.dataset_name,
                "joints_3d": np.zeros(
                    (self.cfg.data_cfg.num_joints, 3), dtype=np.float32
                ),
                "joints_3d_visible": np.zeros(
                    (self.cfg.data_cfg.num_joints, 3), dtype=np.float32
                ),
                "rotation": 0,
                "ann_info": {
                    "image_size": np.array(self.cfg.data_cfg["image_size"]),
                    "num_joints": self.cfg.data_cfg["num_joints"],
                    "flip_pairs": self.flip_pairs,
                },
                "image_file": sample["image"],
            }
            batch.append(self.pipeline(data))

        batch = collate(batch, samples_per_gpu=len(batch))
        return scatter(batch, [self.device])[0]


def forward(model, batch):
    with torch.no_grad():
        return model(
            img=batch["img"],
            img_metas=batch["img_metas"],
            return_loss=False,
            return_heatmap=False,
        )


def cyclic_batch(samples, batch_size, offset):
    return [
        samples[(offset + index) % len(samples)] for index in range(batch_size)
    ]


def benchmark_forward(model, builder, samples, batch_size, warmup, iterations):
    batch = builder.build(cyclic_batch(samples, batch_size, 0))
    for _ in range(warmup):
        forward(model, batch)
    torch.cuda.synchronize()

    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(iterations):
        forward(model, batch)
    end.record()
    end.synchronize()

    total_ms = start.elapsed_time(end)
    batch_ms = total_ms / iterations
    return {
        "batch_ms": batch_ms,
        "ms_per_frame": batch_ms / batch_size,
        "fps": batch_size * 1000.0 / batch_ms,
        "peak_memory_mib": torch.cuda.max_memory_allocated() / (1024**2),
    }


def benchmark_pipeline(model, builder, samples, batch_size, warmup, iterations):
    for index in range(warmup):
        batch = builder.build(cyclic_batch(samples, batch_size, index * batch_size))
        forward(model, batch)
    torch.cuda.synchronize()

    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    for index in range(iterations):
        batch = builder.build(
            cyclic_batch(samples, batch_size, index * batch_size)
        )
        forward(model, batch)
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - start

    batch_ms = elapsed * 1000.0 / iterations
    return {
        "batch_ms": batch_ms,
        "ms_per_frame": batch_ms / batch_size,
        "fps": batch_size * 1000.0 / batch_ms,
        "peak_memory_mib": torch.cuda.max_memory_allocated() / (1024**2),
    }


def benchmark_mode(model, builder, samples, args, flip_test):
    model.test_cfg["flip_test"] = flip_test
    rows = []
    for batch_size in args.batch_sizes:
        try:
            forward_result = benchmark_forward(
                model,
                builder,
                samples,
                batch_size,
                args.warmup,
                args.iterations,
            )
            pipeline_result = benchmark_pipeline(
                model,
                builder,
                samples,
                batch_size,
                args.warmup,
                args.iterations,
            )
            rows.append(
                {
                    "batch_size": batch_size,
                    "forward": forward_result,
                    "pose_pipeline": pipeline_result,
                }
            )
        except RuntimeError as error:
            if "out of memory" not in str(error).lower():
                raise
            torch.cuda.empty_cache()
            rows.append({"batch_size": batch_size, "oom": True})
    return rows


def print_rows(mode, rows):
    print(f"\nflip_test={mode}")
    print(
        "batch | forward ms/frame | forward FPS | pipeline ms/frame | "
        "pipeline FPS | peak MiB"
    )
    for row in rows:
        if row.get("oom"):
            print(f"{row['batch_size']:>5} | OOM")
            continue
        forward_result = row["forward"]
        pipeline_result = row["pose_pipeline"]
        peak = max(
            forward_result["peak_memory_mib"],
            pipeline_result["peak_memory_mib"],
        )
        print(
            f"{row['batch_size']:>5} | "
            f"{forward_result['ms_per_frame']:>16.2f} | "
            f"{forward_result['fps']:>11.2f} | "
            f"{pipeline_result['ms_per_frame']:>17.2f} | "
            f"{pipeline_result['fps']:>12.2f} | "
            f"{peak:>8.0f}"
        )


def main():
    args = parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for this benchmark")

    image_paths = collect_images(args.img_root, args.num_images)
    detector_rows = []
    detector_summary = None
    if args.bbox_json:
        samples, detector_summary = load_bbox_samples(
            args.bbox_json, image_paths, args.bbox_thr
        )
    else:
        detector = init_detector(
            args.det_config, args.det_checkpoint, device=args.device
        )
        detector_rows = benchmark_detector(
            detector,
            image_paths,
            args.det_batch_sizes,
            args.warmup,
            args.det_iterations,
        )
        print_detector_rows(detector_rows)
        samples, detection_times = detect_boxes(
            detector, image_paths, args.bbox_thr
        )
        detection_array = np.array(detection_times, dtype=np.float64)
        detector_summary = {
            "mean_ms_per_frame": float(detection_array.mean() * 1000.0),
            "median_ms_per_frame": float(
                np.median(detection_array) * 1000.0
            ),
            "fps_from_mean": float(1.0 / detection_array.mean()),
        }
        del detector
        torch.cuda.empty_cache()

    if len(samples) < max(args.batch_sizes):
        raise RuntimeError(
            f"only {len(samples)} person detections; need at least "
            f"{max(args.batch_sizes)}"
        )

    pose_model = init_pose_model(
        args.pose_config, args.pose_checkpoint, device=args.device
    )
    builder = PoseBatchBuilder(pose_model)

    flip_modes = {
        "on": [True],
        "off": [False],
        "both": [True, False],
    }[args.flip_test]
    modes = {}
    for flip_test in flip_modes:
        mode = "on" if flip_test else "off"
        rows = benchmark_mode(
            pose_model, builder, samples, args, flip_test=flip_test
        )
        modes[mode] = rows
        print_rows(mode, rows)

    if args.bbox_json:
        print(
            "\nprecomputed YOLO detector: "
            f"{detector_summary['milliseconds_per_frame']:.2f} ms/frame, "
            f"{detector_summary['fps']:.2f} FPS"
        )
    else:
        print(
            "\nsequential Faster R-CNN detector: "
            f"{detector_summary['mean_ms_per_frame']:.2f} ms/frame, "
            f"{detector_summary['fps_from_mean']:.2f} FPS"
        )

    output = {
        "gpu": torch.cuda.get_device_name(0),
        "torch": torch.__version__,
        "pose_config": args.pose_config,
        "images_requested": len(image_paths),
        "images_with_person": len(samples),
        "bbox_threshold": args.bbox_thr,
        "warmup": args.warmup,
        "iterations": args.iterations,
        "detector_sequential": detector_summary,
        "detector_batches": detector_rows,
        "pose": modes,
    }
    if args.out_json:
        output_path = Path(args.out_json)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(output, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
