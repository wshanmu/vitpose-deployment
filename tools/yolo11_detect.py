#!/usr/bin/env python
"""Run batched YOLO11 person detection and export ViTPose-compatible boxes."""

import argparse
import json
import time
from pathlib import Path

import torch
from ultralytics import YOLO


IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def parse_args():
    parser = argparse.ArgumentParser(
        description="Export YOLO11 person boxes in original-image coordinates."
    )
    parser.add_argument("--model", default="yolo11s.pt")
    input_group = parser.add_mutually_exclusive_group(required=True)
    input_group.add_argument("--img")
    input_group.add_argument("--img-root")
    parser.add_argument("--out-json", required=True)
    parser.add_argument("--device", default="0")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--conf", type=float, default=0.5)
    parser.add_argument("--iou", type=float, default=0.7)
    parser.add_argument("--fp32", action="store_true")
    parser.add_argument("--warmup", type=int, default=0)
    parser.add_argument("--iterations", type=int, default=1)
    parser.add_argument("--num-images", type=int)
    return parser.parse_args()


def collect_images(args):
    if args.img:
        images = [Path(args.img)]
    else:
        images = sorted(
            path
            for path in Path(args.img_root).iterdir()
            if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES
        )
    if not images:
        raise FileNotFoundError("no input images found")
    return images[: args.num_images] if args.num_images else images


def predict(model, image_paths, args):
    return model.predict(
        source=[str(path) for path in image_paths],
        classes=[0],
        conf=args.conf,
        iou=args.iou,
        imgsz=args.imgsz,
        batch=args.batch_size,
        device=args.device,
        half=not args.fp32,
        verbose=False,
        stream=False,
    )


def synchronize():
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def main():
    args = parse_args()
    image_paths = collect_images(args)
    model = YOLO(args.model)

    for _ in range(args.warmup):
        predict(model, image_paths, args)
    synchronize()

    start = time.perf_counter()
    results = None
    for _ in range(args.iterations):
        results = predict(model, image_paths, args)
    synchronize()
    elapsed = time.perf_counter() - start

    images = {}
    for image_path, result in zip(image_paths, results):
        boxes = []
        if result.boxes is not None:
            xyxy = result.boxes.xyxy.detach().cpu().tolist()
            scores = result.boxes.conf.detach().cpu().tolist()
            for coordinates, score in zip(xyxy, scores):
                boxes.append(
                    {
                        "bbox": [float(value) for value in coordinates]
                        + [float(score)]
                    }
                )
        images[str(image_path.resolve())] = boxes

    frame_count = len(image_paths) * args.iterations
    output = {
        "detector": "yolo11",
        "model": args.model,
        "device": args.device,
        "imgsz": args.imgsz,
        "batch_size": args.batch_size,
        "half": not args.fp32,
        "confidence_threshold": args.conf,
        "timing": {
            "iterations": args.iterations,
            "total_seconds": elapsed,
            "milliseconds_per_frame": elapsed * 1000.0 / frame_count,
            "fps": frame_count / elapsed,
        },
        "images": images,
    }
    output_path = Path(args.out_json)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(output, indent=2), encoding="utf-8")
    print(
        f"YOLO11 processed {len(image_paths)} image(s): "
        f"{output['timing']['milliseconds_per_frame']:.2f} ms/frame, "
        f"{output['timing']['fps']:.2f} FPS"
    )


if __name__ == "__main__":
    main()
