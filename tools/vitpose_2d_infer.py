#!/usr/bin/env python
"""Run ViTPose 2D human pose inference and export original-image keypoints."""

import argparse
import csv
import json
import subprocess
import tempfile
import warnings
from pathlib import Path

import cv2

from mmpose.apis import (
    inference_top_down_pose_model,
    init_pose_model,
    process_mmdet_results,
    vis_pose_result,
)
from mmpose.datasets import DatasetInfo

try:
    from mmdet.apis import inference_detector, init_detector

    HAS_MMDET = True
except (ImportError, ModuleNotFoundError):
    HAS_MMDET = False


COCO_KEYPOINTS = [
    "nose",
    "left_eye",
    "right_eye",
    "left_ear",
    "right_ear",
    "left_shoulder",
    "right_shoulder",
    "left_elbow",
    "right_elbow",
    "left_wrist",
    "right_wrist",
    "left_hip",
    "right_hip",
    "left_knee",
    "right_knee",
    "left_ankle",
    "right_ankle",
]

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Run ViTPose on one image or a directory and export x, y, and "
            "confidence score for every COCO keypoint."
        )
    )
    parser.add_argument("--pose-config", required=True, help="ViTPose config")
    parser.add_argument(
        "--pose-checkpoint", required=True, help="ViTPose checkpoint (.pth)"
    )
    input_group = parser.add_mutually_exclusive_group(required=True)
    input_group.add_argument("--img", help="Single input image")
    input_group.add_argument("--img-root", help="Directory of input images")
    parser.add_argument(
        "--det-config",
        help="MMDetection config; required unless --full-image-bbox is used",
    )
    parser.add_argument(
        "--det-checkpoint",
        help="MMDetection checkpoint; required unless --full-image-bbox is used",
    )
    parser.add_argument(
        "--bbox-json",
        help="Precomputed person boxes from tools/yolo11_detect.py",
    )
    parser.add_argument(
        "--yolo11-model",
        help="Run YOLO11 in --yolo11-env and use its person boxes",
    )
    parser.add_argument("--yolo11-env", default="pose")
    parser.add_argument("--yolo11-device", default="0")
    parser.add_argument("--yolo11-imgsz", type=int, default=640)
    parser.add_argument("--yolo11-batch-size", type=int, default=16)
    parser.add_argument(
        "--yolo11-fp32",
        action="store_true",
        help="Disable FP16 YOLO11 inference",
    )
    parser.add_argument(
        "--full-image-bbox",
        action="store_true",
        help="Treat the entire image as one person box and skip detection",
    )
    parser.add_argument(
        "--det-cat-id",
        type=int,
        default=1,
        help="Detector category id for person in COCO configs",
    )
    parser.add_argument(
        "--bbox-thr", type=float, default=0.5, help="Person detection threshold"
    )
    parser.add_argument(
        "--kpt-thr",
        type=float,
        default=0.3,
        help="Threshold used for passed_threshold and visualization",
    )
    parser.add_argument(
        "--device", default="cuda:0", help="Inference device, e.g. cuda:0 or cpu"
    )
    parser.add_argument("--out-json", help="Output JSON path")
    parser.add_argument("--out-csv", help="Output CSV path")
    parser.add_argument(
        "--out-img-root", help="Optional directory for skeleton visualizations"
    )
    parser.add_argument("--radius", type=int, default=4)
    parser.add_argument("--thickness", type=int, default=1)
    parser.add_argument(
        "--no-flip-test",
        action="store_true",
        help="Disable horizontal flip test-time augmentation for higher speed",
    )
    args = parser.parse_args()

    if not args.out_json and not args.out_csv and not args.out_img_root:
        parser.error(
            "provide at least one of --out-json, --out-csv, or --out-img-root"
        )
    detection_modes = sum(
        bool(value)
        for value in [args.full_image_bbox, args.bbox_json, args.yolo11_model]
    )
    if detection_modes > 1:
        parser.error(
            "use only one of --full-image-bbox, --bbox-json, or --yolo11-model"
        )
    if (
        detection_modes == 0
        and (not args.det_config or not args.det_checkpoint)
    ):
        parser.error(
            "--det-config and --det-checkpoint are required unless another "
            "bbox mode is used"
        )
    if detection_modes == 0 and not HAS_MMDET:
        parser.error("MMDetection is not installed")
    return args


def collect_images(args):
    if args.img:
        image_paths = [Path(args.img)]
    else:
        image_paths = sorted(
            path
            for path in Path(args.img_root).iterdir()
            if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES
        )

    if not image_paths:
        raise FileNotFoundError("no input images found")
    for image_path in image_paths:
        if not image_path.is_file():
            raise FileNotFoundError(f"input image not found: {image_path}")
    return image_paths


def get_dataset_info(pose_model):
    dataset = pose_model.cfg.data["test"]["type"]
    dataset_info = pose_model.cfg.data["test"].get("dataset_info")
    if dataset_info is None:
        warnings.warn("dataset_info is missing from the pose config")
        return dataset, None
    return dataset, DatasetInfo(dataset_info)


def read_image_size(image_path):
    image = cv2.imread(str(image_path))
    if image is None:
        raise ValueError(f"could not read image: {image_path}")
    height, width = image.shape[:2]
    return width, height


def run_yolo11(args):
    with tempfile.NamedTemporaryFile(
        prefix="vitpose_yolo11_", suffix=".json", delete=False
    ) as output_file:
        output_path = Path(output_file.name)

    helper_path = Path(__file__).with_name("yolo11_detect.py")
    command = [
        "conda",
        "run",
        "-n",
        args.yolo11_env,
        "python",
        str(helper_path),
        "--model",
        args.yolo11_model,
        "--out-json",
        str(output_path),
        "--device",
        args.yolo11_device,
        "--imgsz",
        str(args.yolo11_imgsz),
        "--batch-size",
        str(args.yolo11_batch_size),
        "--conf",
        str(args.bbox_thr),
    ]
    if args.img:
        command.extend(["--img", args.img])
    else:
        command.extend(["--img-root", args.img_root])
    if args.yolo11_fp32:
        command.append("--fp32")
    subprocess.run(command, check=True)
    return output_path


def load_bbox_json(path):
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    images = data.get("images")
    if not isinstance(images, dict):
        raise ValueError("bbox JSON must contain an 'images' object")
    return images


def serialize_result(image_path, width, height, pose_results, keypoint_threshold):
    people = []
    for person_id, pose in enumerate(pose_results):
        keypoints = []
        for keypoint_id, values in enumerate(pose["keypoints"]):
            x, y, score = map(float, values[:3])
            keypoints.append(
                {
                    "id": keypoint_id,
                    "name": (
                        COCO_KEYPOINTS[keypoint_id]
                        if keypoint_id < len(COCO_KEYPOINTS)
                        else str(keypoint_id)
                    ),
                    "x": x,
                    "y": y,
                    "score": score,
                    "passed_threshold": score >= keypoint_threshold,
                }
            )

        people.append(
            {
                "person_id": person_id,
                "bbox": [float(value) for value in pose.get("bbox", [])],
                "keypoints": keypoints,
            }
        )

    return {
        "image": str(image_path),
        "width": width,
        "height": height,
        "keypoint_threshold": keypoint_threshold,
        "people": people,
    }


def write_json(output_path, records):
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(records, indent=2), encoding="utf-8")


def write_csv(output_path, records):
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", newline="", encoding="utf-8") as output_file:
        writer = csv.DictWriter(
            output_file,
            fieldnames=[
                "image",
                "width",
                "height",
                "person_id",
                "bbox",
                "keypoint_id",
                "keypoint_name",
                "x",
                "y",
                "score",
                "keypoint_threshold",
                "passed_threshold",
            ],
        )
        writer.writeheader()
        for record in records:
            for person in record["people"]:
                bbox = " ".join(f"{value:.3f}" for value in person["bbox"])
                for keypoint in person["keypoints"]:
                    writer.writerow(
                        {
                            "image": record["image"],
                            "width": record["width"],
                            "height": record["height"],
                            "person_id": person["person_id"],
                            "bbox": bbox,
                            "keypoint_id": keypoint["id"],
                            "keypoint_name": keypoint["name"],
                            "x": f"{keypoint['x']:.3f}",
                            "y": f"{keypoint['y']:.3f}",
                            "score": f"{keypoint['score']:.6f}",
                            "keypoint_threshold": record["keypoint_threshold"],
                            "passed_threshold": keypoint["passed_threshold"],
                        }
                    )


def main():
    args = parse_args()
    image_paths = collect_images(args)

    bbox_json_path = Path(args.bbox_json) if args.bbox_json else None
    temporary_bbox_json = None
    if args.yolo11_model:
        temporary_bbox_json = run_yolo11(args)
        bbox_json_path = temporary_bbox_json
    bbox_index = load_bbox_json(bbox_json_path) if bbox_json_path else None

    detector = None
    if not args.full_image_bbox and bbox_index is None:
        detector = init_detector(
            args.det_config, args.det_checkpoint, device=args.device.lower()
        )

    pose_model = init_pose_model(
        args.pose_config, args.pose_checkpoint, device=args.device.lower()
    )
    if args.no_flip_test:
        pose_model.test_cfg["flip_test"] = False
    dataset, dataset_info = get_dataset_info(pose_model)

    records = []
    for image_path in image_paths:
        width, height = read_image_size(image_path)
        if args.full_image_bbox:
            person_results = [{"bbox": [0, 0, width, height]}]
            bbox_threshold = None
            bbox_format = "xywh"
        elif bbox_index is not None:
            person_results = bbox_index.get(str(image_path.resolve()), [])
            bbox_threshold = args.bbox_thr
            bbox_format = "xyxy"
        else:
            detection_results = inference_detector(detector, str(image_path))
            person_results = process_mmdet_results(
                detection_results, args.det_cat_id
            )
            bbox_threshold = args.bbox_thr
            bbox_format = "xyxy"

        pose_results, _ = inference_top_down_pose_model(
            pose_model,
            str(image_path),
            person_results,
            bbox_thr=bbox_threshold,
            format=bbox_format,
            dataset=dataset,
            dataset_info=dataset_info,
            return_heatmap=False,
            outputs=None,
        )
        records.append(
            serialize_result(
                image_path, width, height, pose_results, args.kpt_thr
            )
        )

        if args.out_img_root:
            output_dir = Path(args.out_img_root)
            output_dir.mkdir(parents=True, exist_ok=True)
            output_file = (
                output_dir / f"{image_path.stem}_vitpose{image_path.suffix}"
            )
            vis_pose_result(
                pose_model,
                str(image_path),
                pose_results,
                dataset=dataset,
                dataset_info=dataset_info,
                kpt_score_thr=args.kpt_thr,
                radius=args.radius,
                thickness=args.thickness,
                show=False,
                out_file=str(output_file),
            )

    if args.out_json:
        write_json(args.out_json, records)
    if args.out_csv:
        write_csv(args.out_csv, records)
    if temporary_bbox_json is not None:
        temporary_bbox_json.unlink(missing_ok=True)

    print(f"processed {len(records)} image(s)")


if __name__ == "__main__":
    main()
