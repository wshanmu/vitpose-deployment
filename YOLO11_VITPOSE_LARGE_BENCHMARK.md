# YOLO11 + ViTPose-Large RTX 3090 Benchmark

Measured on June 12, 2026.

## Test Conditions

- GPU: NVIDIA GeForce RTX 3090, 24 GB
- Inputs: 64 different 1280x720 images, one person per image
- Detector: Ultralytics YOLO11, FP16, 640-pixel inference size
- Pose model: ViTPose-Large, FP32, 256x192 person crops
- Timings: warmed up and CUDA-synchronized

## YOLO11 Person Detection

All 64 frames produced a person box at confidence 0.5.

| Model | Batch | Milliseconds/frame | FPS |
| --- | ---: | ---: | ---: |
| YOLO11n | 1 | 5.54 | 180.42 |
| YOLO11n | 8 | 5.57 | 179.53 |
| YOLO11n | 16 | 5.57 | 179.43 |
| YOLO11n | 32 | 5.56 | 179.89 |
| YOLO11s | 1 | 5.94 | 168.31 |
| YOLO11s | 8 | 5.95 | 168.10 |
| YOLO11s | 16 | 5.97 | 167.39 |
| YOLO11s | 32 | 5.92 | 168.96 |

Detector batching did not improve this file-based workload. YOLO11n was only
about 7% faster, so YOLO11s is the recommended default when detection quality
matters.

## ViTPose-Large

Pipeline time includes image loading, crop/affine preprocessing, pose forward,
and keypoint decoding. It excludes YOLO11.

| Batch | Flip test | Milliseconds/frame | FPS | Peak memory |
| ---: | :---: | ---: | ---: | ---: |
| 1 | On | 24.27 | 41.20 | 1.2 GB |
| 16 | On | 13.89 | 71.97 | 1.3 GB |
| 32 | On | 13.08 | 76.42 | 1.5 GB |
| 64 | On | 12.90 | 77.50 | 1.8 GB |
| 1 | Off | 17.39 | 57.51 | 1.2 GB |
| 16 | Off | 8.19 | 122.07 | 1.3 GB |
| 32 | Off | 7.79 | 128.41 | 1.4 GB |
| 64 | Off | 7.66 | 130.58 | 1.7 GB |

## Estimated End-to-End Throughput

These estimates add the measured YOLO11s batch-16 time of 5.97 ms/frame to
the ViTPose-Large pipeline time.

| Pose batch | Flip test on | Flip test off |
| ---: | ---: | ---: |
| 1 | 33.56 FPS | 42.80 FPS |
| 16 | 50.34 FPS | 70.60 FPS |
| 32 | 52.47 FPS | 72.66 FPS |
| 64 | 52.97 FPS | 73.35 FPS |

Use pose batch 16 for a good throughput/latency balance. Batch 32 or 64 is
appropriate for offline processing, but adds queueing latency for a small
throughput gain. Disable flip testing when speed matters.

The current `vitpose_2d_infer.py` command batches YOLO11 detection but invokes
ViTPose once per image. Its steady-state estimate therefore corresponds to
the pose batch-1 row, about 43 FPS with flip testing disabled. The larger pose
batch results measure the optimized cross-frame batching available in
`benchmark_vitpose_2d.py`.

## Reproduce

Generate YOLO11s boxes:

```bash
conda run -n pose python ViTPose/tools/yolo11_detect.py \
  --model ViTPose/checkpoints/yolo11s.pt \
  --img-root cam0_session5_frames \
  --num-images 64 \
  --out-json output/yolo11s_b16_bboxes.json \
  --device 0 \
  --imgsz 640 \
  --batch-size 16 \
  --conf 0.5 \
  --warmup 2 \
  --iterations 5
```

Benchmark ViTPose-Large with those boxes:

```bash
conda run -n vitpose python ViTPose/tools/benchmark_vitpose_2d.py \
  --img-root cam0_session5_frames \
  --bbox-json output/yolo11s_b16_bboxes.json \
  --pose-config \
    ViTPose/configs/body/2d_kpt_sview_rgb_img/topdown_heatmap/coco/ViTPose_large_coco_256x192.py \
  --pose-checkpoint ViTPose/checkpoints/vitpose_large.pth \
  --batch-sizes 1 2 4 8 16 32 64 \
  --num-images 64 \
  --warmup 5 \
  --iterations 20 \
  --flip-test both \
  --out-json output/yolo11s_vitpose_large_rtx3090_benchmark.json
```
