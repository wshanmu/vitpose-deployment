# ViTPose-Huge RTX 3090 Benchmark

Measured on June 12, 2026.

## Test Conditions

- GPU: NVIDIA GeForce RTX 3090, 24 GB
- Input images: 1280x720
- Pose model: ViTPose-Huge, FP32, 256x192 person crops
- Detector: Faster R-CNN R50-FPN
- Workload: one detected person per frame
- Timings: warmed up and CUDA-synchronized
- Pose batches contain different source frames

## Pose-Only Results

Pipeline timing includes image loading, crop/affine preprocessing, model
forward, and keypoint decoding. It excludes person detection.

| Batch | Flip test | Milliseconds/frame | FPS | Peak memory |
| ---: | :---: | ---: | ---: | ---: |
| 1 | On | 32.47 | 30.80 | 2.5 GB |
| 4 | On | 26.28 | 38.05 | 2.5 GB |
| 8 | On | 24.68 | 40.52 | 2.5 GB |
| 16 | On | 22.42 | 44.61 | 2.6 GB |
| 32 | On | 21.84 | 45.79 | 2.8 GB |
| 64 | On | 21.78 | 45.92 | 3.2 GB |
| 1 | Off | 20.20 | 49.51 | 2.5 GB |
| 4 | Off | 14.30 | 69.93 | 2.5 GB |
| 8 | Off | 13.58 | 73.66 | 2.5 GB |
| 16 | Off | 12.29 | 81.38 | 2.6 GB |
| 32 | Off | 12.10 | 82.66 | 2.8 GB |
| 64 | Off | 11.99 | 83.41 | 3.1 GB |

Batch 32 is the practical pose saturation point. Batch 64 provides almost no
additional throughput.

## Detector Results

| Batch | Milliseconds/frame | FPS | Peak memory |
| ---: | ---: | ---: | ---: |
| 1 | 41.26 | 24.24 | 0.5 GB |
| 2 | 37.49 | 26.68 | 0.8 GB |
| 4 | 37.18 | 26.89 | 1.5 GB |
| 8 | 36.26 | 27.58 | 2.8 GB |
| 16 | 35.64 | 28.06 | 5.5 GB |
| 32 | 35.85 | 27.89 | 17.7 GB |
| 64 | OOM | OOM | OOM |

Detector batching saturates at batch 16. Faster R-CNN remains the end-to-end
bottleneck.

## Estimated End-to-End Throughput

These values add the measured detector and pose pipeline time at each matching
batch size. They estimate a serialized detector-then-pose implementation.

| Batch | Flip test on | Flip test off |
| ---: | ---: | ---: |
| 1 | 13.56 FPS | 16.27 FPS |
| 4 | 15.76 FPS | 19.42 FPS |
| 8 | 16.41 FPS | 20.07 FPS |
| 16 | 17.22 FPS | 20.86 FPS |

## Recommendation

- Use pose batch 16 or 32.
- Disable flip testing for throughput-sensitive processing. It nearly doubles
  pose throughput, with a possible accuracy tradeoff.
- Use detector batch 8 or 16. Batch 32 consumes much more memory without
  improving throughput.
- For video, detect periodically and track the person boxes between detector
  frames. ViTPose-Huge itself is capable of approximately 83 FPS without flip
  testing, but per-frame Faster R-CNN limits the complete pipeline to about
  21 FPS.
- A faster person detector will improve the complete pipeline more than larger
  ViTPose batches.

## Reproduce

```bash
conda run -n vitpose python ViTPose/tools/benchmark_vitpose_2d.py \
  --img-root cam0_session5_frames \
  --pose-config \
    ViTPose/configs/body/2d_kpt_sview_rgb_img/topdown_heatmap/coco/ViTPose_huge_coco_256x192.py \
  --pose-checkpoint ViTPose/checkpoints/vitpose_huge.pth \
  --det-config ViTPose/demo/mmdetection_cfg/faster_rcnn_r50_fpn_coco.py \
  --det-checkpoint \
    ViTPose/checkpoints/faster_rcnn_r50_fpn_1x_coco_20200130-047c8118.pth \
  --batch-sizes 1 2 4 8 16 32 64 \
  --det-batch-sizes 1 2 4 8 16 32 64 \
  --num-images 64 \
  --warmup 5 \
  --iterations 20 \
  --flip-test both \
  --out-json output/vitpose_huge_benchmark.json
```
