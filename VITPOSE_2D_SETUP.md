# ViTPose 2D Inference Setup

Activate the configured legacy OpenMMLab environment:

```bash
conda activate vitpose
```

Core versions are Python 3.8, PyTorch 1.10.0+cu113, torchvision
0.11.1+cu113, mmcv-full 1.5.0, mmdet 2.25.1, and this checkout's
mmpose 0.24.0.

## Model Sizes

All standard COCO checkpoints are installed in `ViTPose/checkpoints/`:

| Size | Pose config | Checkpoint | File size |
| --- | --- | --- | --- |
| Small | `ViTPose_small_coco_256x192.py` | `vitpose_small.pth` | 93 MB |
| Base | `ViTPose_base_coco_256x192.py` | `vitpose_base.pth` | 344 MB |
| Large | `ViTPose_large_coco_256x192.py` | `vitpose_large.pth` | 1.2 GB |
| Huge | `ViTPose_huge_coco_256x192.py` | `vitpose_huge.pth` | 2.4 GB |

The configs are under:

```text
ViTPose/configs/body/2d_kpt_sview_rgb_img/topdown_heatmap/coco/
```

Small is fastest. Large and Huge require more GPU memory and provide higher
COCO accuracy. Always use the config whose size matches the checkpoint.

Run automatic person detection and pose estimation:

```bash
conda run -n vitpose python ViTPose/tools/vitpose_2d_infer.py \
  --pose-config \
    ViTPose/configs/body/2d_kpt_sview_rgb_img/topdown_heatmap/coco/ViTPose_small_coco_256x192.py \
  --pose-checkpoint ViTPose/checkpoints/vitpose_small.pth \
  --det-config ViTPose/demo/mmdetection_cfg/faster_rcnn_r50_fpn_coco.py \
  --det-checkpoint \
    ViTPose/checkpoints/faster_rcnn_r50_fpn_1x_coco_20200130-047c8118.pth \
  --img path/to/image.jpg \
  --out-json output/keypoints.json \
  --out-csv output/keypoints.csv \
  --out-img-root output/visualizations \
  --bbox-thr 0.5 \
  --kpt-thr 0.3
```

For faster person detection, use YOLO11s from the newer `pose` environment
and ViTPose-Large from the legacy `vitpose` environment:

```bash
conda run -n vitpose python ViTPose/tools/vitpose_2d_infer.py \
  --pose-config \
    ViTPose/configs/body/2d_kpt_sview_rgb_img/topdown_heatmap/coco/ViTPose_large_coco_256x192.py \
  --pose-checkpoint ViTPose/checkpoints/vitpose_large.pth \
  --yolo11-model ViTPose/checkpoints/yolo11s.pt \
  --yolo11-env pose \
  --yolo11-batch-size 16 \
  --img-root path/to/images \
  --out-json output/keypoints.json \
  --out-csv output/keypoints.csv \
  --out-img-root output/visualizations \
  --bbox-thr 0.5 \
  --kpt-thr 0.3 \
  --no-flip-test
```

The command runs YOLO11 once over the input directory, then passes its
original-image person boxes to ViTPose. Remove `--no-flip-test` when the extra
test-time augmentation is worth the lower throughput. `yolo11n.pt` is also
installed and is slightly faster than `yolo11s.pt`.

Use `--img-root path/to/images` instead of `--img` to process a directory.
For a single person occupying most of an image, omit the detector arguments
and add `--full-image-bbox`.

The output contains original-image `x` and `y` coordinates, confidence
`score`, and `passed_threshold`. A 1280x720 input requires no config change:
each detected person is resized internally to 192x256, and keypoints are
transformed back to the original coordinate system.

See [VITPOSE_HUGE_BENCHMARK.md](VITPOSE_HUGE_BENCHMARK.md) for measured RTX
3090 ViTPose-Huge and Faster R-CNN throughput. See
[YOLO11_VITPOSE_LARGE_BENCHMARK.md](YOLO11_VITPOSE_LARGE_BENCHMARK.md) for
YOLO11 and ViTPose-Large batch results.
