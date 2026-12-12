# MEVID Offline Application Pipeline

[Results](RESULTS.md) | [Limitations](LIMITATIONS.md) | [Project overview](../../README.md)

## Overview

This post-training demonstration applies the four IP-PRL research variants to pedestrian crops extracted from raw MEVID video. It evaluates aggregate representation behavior and encoder throughput, not identity retrieval or tracking. The original research paper describes raw-video deployment as proposed; this subsequent offline demonstration implements detection and feature analysis only.

```mermaid
flowchart TD
    A[Local MEVID AVI files] --> B[Four 30-second segments]
    B --> C[Frame sampling at approximately 5 FPS]
    C --> D[YOLOv8n person detection]
    D --> E[Local person crops]
    D --> F[Detection and frame summaries]
    E --> G[Original evaluation transform]
    G --> H[Models A, B, C and D]
    H --> I[Raw 512-dimensional identity features]
    I --> J[Aggregate representation statistics]
    F --> K[Repository assets]
    J --> K
```

## 1. Detection and sampling

Notebook: [Video_01_Detection.ipynb](../../notebooks/Video_01_Detection.ipynb)

The notebook selects the first matching AVI file in sorted order for each of four scenes: school, hospital, admin and bus. It starts 30 seconds into each source video and processes the next 30 seconds. Sampling uses a stride of `max(1, round(source_fps / 5))`.

| Setting | Value |
|---|---|
| Detector | YOLOv8n (`yolov8n.pt`) |
| Class | Person (COCO class 0) |
| Confidence threshold | 0.35 |
| Detector image size | 640 |
| Target sampling rate | 5 FPS |
| Device | CUDA if available, otherwise CPU |

Bounding boxes are clipped to frame boundaries and invalid crops are discarded. Valid crops are saved locally. The annotated demonstration pixelates detected person regions using a 4 × 4 intermediate image; missed detections may remain visible. No identity labels are assigned.

Local outputs include `local_crops/`, `local_detections.csv`, `frames.csv`, `clips.csv` and scene-specific demonstration videos. These are not required for public documentation and should remain local unless redistribution is authorized.

## 2. Representation extraction

Notebook: [Video_02_IP_PRL_Demo.ipynb](../../notebooks/Video_02_IP_PRL_Demo.ipynb)

| Model | Training variant | Checkpoint |
|---|---|---|
| A | ResNet-50 supervised baseline | `results/model_A/best.pt` |
| B | Baseline + same-identity prediction | `results/model_B/best.pt` |
| C | B + SIGReg | `results/model_C/best.pt` |
| D | Full IP-PRL with identity–appearance branches | `results/model_D/best.pt` |

Each model is reconstructed with 4,774 training classes, loaded from its best development checkpoint and switched to evaluation mode. The same detected crops are converted to RGB and processed using `transform(False)` from the shared engine. The input shape is 3 × 256 × 128, with batch size 32 and zero data-loader workers.

The notebook performs a warm-up forward pass for each model/scene combination, uses inference mode and collects the raw identity projection `m(x)['z']`. These 512-dimensional features are distinct from the L2-normalized vectors used for retrieval in the research evaluation. No individual embeddings are exported by this notebook.

## 3. Aggregate analysis

Notebook: [Video_03_Application_Analysis.ipynb](../../notebooks/Video_03_Application_Analysis.ipynb)

For each model and nonempty scene, the pipeline computes mean feature norm, mean per-dimension standard deviation, effective rank and encoder forward throughput. Effective rank is the exponential of the entropy of normalized squared singular values of the centered feature matrix. CUDA synchronization brackets timed forward passes; decoding, preprocessing and transfer to the device are excluded from encoder timing.

The final notebook exports summary CSVs and figures in PNG, PDF and SVG formats to [repository_assets](../../results/video_application/repository_assets/).

## 4. Reproduction

Install the project dependencies, obtain authorized MEVID footage, place AVI files under `datasets/AVI_SET/MEVID/`, and ensure all four best checkpoints and YOLOv8n weights are accessible. If using Git LFS, retrieve the actual checkpoint objects. Update the `ROOT` variable in all three notebooks to your local project directory, then run notebooks 01, 02 and 03 in that order. The supplied notebooks use a Windows-specific root path by default.

Keep generated footage and crops private unless authorized. Share aggregate outputs instead.
