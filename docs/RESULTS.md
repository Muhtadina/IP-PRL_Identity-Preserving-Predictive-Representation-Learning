# MEVID Offline Application Results

[Pipeline](PIPELINE.md) | [Limitations](LIMITATIONS.md) | [Project overview](../../README.md)

## Experimental scope

Four 30-second segments were sampled at 5 FPS, yielding 600 frames and 469 valid person detections. Each of the four trained encoders processed the same 469 crops, for 1,876 crop-model evaluations. Detections are observations, not unique people. No person-level ground truth was available in the local video collection.

## Detection summary

| Scene | Frames | Detections | Detections/frame | Mean confidence |
|---|---:|---:|---:|---:|
| School | 150 | 312 | 2.080 | 75.86% |
| Hospital | 150 | 112 | 0.747 | 55.11% |
| Bus | 150 | 45 | 0.300 | 77.92% |
| Admin | 150 | 0 | 0.000 | N/A |
| Total | 600 | 469 | 0.782 | — |

![Detections per sampled frame](../../results/video_application/repository_assets/detections.png)

School produced the most detected crops. The admin segment produced none at the selected detector settings; this does not establish that no people were present. Confidence is a detector score, not measured accuracy. The combined clip-processing wall time was approximately 34.05 seconds, including operations beyond detector inference.

## Representation behavior

### Effective rank

| Scene | A | B | C | D |
|---|---:|---:|---:|---:|
| Bus | 11.40 | 11.48 | 10.87 | 10.44 |
| Hospital | 29.58 | 29.19 | 27.64 | 28.47 |
| School | 11.37 | 11.83 | 11.22 | 13.10 |

![Effective rank](../../results/video_application/repository_assets/effective_rank.png)

Model D has the highest effective rank in the school segment, A in the hospital segment and B in the bus segment. Effective rank describes the distribution of feature variation across directions; it does not measure identity discrimination. Scene sample sizes differ, limiting cross-scene comparisons.

### Mean feature standard deviation

| Scene | A | B | C | D |
|---|---:|---:|---:|---:|
| Bus | 1.3475 | 1.3532 | 1.2254 | 1.2372 |
| Hospital | 1.1616 | 1.0604 | 1.0544 | 1.0207 |
| School | 1.2256 | 1.2024 | 1.0602 | 1.0432 |

![Mean feature standard deviation](../../results/video_application/repository_assets/mean_std.png)

Models C and D have lower mean feature standard deviations than A in all three nonempty scenes. This is descriptive evidence of different feature distributions, not proof of improved generalization or clothing invariance.

## Encoder performance

| Model | Crops | Total forward time (s) | Crops/s |
|---|---:|---:|---:|
| A | 469 | 1.0122 | 463.35 |
| B | 469 | 0.9522 | 492.56 |
| C | 469 | 0.9379 | 500.06 |
| D | 469 | 0.9392 | 499.36 |

![Encoder throughput by scene](../../results/video_application/repository_assets/crops_per_second.png)

Overall throughput is calculated as total crops divided by the sum of scene-level forward times, rather than an unweighted average of scene rates. The timing excludes video decoding, detection, crop preparation, data loading and device transfer. These single-run measurements do not establish statistically reliable speed differences or real-time end-to-end performance.

## Interpretation

The experiment demonstrates that all four checkpoints can process detector-generated pedestrian crops from local MEVID footage and produce finite feature representations. The observed differences in effective rank and feature dispersion motivate further investigation. They do not establish a superior video ReID model, since no identity matching or ground-truth scoring was performed.

## Source artifacts

- [Clip summary](../../results/video_application/repository_assets/clip_summary.csv)
- [Detection summary](../../results/video_application/repository_assets/detection_summary.csv)
- [Representation summary](../../results/video_application/repository_assets/representation_summary.csv)
- [Original asset documentation](../../results/video_application/repository_assets/README.md)

All reported values are derived from the exported application CSVs; displayed values are rounded.
