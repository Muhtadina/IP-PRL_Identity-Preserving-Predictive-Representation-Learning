# Application Limitations and Responsible Use

[Pipeline](PIPELINE.md) | [Results](RESULTS.md) | [Project overview](../../README.md)

## 1. Evaluation limitations

The MEVID application is an offline feasibility demonstration. The local collection lacks suitable person-level ground truth, so Rank-1, mAP, identity matching accuracy, detector precision and recall, and tracking metrics cannot be computed from this experiment. The separately reported CUHK03 and iLIDS-VID benchmark results must not be interpreted as raw-video application accuracy.

The pipeline does not implement persistent identity assignment, gallery matching, temporal association, cross-camera tracking or identity verification. A crop filename identifies an observation only, not a person.

## 2. Detection and sampling limitations

Only four short segments were evaluated, at approximately 5 FPS with YOLOv8n and a fixed confidence threshold of 0.35. Scene selection is not a representative random sample of MEVID. Occlusion, resolution, lighting, viewpoint and detector errors may affect which crops enter the encoder. The admin scene yielded zero detections and is therefore absent from representation analysis. This does not prove that the scene was empty.

Repeated detections of the same person may be present. Crop counts cannot be interpreted as unique pedestrian counts. Detector confidence cannot substitute for annotated detection accuracy.

## 3. Representation limitations

Effective rank, mean feature norm and mean feature standard deviation are aggregate diagnostics of raw identity features. They do not establish identity separability, appearance invariance, fairness or successful retrieval. Scene-specific sample sizes and repeated observations influence these statistics. The raw projection used here differs from the normalized representation used for retrieval in the main study.

The appearance branch in Model D does not guarantee complete separation of identity and appearance information. The application contains no controlled clothing-change evaluation or independent identity/appearance probes.

## 4. Computational limitations

Encoder throughput measures forward passes only, excluding decoding, detection, preprocessing, data loading and device transfer. It is hardware- and batch-dependent. The reported single-run timings are not a comprehensive latency benchmark or evidence of real-time deployment readiness.

## 5. Privacy, licensing and ethics

Pedestrian footage, crops and identity-related representations can contain sensitive personal information. Access to a dataset for research does not automatically grant permission to redistribute its images, videos or derived individual-level artifacts.

The detection notebook pixelates detected person regions in local demonstration videos, but missed detections and contextual details may remain identifiable. Pixelation is not a guarantee of anonymity. Raw crops are not anonymized by this operation. Keep footage, crops and individual-level records local and access-controlled unless explicit authorization permits sharing. Prefer aggregate statistics and plots for public documentation. The project's code license does not override third-party dataset terms.

This research prototype is not validated for surveillance decisions, individual identification or consequential automated decisions. Any further evaluation should use authorized data, appropriate oversight, and safeguards against false matches and misuse.

## 6. Future research

Potential extensions include larger authorized and annotated video benchmarks, controlled appearance-change experiments, independent representation probes, repeated timing measurements, end-to-end latency profiling, and evaluation of robustness across camera conditions. Any future identity association experiment would require separately validated ground truth, explicit uncertainty handling, privacy safeguards and assessment of false matches. These extensions are not implemented in the present demonstration.
