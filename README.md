# IP-PRL: Identity-Preserving Predictive Representation Learning for Cross-Domain Person Re-Identification under Appearance Variations

![Python](https://img.shields.io/badge/Python-3.11-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-Deep%20Learning-EE4C2C)
![Computer Vision](https://img.shields.io/badge/Domain-Computer%20Vision-blue)
![Research](https://img.shields.io/badge/Project-Academic%20Research-black)
![CUDA](https://img.shields.io/badge/CUDA-Enabled-76B900)
![Status](https://img.shields.io/badge/Experiments-Completed-brightgreen)

> [!NOTE] 
> Investigating identity-preserving predictive learning, distribution regularization, and identity–appearance separation for cross-domain person re-identification.


<h2>Table of Contents</h2>

<table>
  <tr>
    <td valign="top">
      <strong>Research Overview</strong> 
      <ul>
        <li><a href="#contributors">Contributors</a></li>
        <li><a href="#overview">Overview</a></li>
        <li><a href="#research-motivation">Research Motivation</a></li>
        <li><a href="#research-objectives">Research Objectives</a></li>
        <li><a href="#key-contributions">Key Contributions</a></li>
        <li><a href="#datasets">Datasets</a></li>
        <li><a href="#research-pipeline">Research Pipeline</a></li>
        <li><a href="#proposed-architecture">Proposed Architecture</a></li>
      </ul>
    </td>
    <td valign="top">
      <strong>Technical Framework</strong>
      <ul>
        <li><a href="#methodology">Methodology</a></li>
        <li><a href="#mathematical-formulation">Mathematical Formulation</a></li>
        <li><a href="#ablation-study">Ablation Study</a></li>
        <li><a href="#experimental-configuration">Experimental Configuration</a></li>
        <li><a href="#experimental-results">Experimental Results</a></li>
        <li><a href="#representation-analysis">Representation Analysis</a></li>
        <li><a href="#video-application">Video Application</a></li>
        <li><a href="#technology-stack">Technology Stack</a></li>
      </ul>
    </td>
    <td valign="top">
      <strong>Documentation &amp; Resources</strong>
      <ul>
        <li><a href="#repository-structure">Repository Structure</a></li>
        <li><a href="#installation">Installation</a></li>
        <li><a href="#execution-guide">Execution Guide</a></li>
        <li><a href="#research-paper">Research Paper</a></li>
        <li><a href="#limitations">Limitations</a></li>
        <li><a href="#future-work">Future Work</a></li>
        <li><a href="#citation">Citation</a></li>
        <li><a href="#acknowledgments">Acknowledgments</a></li>
      </ul>
    </td>
  </tr>
</table>



## Contributors

| Contributor | Institutional Email |
|---|---|
| Muhtadina Serniabat Tasin | muhtadina.tasin@northsouth.edu |
| Saimoon Abedin | saimoon.abedin@northsouth.edu |
| Tashfiq Mahmud | tashfiq.niloy@northsouth.edu |

### Academic Information

| Information | Details |
|---|---|
| University | North South University |
| Department | Electrical and Computer Engineering |
| Course | CSE465 — Pattern Recognition |
| Section | 03 |
| Semester | Fall 2026 |
| Supervisor | Dr. Nabeel Mohammed (Nbm) |

**Supervisor:** [Dr. Nabeel Mohammed — Faculty Profile](https://ece.northsouth.edu/people/dr-nabeel-mohammed/)

---

## Overview

Person re-identification (ReID) is a computer vision task concerned with retrieving images or video representations of the same individual across different camera observations.

Conventional person re-identification systems often rely heavily on appearance-related information, including clothing, color, texture, illumination, and background context. Although these characteristics can be discriminative within a particular dataset, their reliability may decrease when the model encounters previously unseen environments.

This research investigates an Identity-Preserving Predictive Representation Learning (IP-PRL) framework that combines supervised identity learning with predictive representation learning, distribution regularization, and identity–appearance separation.

The framework is inspired by Joint-Embedding Predictive Architectures (JEPA) and SIGReg regularization. Rather than directly reproducing an existing self-supervised JEPA architecture, this project adapts predictive learning to supervised person re-identification using same-identity image pairs.

Four progressively extended model configurations are implemented and evaluated under a common experimental protocol.

The models are trained using multiple source datasets and evaluated on previously unseen target datasets without target-domain fine-tuning.

---

## Research Motivation

Person re-identification remains challenging due to:

- Camera viewpoint variations.
- Changes in illumination.
- Clothing and appearance variations.
- Background interference.
- Partial occlusion.
- Differences in image resolution.
- Cross-dataset distribution shifts.
- Limited generalization to unseen environments.

A representation that performs well on its training domain may not necessarily maintain its discriminative properties in a different domain.

This project investigates whether predictive learning and representation regularization can improve the generalization properties of a conventional supervised ReID architecture.



## Research Objectives
<ol>
<li>Establish a supervised ResNet-50 person re-identification baseline.</li>
<li>Investigate same-identity predictive representation learning.</li>
<li>Analyze the influence of SIGReg-inspired distribution regularization.</li>
<li>Investigate explicit identity–appearance representation separation.</li>
<li>Evaluate cross-domain generalization without target-domain fine-tuning.</li>
<li>Compare representation quality, model complexity, and computational performance.</li>
<li>Demonstrate feature extraction on person detections from benchmark video footage.</li>
</ol>


## Key Contributions

- A unified multi-source training framework incorporating four person re-identification datasets.
- A supervised JEPA-inspired predictive objective using same-identity image pairs.
- A SIGReg-inspired regularization mechanism for encouraging Gaussian projection statistics.
- A dual-branch identity and appearance representation architecture.
- A controlled four-model ablation study using a shared initialization and matched optimization budgets.
- Cross-domain evaluation on CUHK03 and iLIDS-VID.
- Quantitative analysis of embedding geometry, effective rank, cosine similarity, and distribution discrepancy.
- A qualitative MEVID video application using pretrained person detection and trained ReID encoders.
- An inference architecture that maintains the same parameter footprint across all four experimental models.



## Datasets

Seven datasets are incorporated into the overall research workflow.

They are divided into three categories:

1. Multi-source training datasets.
2. Held-out cross-domain evaluation datasets.
3. Qualitative video application dataset.

### Training Datasets

| Dataset | Training Images | Training Identities | Cameras |
|---|---:|---:|---:|
| Market-1501 | 11,601 | 676 | 6 |
| DukeMTMC-ReID | 14,935 | 632 | 8 |
| PRCC | 16,109 | 135 | 3 |
| RSTP-ReID | 16,614 | 3,331 | 15 |
| **Total** | **59,259** | **4,774** | — |

Only RGB image information is used for model training.

Text captions from RSTP-ReID and other additional modalities are not used as model inputs.

### Development Dataset

An identity-disjoint development split is constructed from the four source datasets.

| Dataset | Development Images | Development Identities |
|---|---:|---:|
| Market-1501 | 1,335 | 75 |
| DukeMTMC-ReID | 1,587 | 70 |
| PRCC | 1,786 | 15 |
| RSTP-ReID | 1,844 | 370 |
| **Total** | **6,552** | **530** |

The development dataset is used for checkpoint selection and representation analysis.

### Multi-Source Data Summary

| Partition | Images | Identities |
|---|---:|---:|
| Training | 59,259 | 4,774 |
| Development | 6,552 | 530 |
| **Total** | **65,811** | **5,304** |

Dataset-specific identity labels are converted into globally unique identity labels.

Duplicate-boundary samples are excluded during preprocessing to reduce potential data leakage.

### Held-Out Evaluation Datasets

| Dataset | Modality | Evaluation Protocol |
|---|---|---|
| CUHK03 Detected | Image | Query-gallery retrieval |
| CUHK03 Labeled | Image | Query-gallery retrieval |
| iLIDS-VID | Video | Tracklet retrieval across 10 trials |

These datasets are excluded from model training and checkpoint selection.

No target-domain fine-tuning is performed.

### Video Application Dataset

| Dataset | Description |
|---|---|
| MEVID | Multi-view Extended Videos with Identities |
| Local video collection | 100 video clips |
| Application scenes | School, hospital, administrative building, and bus |
| Application type | Qualitative benchmark demonstration |

The local MEVID video collection does not contain the person-level annotations required for quantitative identity retrieval evaluation.

Therefore, the application is limited to detection, feature extraction, aggregate representation analysis, and computational profiling.



## Research Pipeline

The complete research workflow consists of data preparation, model training, representation analysis, cross-domain evaluation, and video application.

```mermaid
flowchart TD
    A[Multi-Source Datasets] --> B[Data Auditing and Preprocessing]
    B --> C[Identity-Disjoint Training Split]
    B --> D[Development Split]

    C --> E[Shared Supervised Warmup]

    E --> F[Model A: Baseline]
    E --> G[Model B: Predictive Learning]
    E --> H[Model C: Predictive Learning + SIGReg]
    E --> I[Model D: Full IP-PRL]

    F --> J[Checkpoint Selection]
    G --> J
    H --> J
    I --> J
    D --> J

    J --> K[Representation Analysis]
    J --> L[CUHK03 Evaluation]
    J --> M[iLIDS-VID Evaluation]
    J --> N[MEVID Application]

    K --> O[Comparative Analysis]
    L --> O
    M --> O
    N --> O

    O --> P[Research Paper and Repository Assets]
```

Editable architecture and pipeline diagrams are maintained in Draw.io format.

---

## Proposed Architecture

IP-PRL uses an ImageNet-pretrained ResNet-50 backbone as a shared visual feature extractor.

The backbone produces a 2048-dimensional feature representation, which is subsequently projected into identity and appearance representation spaces.

```mermaid
flowchart TD
    A[RGB Input: 256 x 128] --> B[ResNet-50 Backbone]
    B --> C[Global Average Pooling: 2048]

    C --> D[Identity Branch: 512]
    C --> E[Appearance Branch: 128]

    D --> F[Identity Classification]
    D --> G[Batch-Hard Triplet Learning]
    D --> H[Predictive Learning]
    D --> I[SIGReg Regularization]

    D --> J[Identity-Appearance Separation]
    E --> J

    E --> K[Appearance Classification]
    E --> L[Variance Regularization]

    F --> M[Combined Training Objective]
    G --> M
    H --> M
    I --> M
    J --> M
    K --> M
    L --> M

    D --> N[L2-Normalized Identity Embedding]
    N --> O[Retrieval Evaluation]
```

### Architecture Components

| Component | Description |
|---|---|
| Backbone | ImageNet-pretrained ResNet-50 |
| Backbone representation | 2048 dimensions |
| Identity representation | 512 dimensions |
| Appearance representation | 128 dimensions |
| Predictor | 512 → 512 → 512 |
| Identity classifier | 4,774 training identities |
| Appearance classifier | Two PRCC camera-condition proxy classes |
| Retrieval representation | L2-normalized identity embedding |

The predictive and appearance-specific training components are not required for identity embedding extraction during inference.

---

## Methodology

### 1. Data Preprocessing

The preprocessing stage includes:

- Dataset directory inspection.
- Image metadata extraction.
- Missing-file verification.
- Dataset-specific identity mapping.
- Camera-label standardization.
- Globally unique identity assignment.
- Duplicate-boundary auditing.
- Identity-disjoint development splitting.
- Image resizing and normalization.

### 2. Balanced Identity Sampling

A P × K sampling strategy is employed during training.

- P = 16 identities.
- K = 2 images per identity.
- Batch size = 32 images.

Two complementary sampling strategies are alternated.

#### Mixed-Source Sampling

Each batch incorporates identities from multiple source datasets.

| Dataset | Identities | Images |
|---|---:|---:|
| Market-1501 | 4 | 8 |
| DukeMTMC-ReID | 4 | 8 |
| PRCC | 4 | 8 |
| RSTP-ReID | 4 | 8 |
| **Total** | **16** | **32** |

#### Within-Source Sampling

A single dataset contributes all 16 identities and 32 images in a batch.

The selected source dataset is rotated during training.

Cross-camera positive samples are preferred whenever available.

### 3. Shared Supervised Warmup

A common supervised warmup checkpoint is trained for 1,500 optimization steps.

All four experimental models are initialized independently from this checkpoint.

Each model subsequently receives 3,100 additional optimization steps.

This design reduces differences arising from initialization and unequal optimization budgets.

### 4. Predictive Representation Learning

The predictive objective uses images belonging to the same identity.

One identity embedding is passed through a prediction network, while another same-identity embedding acts as a stop-gradient prediction target.

The objective encourages consistency between identity representations under different observations.

This mechanism is JEPA-inspired rather than an exact reproduction of I-JEPA or V-JEPA.

### 5. Distribution Regularization

SIGReg-inspired regularization compares empirical characteristic functions of randomly projected embeddings against a standard Gaussian target.

The objective investigates whether encouraging more regular embedding distributions can improve representation properties and generalization.

### 6. Identity–Appearance Separation

The full IP-PRL architecture introduces a separate appearance representation branch.

The separation objective discourages correlation between identity and appearance representations.

An auxiliary appearance classifier uses PRCC camera-condition groups as a proxy supervision signal.

A variance regularizer discourages appearance-feature collapse.

The PRCC proxy is not equivalent to direct clothing annotation and may also encode camera-related information.

---

## Mathematical Formulation

Let an input image be denoted by $x$.

The shared encoder produces a feature representation:

$$ h = f_{\theta}(x) $$

The identity and appearance branches are represented by:

$$
z = g_{\phi}(h)
$$

$$
a = g_{\psi}(h)
$$

The normalized identity embedding is:

$$
\hat{z} = \frac{z}{\|z\|_2}
$$

### Identity Classification Loss

Cross-entropy loss encourages discrimination between training identities.

$$
\mathcal{L}_{id}=
-\frac{1}{B}
\sum_{i=1}^{B}
\log p(y_i \mid x_i)
$$

### Batch-Hard Triplet Loss

The triplet objective encourages smaller distances between same-identity embeddings and larger distances between different-identity embeddings.

$$
\mathcal{L}_{tri}=
\frac{1}{B}
\sum_{i=1}^{B}
\max(0,d_i^{+}-d_i^{-}+m)
$$

where $m=0.3$.

### Predictive Representation Loss

For same-identity image pairs, the predictive objective is:

$$
\mathcal{L}_{\mathrm{pred}} =
\frac{1}{B}\sum_{i=1}^{B}
\left\|\hat{p}_i-\mathrm{sg}(\hat{z}_i^{+})\right\|_2^2
$$

where $\mathrm{sg}$ denotes the stop-gradient operation.

### SIGReg-Inspired Loss

Random projections of the identity embeddings are compared with the characteristic function of a standard Gaussian distribution.

$$
\varphi_{\mathcal{N}}(t)=
e^{-t^2/2}
$$

The regularization objective is based on the discrepancy:

$$\mathcal{L}_{sig}\propto\sum_{j=1}^{J}\int\left|\hat{\varphi}_j(t)-
e^{-t^2/2}
\right|^2
w(t)\,dt
$$

The implementation uses 128 random projection directions and 17 numerical integration points.

### Identity–Appearance Separation Loss

The separation objective penalizes cross-correlation between identity and appearance representations.

$$
\mathcal{L}_{\mathrm{orth}} \propto
\left\|\mathrm{Corr}(Z,A)\right\|_F^2
$$

### Appearance Classification Loss

An auxiliary cross-entropy objective is applied to eligible PRCC samples using the camera-condition proxy labels.

$$
\mathcal{L}_{\mathrm{app}} =
\mathrm{CE}(\hat{y}_{\mathrm{app}},y_{\mathrm{app}})
$$

### Appearance Variance Loss

The variance objective penalizes appearance dimensions whose standard deviations fall below a predefined threshold.

$$ \mathcal{L}_{var} =
\frac{1}{d_a}
\sum_{j=1}^{d_a}
\max(0,\gamma-\sigma_j)
$$

where $\gamma=0.5$.

### Combined Objective

The full IP-PRL training objective is:

$$ \mathcal{L}_{total} = \mathcal{L}_{id} + \mathcal{L}_{tri} + 0.5\mathcal{L}_{pred} + 0.1\mathcal{L}_{sig} + 0.1\mathcal{L}_{orth} + 0.2\mathcal{L}_{app} + 0.1\mathcal{L}_{var} $$

The equations above summarize the conceptual objectives. Implementation-specific normalization and numerical details are provided in the source code and research paper.

---

## Ablation Study

Four model configurations are evaluated to investigate the contribution of each progressively introduced component.

| Component | Model A | Model B | Model C | Model D |
|---|:---:|:---:|:---:|:---:|
| ResNet-50 Backbone | ✓ | ✓ | ✓ | ✓ |
| Identity Classification | ✓ | ✓ | ✓ | ✓ |
| Batch-Hard Triplet Loss | ✓ | ✓ | ✓ | ✓ |
| Predictive Learning | — | ✓ | ✓ | ✓ |
| SIGReg Regularization | — | — | ✓ | ✓ |
| Appearance Branch | — | — | — | ✓ |
| Identity–Appearance Separation | — | — | — | ✓ |
| Appearance Classification | — | — | — | ✓ |
| Appearance Variance Regularization | — | — | — | ✓ |

### Model A — Supervised Baseline

Conventional supervised identity classification and metric learning.

### Model B — Predictive Representation Learning

Extends Model A with same-identity predictive learning.

### Model C — Predictive Learning + SIGReg

Extends Model B with distribution regularization.

### Model D — Full IP-PRL

Extends Model C with identity–appearance separation, appearance supervision, and variance regularization.

All models are initialized independently from the same supervised warmup checkpoint.

---

## Experimental Configuration

| Parameter | Configuration |
|---|---|
| Backbone | ResNet-50 |
| Initialization | ImageNet pretrained |
| Input image size | 256 × 128 |
| Identity embedding dimension | 512 |
| Appearance embedding dimension | 128 |
| Batch size | 32 |
| Identities per batch | 16 |
| Images per identity | 2 |
| Optimizer | AdamW |
| Learning rate | 0.0003 |
| Triplet margin | 0.3 |
| Shared warmup steps | 1,500 |
| Additional steps per model | 3,100 |
| Development evaluation interval | 1,550 steps |
| Checkpoint selection | Development macro-mAP |
| SIGReg projections | 128 |
| Integration points | 17 |
| Random seed | 42 |
| Mixed precision | Enabled |
| Early backbone layers | Frozen |
| GPU | NVIDIA GeForce RTX 3050 Laptop GPU |
| GPU memory | 4 GB |

### Loss Weights

| Loss Component | Weight |
|---|---:|
| Identity Classification | 1.0 |
| Triplet | 1.0 |
| Prediction | 0.5 |
| SIGReg | 0.1 |
| Orthogonality | 0.1 |
| Appearance Classification | 0.2 |
| Variance | 0.1 |

---

## Experimental Results

### Evaluation Metrics

The quantitative evaluation uses:

- Rank-1 retrieval accuracy.
- Rank-5 retrieval accuracy.
- Rank-10 retrieval accuracy.
- Mean Average Precision (mAP).
- Cumulative Matching Characteristic (CMC) curves.

Representation analysis additionally considers:

- Positive-pair cosine similarity.
- Negative-pair cosine similarity.
- Effective rank.
- Gaussian distribution discrepancy.
- Feature variance.
- PRCC cross-condition similarity.

### Development-Set Results

| Model | Rank-1 (%) | mAP (%) |
|---|---:|---:|
| A — Baseline | 77.33 | 64.44 |
| B — Predictive | 78.65 | **66.11** |
| C — SIGReg | 78.06 | 65.10 |
| D — Full IP-PRL | **79.41** | 65.76 |

Model D achieves the highest development-set Rank-1 accuracy.

Model B achieves the highest development-set macro-mAP.

### Dataset-Wise Development mAP

| Dataset | Model A | Model B | Model C | Model D |
|---|---:|---:|---:|---:|
| Market-1501 | 80.52 | 82.24 | **82.28** | 81.91 |
| DukeMTMC-ReID | 73.02 | 74.31 | 74.29 | **74.83** |
| PRCC | 67.31 | **69.27** | 65.60 | 68.02 |
| RSTP-ReID | 36.93 | **38.64** | 38.22 | 38.30 |

### Cross-Domain Rank-1 Results

| Model | CUHK03 Detected (%) | CUHK03 Labeled (%) | iLIDS-VID (%) |
|---|---:|---:|---:|
| A — Baseline | 13.14 | 14.07 | 48.27 |
| B — Predictive | **15.43** | **15.36** | **49.00** |
| C — SIGReg | 14.64 | 14.36 | 47.47 |
| D — Full IP-PRL | 14.50 | 14.79 | 47.27 |

### Cross-Domain mAP Results

| Model | CUHK03 Detected (%) | CUHK03 Labeled (%) |
|---|---:|---:|
| A — Baseline | 13.33 | 14.22 |
| B — Predictive | 14.93 | **15.65** |
| C — SIGReg | 14.54 | 15.26 |
| D — Full IP-PRL | **14.99** | 15.43 |

### Model Complexity

| Model | Training Parameters | Training Size (MB) | Inference Size (MB) |
|---|---:|---:|---:|
| A | 27.01M | 108.03 | 98.23 |
| B | 27.53M | 110.13 | 98.23 |
| C | 27.53M | 110.13 | 98.23 |
| D | 27.80M | 111.18 | 98.23 |

Model sizes are theoretical FP32 parameter footprints expressed in decimal megabytes, rather than serialized checkpoint file sizes.

The additional training components increase training complexity but do not increase the identity encoder's inference parameter footprint.

### Key Experimental Findings

- Predictive learning produces the most consistent cross-domain Rank-1 improvements.

- The full IP-PRL architecture achieves the highest development Rank-1 accuracy.

- The full architecture achieves the highest CUHK03 detected mAP.

- SIGReg improves Gaussian distribution regularity but does not consistently improve retrieval accuracy.

- The full architecture does not outperform every ablation configuration on every benchmark.

- Representation regularity and retrieval accuracy are related but distinct evaluation objectives.

---

## Representation Analysis

The learned identity representations are examined beyond conventional retrieval accuracy.

### Feature Statistics

| Metric | Model A | Model B | Model C | Model D |
|---|---:|---:|---:|---:|
| Effective Rank | 155.37 | 148.93 | 150.92 | 154.73 |
| Positive-Pair Similarity | 0.4474 | 0.4722 | 0.4706 | 0.4625 |
| Negative-Pair Similarity | 0.0442 | 0.0495 | 0.0481 | 0.0452 |
| Gaussian Discrepancy | 0.044743 | 0.043018 | **0.022472** | 0.022719 |
| PRCC Cross-Condition Similarity | 0.3221 | **0.3711** | 0.3595 | 0.3447 |

### Influence of SIGReg

Model C reduces the measured Gaussian discrepancy by approximately 47.8% relative to Model B.

This indicates that the distribution regularizer influences the learned representation statistics.

However, the improvement in distribution regularity does not consistently translate into higher retrieval accuracy.

### Appearance Representation Analysis

The appearance branch of Model D achieves a mean feature standard deviation of approximately 0.6577.

No measured appearance dimensions fall below the predefined standard deviation threshold of 0.5 on the analyzed development features.

These findings provide evidence against complete appearance-feature collapse, but do not establish statistical independence between identity and appearance representations.

### Generated Visualizations

The analysis notebooks generate:

- Embedding visualizations.
- Cosine similarity distributions.
- Effective rank comparisons.
- Covariance spectra.
- Gaussian projection distributions.
- Identity–appearance correlation analysis.
- Training convergence curves.
- CMC curves.
- Architecture complexity comparisons.

Publication-oriented figures are generated in monochrome formats.

---

## Video Application

A supplementary video application is implemented using the local MEVID benchmark footage.

The application combines pretrained person detection with the trained identity encoders.

No additional ReID training is performed.

### Application Pipeline

```mermaid
flowchart TD
    A[MEVID Video Clip] --> B[Frame Sampling]
    B --> C[YOLOv8n Person Detection]
    C --> D[Bounding Box Cropping]
    D --> E[Image Preprocessing]
    E --> F[Trained A-D Encoders]
    F --> G[512-Dimensional Features]
    G --> H[Aggregate Representation Analysis]
    C --> I[Local Annotated Video]
    H --> J[Comparative Graphs and Tables]
```

### Application Configuration

| Parameter | Value |
|---|---|
| Detector | YOLOv8n |
| Detection class | Person |
| Confidence threshold | 0.35 |
| Detector input size | 640 |
| Number of selected clips | 4 |
| Clip duration | 30 seconds |
| Sampling rate | 5 FPS |
| Total sampled frames | 600 |
| ReID models | A, B, C, D |
| Additional training | None |

### Detection Results

| Scene | Frames | Detections | Mean Confidence (%) |
|---|---:|---:|---:|
| School | 150 | 312 | 75.86 |
| Hospital | 150 | 112 | 55.11 |
| Bus | 150 | 45 | 77.92 |
| Administrative | 150 | 0 | N/A |
| **Total** | **600** | **469** | — |

The total detection processing time was approximately 34.05 seconds.

Detection counts represent bounding boxes across sampled frames, not unique individuals.

### Video Representation Effective Rank

| Model | School | Hospital | Bus |
|---|---:|---:|---:|
| A | 11.37 | **29.58** | 11.40 |
| B | 11.83 | 29.19 | **11.48** |
| C | 11.22 | 27.64 | 10.87 |
| D | **13.10** | 28.47 | 10.44 |

### Encoder Throughput

| Model | Crops per Second |
|---|---:|
| A | 463.37 |
| B | 492.45 |
| C | 500.19 |
| D | 499.35 |

Throughput measures encoder forward-pass performance and excludes video decoding and image preprocessing.

### Application Scope

The video application demonstrates person detection, feature extraction, representation statistics, and computational performance.

It does not establish identity retrieval accuracy on MEVID because person-level ground truth is unavailable in the local video collection.

It does not implement persistent identity tracking or a cross-camera surveillance identity database.

Raw videos, individual person crops, and individual-level embeddings are excluded from the public repository.

---

## Technology Stack

### Programming Language

- Python 3.11

### Deep Learning

- PyTorch
- Torchvision
- CUDA
- Automatic Mixed Precision
- Ultralytics YOLOv8

### Computer Vision

- OpenCV
- Pillow
- ResNet-50

### Numerical Computing and Data Analysis

- NumPy
- Pandas
- SciPy
- Scikit-learn

### Visualization

- Matplotlib
- Jupyter Notebook
- Draw.io
- Mermaid

### Research Documentation

- LaTeX
- IEEEtran
- BibTeX
- Git
- GitHub

### Hardware

- NVIDIA GeForce RTX 3050 Laptop GPU
- 4 GB dedicated GPU memory

---

## Repository Structure

The following structure describes the intended organized repository layout.

```text
IP-PRL/
│
├── README.md
├── requirements.txt
├── .gitattributes
│
├── configs/
│   ├── ipprl_training.json
│   └── ipprl_calibrated.json
│
├── src/
│   └── ipprl_engine/
│       ├── __init__.py
│       ├── data.py
│       ├── calibrated_data.py
│       ├── models.py
│       ├── losses.py
│       ├── metrics.py
│       ├── trainer.py
│       ├── calibrated_runner.py
│       └── visualization.py
│
├── notebooks/
│   ├── Preprocessing.ipynb
│   ├── Preprocessing_Old.ipynb
│   ├── Multisource_EDA.ipynb
│   ├── Shared_Training_Engine.ipynb
│   ├── Training_Calibration.ipynb
│   ├── ResNet50_Baseline.ipynb
│   ├── JEPA_Predictive.ipynb
│   ├── SIGReg.ipynb
│   ├── Full_IP_PRL.ipynb
│   ├── Feature_Analysis.ipynb
│   ├── Evaluation_and_Comparison.ipynb
│   ├── Paper_Assets.ipynb
│   ├── Video_01_Detection.ipynb
│   ├── Video_02_IP_PRL_Demo.ipynb
│   └── Video_03_Application_Analysis.ipynb
│
├── results/
│   ├── preprocessing/
│   ├── shared_engine/
│   ├── shared_warmup/
│   ├── model_A/
│   ├── model_B/
│   ├── model_C/
│   ├── model_D/
│   ├── feature_analysis/
│   ├── evaluation_comparison/
│   ├── paper_assets/
│   └── video_application/
│       └── repository_assets/
│
├── architecture/
│   └── IP_PRL_Monochrome.drawio
│
├── paper/
│   ├── IP_PRL_IEEE_Paper.pdf
│   └── CSE465_Proposal.pdf
│   └── IP_PRL_Updated_LaTeX_Source.zip
│
├── docs/
│   └── application/
│       └── PIPELINE.md
│       └── RESULTS.md
│       └── LIMITATIONS.md
│
└── datasets/                    # Local only; not tracked by Git
    ├── IMG_SET/
    │   ├── Market-1501/
    │   ├── DukeMTMC/
    │   ├── prcc/
    │   ├── RSTPReid/
    │   ├── CUHK03/
    │   └── iLIDS-VID/
    │
    └── AVI_SET/
        └── MEVID/
```

The dataset directory must be prepared locally before executing the preprocessing notebooks.

Large checkpoints, cached embeddings, raw datasets, and local video outputs are not intended to be tracked by Git.

---

## Installation 

### System Requirements

- Python 3.11
- Windows or a compatible Linux environment
- NVIDIA CUDA-compatible GPU recommended
- CUDA 13.0-compatible NVIDIA driver for the specified PyTorch build
- Git and Git LFS

### Clone the Repository

```bash
git clone https://github.com/Muhtadina/IP-PRL_Identity-Preserving-Predictive-Representation-Learning.git
cd IP-PRL_Identity-Preserving-Predictive-Representation-Learning
git lfs pull
```

### Create a Virtual Environment

```bash
python -m venv .venv
```

Activate on Windows:

```bash
.venv\Scripts\activate
```

Activate on Linux/macOS:

```bash
source .venv/bin/activate
```

### Install Dependencies

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### Verify GPU Availability

```python
import torch

print("PyTorch:", torch.__version__)
print("CUDA version:", torch.version.cuda)
print("CUDA available:", torch.cuda.is_available())

if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))
```

### Launch JupyterLab

```bash
jupyter lab
```

### Reference Experimental Environment

| Component | Specification |
|---|---|
| Operating System | Windows |
| Python | 3.11 |
| GPU | NVIDIA GeForce RTX 3050 Laptop GPU |
| GPU Memory | 4 GB |
| PyTorch | 2.14.1+cu130 |
| Torchvision | 0.29.1+cu130 |
| CUDA Build | 13.0 |
| Development Interface | Jupyter Notebook |

The dependency versions in `requirements.txt` reflect the original experimental environment. Users with CPU-only systems, macOS, or different CUDA configurations should install compatible PyTorch and Torchvision builds instead of the pinned CUDA-specific versions.

### Prepare Datasets

Obtain the datasets from their authorized sources and organize them according to the dataset directory structure.

Do not upload restricted or unauthorized dataset copies to GitHub.

### Configure the Project Root

The original experiments were conducted on Windows using:

```python
from pathlib import Path

ROOT = Path(r"E:\CSE_465_PROJECT")
```

Update the project-root configuration in the notebooks to match your local environment.

For portability, notebooks may be configured to derive the project root from their current working directory.

---

## Execution Guide

### Phase 1 — Dataset Preparation

| Order | Notebook |
|---:|---|
| 1 | Preprocessing.ipynb |
| 2 | Preprocessing_Multisource.ipynb |
| 3 | Multisource_EDA.ipynb |

> This phase generates metadata, audited manifests, identity mappings, training splits, development splits, and dataset statistics.

### Phase 2 — Training Infrastructure

| Order | Notebook |
|---:|---|
| 4 | Shared_Training_Engine.ipynb |
| 5 | Training_Calibration.ipynb |

> This phase prepares the shared model implementation, training utilities, loss functions, sampling strategy, and calibrated training configuration.

### Phase 3 — Model Training

| Order | Notebook |
|---:|---|
| 6 | ResNet50_Baseline.ipynb |
| 7 | JEPA_Predictive.ipynb |
| 8 | SIGReg.ipynb |
| 9 | Full_IP_PRL.ipynb |

> The baseline notebook prepares the common supervised warmup checkpoint.

> [!NOTE]
> Models B, C, and D are initialized independently from the shared warmup checkpoint rather than from the final weights of the preceding model.

### Phase 4 — Evaluation and Analysis

| Order | Notebook |
|---:|---|
| 10 | Feature_Analysis.ipynb |
| 11 | Evaluation_and_Comparison.ipynb |
| 12 | Paper_Assets.ipynb |

> This phase generates representation diagnostics, cross-domain retrieval results, comparative tables, and publication figures.

### Phase 5 — Video Application

| Order | Notebook |
|---:|---|
| 13 | Video_01_Detection.ipynb |
| 14 | Video_02_IP_PRL_Demo.ipynb |
| 15 | Video_03_Application_Analysis.ipynb |

> This phase generates local detection outputs and aggregate representation analysis on selected MEVID video clips.

### Checkpoints

The expected local checkpoint locations are:

```text
results/shared_warmup/final.pt

results/model_A/best.pt
results/model_B/best.pt
results/model_C/best.pt
results/model_D/best.pt
```

> [!TIP]
> The best checkpoints are selected using development macro-mAP.
> Pretrained project checkpoints must be generated locally unless an authorized checkpoint release is provided separately.

### GPU Memory Management

For GPUs with limited memory:

- Execute one training notebook at a time.
- Shut down completed notebook kernels.
- Avoid keeping multiple models loaded simultaneously.
- Monitor GPU utilization using `nvidia-smi`.
- Preserve checkpoints before restarting kernels.
- Use the calibrated batch size and mixed-precision configuration.

---

## Research Paper

### IP-PRL: Identity-Preserving Predictive Representation Learning for Cross-Domain Person Re-Identification under Appearance Variations
It includes:

- Abstract.
- Introduction.
- Literature review.
- Mathematical methodology.
- Experimental results.
- Ablation study.
- Representation analysis.
- Discussion.
- Conclusion.
- References.

> [!NOTE] 
> The research paper is prepared using LaTeX and the IEEE two-column conference format.
> The project paper is an academic course research report and is not represented as an accepted IEEE conference publication.
> The public paper and LaTeX source are intended to be maintained in the `paper/` directory.
> The MEVID application was completed as supplementary work after the main paper was prepared.

---

## Limitations

- Training is conducted under a limited computational budget.
- The experiments use a single primary training seed.
- The reported results do not establish statistical significance across independent training runs.
- Cross-domain retrieval performance remains limited compared with in-domain development performance.
- The predictive objective is a supervised JEPA-inspired adaptation rather than a complete self-supervised JEPA architecture.
- SIGReg improves measured distribution regularity without consistently improving retrieval accuracy.
- PRCC camera-condition labels are used as an appearance proxy and may encode camera or background information.
- Orthogonality regularization does not guarantee complete identity–appearance independence.
- The full IP-PRL model does not consistently outperform all ablation models.
- Model C experienced anomalous computational slowdown during its original training session, limiting direct training-time comparisons.
- The local MEVID application lacks person-level ground truth for quantitative retrieval evaluation.
- Dataset availability and licensing restrictions may affect independent reproduction.

---

## Future Work

Potential research extensions include:

- Longer training schedules.
- Independent experiments across multiple random seeds.
- Systematic loss-weight sensitivity analysis.
- Improved predictive target construction.
- Alternative backbone architectures.
- More robust appearance supervision.
- Expanded clothing-change evaluation.
- Additional held-out benchmark datasets.
- Ground-truth-based video retrieval evaluation.
- More comprehensive computational profiling.
- Privacy-preserving representation learning.

---

## Dataset Licensing, Redistribution and Ethical Use
```
IP-PRL was developed as an academic research project for investigating identity-preserving representation learning and cross-domain person re-identification.
All third-party datasets remain the property of their respective owners and are subject to their original licensing terms, access agreements, and usage restrictions.
The use of these datasets for academic research does not imply ownership or unrestricted redistribution rights. Redistribution of original datasets, processed samples, derived representations, metadata, video recordings, and trained model checkpoints is subject to the applicable dataset-specific terms and permissions.
The repository's software license applies to the original project code and does not override third-party dataset licenses.
Users are responsible for complying with the original dataset agreements, applicable privacy requirements, and ethical research practices when accessing, reproducing, or extending this work.
This project is intended for academic research and educational purposes, rather than unauthorized surveillance or individual identification.
```
---

## Citation

If this academic research project is useful to your work, please cite it as follows:

```bibtex
@misc{tasin2026ipprl,
    title = {
        IP-PRL: Identity-Preserving Predictive
        Representation Learning for Cross-Domain
        Person Re-Identification under
        Appearance Variations
    },
    author = {
        Tasin, Muhtadina Serniabat and
        Abedin, Saimoon and
        Mahmud, Tashfiq
    },
    year = {2026},
    institution = {North South University},
    howpublished = {CSE465 Pattern Recognition Course Project},
    note = {Fall 2026, Section 03},
    url = {
        https://github.com/Muhtadina/IP-PRL_Identity-Preserving-Predictive-Representation-Learning
    }
}
```

---

## Acknowledgments

We acknowledge the researchers and developers responsible for:

[1] Joint-Embedding Predictive Architectures (JEPA).</br>
[2] LeJEPA and SIGReg.</br>
[3] ResNet.</br>
[4] Batch-hard triplet learning.</br>
[5] Market-1501.</br>
[6] DukeMTMC-ReID.</br>
[7] PRCC.</br>
[8] RSTP-ReID.</br>
[9] CUHK03.</br>
[10] iLIDS-VID.</br>
[11] MEVID.</br>
[12] PyTorch and Torchvision.</br>
[13] Ultralytics YOLO.

> [!IMPORTANT] 
> _The complete scholarly bibliography is provided in the accompanying research paper._

---

## License and Usage
```
This repository is maintained for academic research and educational purposes.
Third-party datasets, pretrained weights, and software remain subject to their respective licenses and usage conditions.
A repository-specific software license should be established by the contributors before unrestricted redistribution or reuse is authorized.
```
---

<div align="center">

### IP-PRL

**Identity-Preserving Predictive Representation Learning**

CSE465 — Pattern Recognition  
Section 03 | Fall 2026  
North South University

[GitHub Repository](https://github.com/Muhtadina/IP-PRL_Identity-Preserving-Predictive-Representation-Learning)

</div>
