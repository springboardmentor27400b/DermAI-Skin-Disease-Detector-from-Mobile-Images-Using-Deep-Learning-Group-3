# DermAI — Milestone 3 Model Evaluation Report

**Project:** DermAI — AI-Based Skin Lesion Classification System  
**Milestone:** 3 — Model Training, Evaluation and Explainability  
**Dataset:** PAD-UFES-20  
**Selected Model:** EfficientNet-B0  
**Classification Categories:** ACK, BCC, MEL, NEV, SCC, SEK

---

## 1. Abstract

DermAI is an AI-based skin lesion image classification research prototype developed using deep learning and transfer learning.

The system uses EfficientNet-B0 to classify skin lesion images into six diagnostic categories. Four training configurations were investigated to identify the model with the strongest validation performance.

The baseline EfficientNet-B0 model achieved **72.04% test accuracy**, **66.06% test Macro-F1**, and **71.97% test weighted F1** on 329 test images.

The baseline was selected because it achieved the highest validation Macro-F1 of 65.86% among the four configurations.

The application also incorporates Grad-CAM visualization to provide a visual indication of image regions influencing model predictions.

## 2. Project Objectives

The objectives of Milestone 3 were to:

1. Train an EfficientNet-B0 model using skin lesion images.
2. Evaluate classification performance across six categories.
3. Compare different fine-tuning strategies.
4. Investigate class imbalance and classification errors.
5. Generate Grad-CAM explanations.
6. Integrate model predictions into the DermAI application.

## 3. Dataset Description

The project uses the PAD-UFES-20 skin lesion dataset.

### 3.1 Dataset Partition

| Dataset | Images | Unique patients |
|---|---:|---:|
| Training | 1,640 | 978 |
| Validation | 329 | 198 |
| Testing | 329 | 197 |
| **Total** | **2,298** | **1,373** |

The split validation script confirmed no overlapping patient identifiers or image identifiers between the training, validation, and testing partitions.

This provides identifier-level separation between the partitions, although it does not independently rule out duplicate images recorded under different identifiers.

### 3.2 Classification Categories

| Code | Diagnostic category |
|---|---|
| ACK | Actinic keratosis |
| BCC | Basal cell carcinoma |
| MEL | Melanoma |
| NEV | Nevus |
| SCC | Squamous cell carcinoma |
| SEK | Seborrheic keratosis |

## 4. Model Architecture and Training

The baseline model uses EfficientNet-B0 initialized with pretrained ImageNet weights.

The original classification layer was replaced with a six-output linear classifier.

**Baseline configuration**

| Parameter | Configuration |
|---|---|
| Architecture | EfficientNet-B0 |
| Input image size | 224 × 224 |
| Batch size | 16 |
| Maximum epochs | 10 |
| Learning rate | 0.0001 |
| Optimizer | Adam |
| Loss function | Class-weighted cross-entropy |
| Image normalization | ImageNet mean and standard deviation |
| Data augmentation | Horizontal flip and random rotation |
| Model selection | Highest validation Macro-F1 |

The class-weighted loss was used to account for differences in the number of training examples among diagnostic categories.

## 5. Experimental Model Comparison

Four EfficientNet-B0 training configurations were investigated.

### 5.1 Experimental Strategies

**Baseline:** Full fine-tuning using class-weighted cross-entropy and baseline augmentation.

**Experiment 1:** Modified augmentation, AdamW optimizer, lower learning rate, label smoothing, learning-rate scheduling, and early stopping.

**Experiment 2:** Staged fine-tuning. Initially trained the classification head with the backbone frozen, followed by fine-tuning of the final feature stages.

**Experiment 3:** Conservative fine-tuning of the final feature block and classifier, with increased regularization, label smoothing, dropout, and moderate augmentation.

### 5.2 Validation Results

| Rank | Model | Best epoch | Best validation Macro-F1 |
|---|---|---:|---:|
| 1 | **Baseline** | 7 | **65.86%** |
| 2 | Experiment 1 | 7 | 60.19% |
| 3 | Experiment 2 | 13 | 52.12% |
| 4 | Experiment 3 | 16 | 43.05% |

The baseline achieved the highest validation Macro-F1 across all four experiments.

Experiment 1 decreased validation Macro-F1 by 5.67 percentage points relative to the baseline. Experiment 2 and Experiment 3 showed larger decreases.

These results indicate that the alternative training configurations did not improve the selected validation metric in the completed runs.

## 6. Independent Test Evaluation

The selected baseline checkpoint was evaluated on the 329-image test split.

### 6.1 Overall Test Performance

| Metric | Result |
|---|---:|
| Test images | 329 |
| Correct classifications | 237 |
| Accuracy | **72.04%** |
| Macro precision | 66.18% |
| Macro-F1 | **66.06%** |

---

## 7. Milestone 3 Multi-Paradigm Expansion (CNN vs. Swin-T Transformer vs. Ensemble)

All models below were evaluated after training on the exact same held-out 329-image test set (`test.csv`), with selection weights derived strictly from `val.csv` (`329` images):

| Architecture | Role / Paradigm | Status | Val Acc | Val Macro F1 | Test Acc | Test Macro F1 | Test Weighted F1 | OvR Macro AUC | CPU Latency |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| **EfficientNet-B0 Baseline** | Active Single Baseline (CNN) | **Evaluated** | `71.12%` | **`0.6586`** | `72.04%` | `0.6606` | `0.7197` | `0.9034` | `297.96 ms/img` |
| **MobileNet-V3-Large (5-Epoch)** | Lightweight CNN | **Evaluated** | `67.78%` | `0.5989` | `69.91%` | `0.6193` | `0.6884` | `0.9179` | **`196.37 ms/img`** |
| **Swin-T (Frozen + Linear Head)** | Vision Transformer | **Evaluated** | `58.66%` | `0.5343` | `61.09%` | `0.5430` | `0.6272` | `0.8731` | `425.05 ms/img` |
| **Validation-Weighted Ensemble** | Soft-Voting (EffNet + MV3 + Swin-T) | **Evaluated** | `71.43%` | `0.6403` | **`72.34%`** | **`0.6844`** | **`0.7201`** | **`0.9303`** | `919.37 ms/img` |
| **ResNet-50** | Deep Residual CNN | **Deferred** | — | — | — | — | — | — | Deferred (CPU limits) |

- Ensemble weights derived from validation macro-F1: `[0.3676, 0.3342, 0.2982]` (`EfficientNet-B0`, `MobileNet-V3-Large`, `Swin-T`).
- Production `/predict` and `/ai/gradcam` retain `EfficientNet-B0` (`model_version: "1.0.0-efficientnet_b0_best"`) for single-model validation Macro-F1 superiority and CPU responsiveness, returning top-3 calibrated predictions (`top_predictions`), latency telemetry (`inference_ms`), and Grad-CAM target-layer attribution (`features[-1]`).
- Full details: [docs/MILESTONE3_REPORT.md](docs/MILESTONE3_REPORT.md) and [docs/MODEL_COMPARISON.md](docs/MODEL_COMPARISON.md).