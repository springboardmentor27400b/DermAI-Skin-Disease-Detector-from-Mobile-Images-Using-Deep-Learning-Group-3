# DermAI Module 7 – Phase 7.2c: Consolidated Experiment Report (A–E)
## Comparative Evaluation of Loss Functions and Advanced Data Augmentation

---

### Executive Summary

Under **Module 7 Phase 7.2c**, five controlled experiments (**Experiments A, B, C, D, and E**) were executed sequentially on the six-class PAD-UFES-20 dermatological dataset under rigorous experimental controls:
- **ResNet-18** architecture with identical ImageNet initialization and layer-4 transfer learning.
- **Fixed random seed 42**, identical optimizer (`Adam`, `lr=0.0005`, `top_lr_ratio=0.2`), batch size 16, and 8 training epochs.
- **Strict patient-level split isolation**: `train.csv` (1,604 images), `val.csv` (327 images), and `test.csv` (367 images).
- **Test-set protection**: The held-out test split was **never accessed** during model selection or hyperparameter evaluation.
- **Zero modification** to production artifacts (`backend/models/best_model.pth` MD5: `035CDDB55DAD70C0F97C1EAC4FA57B30` remains 100% intact).

---

### 1. Experiment Configurations

| Exp ID | Experiment Name | Loss Function | Alpha ($\alpha$) Weighting | Augmentation Strategy | Output Checkpoint Filename |
|:---:|:---|:---|:---|:---|:---|
| **A** | **Baseline** | Weighted CrossEntropy | Training split inverse-frequency | Standard (Flip, Rotate $20^\circ$, ColorJitter) | `resnet18_expA_baseline.pth` |
| **B** | **Unweighted Focal Loss** | Focal Loss ($\gamma=2.0$) | None ($\alpha = 1.0$) | Standard (Flip, Rotate $20^\circ$, ColorJitter) | `resnet18_expB_focal_unweighted.pth` |
| **C** | **Class-Weighted Focal Loss** | Focal Loss ($\gamma=2.0$) | Training split inverse-frequency | Standard (Flip, Rotate $20^\circ$, ColorJitter) | `resnet18_expC_focal_weighted.pth` |
| **D** | **Advanced Augmentation** | Weighted CrossEntropy | Training split inverse-frequency | Advanced: Bounded Affine, Erasing ($p=0.2$), MixUp ($p=0.3, \alpha=0.2$) | `resnet18_expD_advanced_aug.pth` |
| **E** | **Combined Configuration** | Focal Loss ($\gamma=2.0$) | Training split inverse-frequency | Advanced: Bounded Affine, Erasing ($p=0.2$), MixUp ($p=0.3, \alpha=0.2$) | `resnet18_expE_focal_weighted_advanced_aug.pth` |

*Inverse-frequency class weights computed from training split: ACK: 0.5151, BCC: 0.4562, MEL: 7.2252, NEV: 1.6301, SCC: 1.9802, SEK: 1.6401.*

---

### 2. Consolidated Validation Results (Validation Split, $N=327$)

| Exp ID | Configuration | Best Epoch | Duration (s / min) | Val Accuracy | Val Loss | Val Macro F1 | Val Weighted F1 | MEL Recall ($N=7$) | MEL F1 | SCC Recall ($N=26$) | SCC F1 |
|:---:|:---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **A** | **Baseline (Weighted CE)** | **Epoch 7** | 902.05s (15.0m) | 65.75% | 0.9914 | **0.6220** | 0.6714 | **85.71%** ($6/7$) | 0.7500 | **30.77%** ($8/26$) | **0.2319** |
| **B** | Unweighted Focal Loss | Epoch 5 | 1001.28s (16.7m) | **71.56%** | **0.4738** | 0.6045 | **0.6910** | 57.14% ($4/7$) | 0.6667 | 3.85% ($1/26$) | 0.0667 |
| **C** | Class-Weighted Focal Loss | Epoch 6 | 740.81s (12.3m) | 62.69% | 0.5412 | 0.5890 | 0.6378 | 71.43% ($5/7$) | **0.7692** | 19.23% ($5/26$) | 0.1639 |
| **D** | Advanced Aug + Weighted CE | Epoch 4 | 838.87s (14.0m) | 69.11% | 0.9866 | 0.5783 | 0.6815 | **85.71%** ($6/7$) | 0.6000 | 7.69% ($2/26$) | 0.1053 |
| **E** | Combined (CW Focal + Adv Aug) | Epoch 7 | 958.96s (16.0m) | 65.75% | 0.6817 | 0.5730 | 0.6540 | 57.14% ($4/7$) | 0.6667 | 15.38% ($4/26$) | 0.1667 |

---

### 3. Detailed Per-Class Precision, Recall, and F1 Breakdown

#### Experiment A (Baseline Weighted CrossEntropy)
| Class | Diagnostic Name | Precision | Recall | F1-Score | Support |
|:---|:---|:---:|:---:|:---:|:---:|
| **ACK** | Actinic Keratosis | 0.8434 | 0.6731 | 0.7487 | 104 |
| **BCC** | Basal Cell Carcinoma | 0.7131 | 0.7016 | 0.7073 | 124 |
| **MEL** | Melanoma | 0.6667 | **0.8571** | 0.7500 | 7 |
| **NEV** | Melanocytic Nevus | 0.6571 | 0.6970 | 0.6765 | 33 |
| **SCC** | Squamous Cell Carcinoma | **0.1860** | **0.3077** | **0.2319** | 26 |
| **SEK** | Seborrheic Keratosis | 0.6000 | 0.6364 | 0.6176 | 33 |

#### Experiment B (Unweighted Focal Loss)
| Class | Diagnostic Name | Precision | Recall | F1-Score | Support |
|:---|:---|:---:|:---:|:---:|:---:|
| **ACK** | Actinic Keratosis | 0.7500 | 0.8077 | 0.7778 | 104 |
| **BCC** | Basal Cell Carcinoma | 0.7063 | **0.8145** | 0.7566 | 124 |
| **MEL** | Melanoma | 0.8000 | 0.5714 | 0.6667 | 7 |
| **NEV** | Melanocytic Nevus | 0.7353 | 0.7576 | 0.7463 | 33 |
| **SCC** | Squamous Cell Carcinoma | 0.2500 | 0.0385 | 0.0667 | 26 |
| **SEK** | Seborrheic Keratosis | **0.6552** | 0.5758 | 0.6129 | 33 |

#### Experiment C (Class-Weighted Focal Loss)
| Class | Diagnostic Name | Precision | Recall | F1-Score | Support |
|:---|:---|:---:|:---:|:---:|:---:|
| **ACK** | Actinic Keratosis | 0.8375 | 0.6442 | 0.7283 | 104 |
| **BCC** | Basal Cell Carcinoma | 0.6720 | 0.6774 | 0.6747 | 124 |
| **MEL** | Melanoma | **0.8333** | 0.7143 | **0.7692** | 7 |
| **NEV** | Melanocytic Nevus | 0.6667 | 0.5455 | 0.6000 | 33 |
| **SCC** | Squamous Cell Carcinoma | 0.1429 | 0.1923 | 0.1639 | 26 |
| **SEK** | Seborrheic Keratosis | 0.4815 | **0.7879** | 0.5977 | 33 |

#### Experiment D (Weighted CrossEntropy + Advanced Augmentation)
| Class | Diagnostic Name | Precision | Recall | F1-Score | Support |
|:---|:---|:---:|:---:|:---:|:---:|
| **ACK** | Actinic Keratosis | **0.8469** | **0.7981** | **0.8218** | 104 |
| **BCC** | Basal Cell Carcinoma | **0.7317** | 0.7258 | 0.7287 | 124 |
| **MEL** | Melanoma | 0.4615 | **0.8571** | 0.6000 | 7 |
| **NEV** | Melanocytic Nevus | 0.5294 | 0.8182 | 0.6429 | 33 |
| **SCC** | Squamous Cell Carcinoma | 0.1667 | 0.0769 | 0.1053 | 26 |
| **SEK** | Seborrheic Keratosis | 0.6000 | 0.5455 | 0.5714 | 33 |

#### Experiment E (Class-Weighted Focal Loss + Advanced Augmentation)
| Class | Diagnostic Name | Precision | Recall | F1-Score | Support |
|:---|:---|:---:|:---:|:---:|:---:|
| **ACK** | Actinic Keratosis | 0.8500 | 0.6538 | 0.7391 | 104 |
| **BCC** | Basal Cell Carcinoma | 0.6906 | 0.7742 | 0.7300 | 124 |
| **MEL** | Melanoma | 0.8000 | 0.5714 | 0.6667 | 7 |
| **NEV** | Melanocytic Nevus | 0.5088 | **0.8788** | 0.6444 | 33 |
| **SCC** | Squamous Cell Carcinoma | 0.1818 | 0.1538 | 0.1667 | 26 |
| **SEK** | Seborrheic Keratosis | 0.5833 | 0.4242 | 0.4912 | 33 |

---

### 4. Confusion Matrices ($6 \times 6$) Across Experiments

#### Experiment A (Baseline Weighted CrossEntropy)
```
True \ Pred    ACK   BCC   MEL   NEV   SCC   SEK  | Total
ACK             70    16     0     1    12     5  |   104
BCC             11    87     0     4    21     1  |   124
MEL              0     0     6     1     0     0  |     7
NEV              0     1     1    23     0     8  |    33
SCC              0    18     0     0     8     0  |    26
SEK              2     0     2     6     2    21  |    33
```

#### Experiment B (Unweighted Focal Loss)
```
True \ Pred    ACK   BCC   MEL   NEV   SCC   SEK  | Total
ACK             84    17     0     0     2     1  |   104
BCC             18   101     0     3     1     1  |   124
MEL              0     0     4     2     0     1  |     7
NEV              0     1     0    25     0     7  |    33
SCC              4    21     0     0     1     0  |    26
SEK              6     3     1     4     0    19  |    33
```

#### Experiment C (Class-Weighted Focal Loss)
```
True \ Pred    ACK   BCC   MEL   NEV   SCC   SEK  | Total
ACK             67    20     0     1    10     6  |   104
BCC             10    84     0     4    20     6  |   124
MEL              0     0     5     1     0     1  |     7
NEV              0     1     1    18     0    13  |    33
SCC              1    18     0     0     5     2  |    26
SEK              2     2     0     3     0    26  |    33
```

#### Experiment D (Weighted CrossEntropy + Advanced Augmentation)
```
True \ Pred    ACK   BCC   MEL   NEV   SCC   SEK  | Total
ACK             83    10     0     2     5     4  |   104
BCC             13    90     2    11     5     3  |   124
MEL              0     0     6     0     0     1  |     7
NEV              0     1     3    27     0     2  |    33
SCC              1    19     0     2     2     2  |    26
SEK              1     3     2     9     0    18  |    33
```

#### Experiment E (Class-Weighted Focal Loss + Advanced Augmentation)
```
True \ Pred    ACK   BCC   MEL   NEV   SCC   SEK  | Total
ACK             68    22     0     2     7     5  |   104
BCC              8    96     1    10     8     1  |   124
MEL              0     0     4     2     0     1  |     7
NEV              0     0     0    29     1     3  |    33
SCC              2    19     0     1     4     0  |    26
SEK              2     2     0    13     2    14  |    33
```

---

### 5. Checkpoint Inventory and Cryptographic Integrity Verification

All experiment checkpoints and histories reside in `backend/experiments/phase7_2c/` completely separated from production.

| Experiment Checkpoint File | History JSON File | Size | MD5 Hash | Verification Status |
|:---|:---|:---:|:---:|:---:|
| `resnet18_expA_baseline.pth` | `history_expA_baseline.json` | 44.80 MB | `FEFB41CB36F147E201CC16DD0F18B949` | Preserved |
| `resnet18_expB_focal_unweighted.pth` | `history_expB_focal_unweighted.json` | 44.80 MB | `5FCD797D41FCD172462094CA33C418FE` | Preserved |
| `resnet18_expC_focal_weighted.pth` | `history_expC_focal_weighted.json` | 44.80 MB | `81FCC9E29CFC0D983597A9854B890F9A` | Preserved |
| `resnet18_expD_advanced_aug.pth` | `history_expD_advanced_aug.json` | 44.80 MB | `84DAF8B1248EE0A3BE1DEAB136EA7524` | Preserved |
| `resnet18_expE_focal_weighted_advanced_aug.pth` | `history_expE_focal_weighted_advanced_aug.json` | 44.80 MB | `ECAD5D0D7350CBFF25313EFF34ADA243` | Preserved |
| **`backend/models/best_model.pth`** | *(Production Model)* | 44.79 MB | `035CDDB55DAD70C0F97C1EAC4FA57B30` | **100% UNCHANGED** |

---

### 6. Overall Comparison and Clinical Observations

1. **Top-line Accuracy vs Multi-Class Balance**:
   - Experiment B (Unweighted Focal Loss) achieved the highest overall accuracy (**71.56%**) and weighted F1 (**0.6910**). However, this accuracy boost was driven almost entirely by dominant classes ACK and BCC.
   - Without class-balancing weights, Focal Loss focused on easy majority samples, causing Squamous Cell Carcinoma (SCC) recall to collapse to **3.85%** (only 1 out of 26 cases detected).
   - This validates the clinical rule: **Accuracy alone is dangerous for medical triage**.

2. **Melanoma (MEL) Sensitivity**:
   - Both **Experiment A (Baseline)** and **Experiment D (Advanced Augmentation)** achieved the highest Melanoma recall at **85.71%** ($6 / 7$ detected).
   - **Experiment C (Class-Weighted Focal Loss)** achieved the highest Melanoma precision (**83.33%**) and highest Melanoma F1 score (**0.7692**), yielding only 1 false positive across the entire validation split.

3. **Squamous Cell Carcinoma (SCC) Confusion**:
   - Across all five experiments, the primary diagnostic difficulty in PAD-UFES-20 remains the differentiation between **SCC** (invasive squamous cell carcinoma) and **BCC** (basal cell carcinoma). In every experiment, between 18 and 21 true SCC lesions were misclassified as BCC.
   - **Experiment A (Baseline Weighted CrossEntropy)** maintained the highest SCC sensitivity (**30.77%** recall, **0.2319** F1 score).

4. **Advanced Augmentation (RandomAffine + RandomErasing + MixUp)**:
   - Experiment D demonstrated that advanced augmentation significantly improves dominant class classification (ACK F1: **0.8218**, BCC F1: **0.7287**, NEV recall: **81.82%**), but when paired with class weights, did not resolve the SCC-BCC confusion barrier.

5. **Overall Model Selection**:
   - Based strictly on validation data, **Experiment A (Baseline Weighted CrossEntropy)** remains the superior overall model with a peak **Macro F1 of 0.6220**, maintaining the best clinical balance between malignant sensitivity and multi-class accuracy.

---

### 7. Documented Dataset & Pipeline Limitations

1. **Extreme Imbalance in PAD-UFES-20**:
   - Total training set: 1,604 images.
   - Dominant classes: BCC (586) and ACK (519) comprise 68.9% of the dataset.
   - Rare classes: MEL has only 37 training samples (2.3% of dataset) and 7 validation samples. SCC has 135 training samples and 26 validation samples.
2. **Morphological Proximity**:
   - Keratinocyte-derived lesions (ACK and SCC) share substantial histological and visual overlap with nodular and ulcerated BCCs, leading to a persistent cross-class confusion plateau on 224x224 RGB crops.
3. **CPU Execution Speed**:
   - Each 8-epoch ResNet-18 training run on CPU required between 12.35 and 16.69 minutes (~1.5 to 2.0 minutes per epoch).

