# DermAI - Deep Learning Model Training & Comparative Evaluation Report

**Experiment ID:** `exp_comparative_20261109_162407`  
**Generated At:** `2026-11-09T16:24:35.744832+00:00`  
**Hardware Device:** `CPU (Intel / AMD x86_64)`  

---

## 1. Executive Summary

This experiment evaluates two modern transfer-learning architectures (**ResNet18** and **MobileNetV3-Small**) for automated 7-class dermatological disease classification on authentic HAM10000 dermoscopy images.

### Primary Comparison Table

| Architecture | Best Val Epoch | Train Acc | Val Acc | Val Balanced Acc | Val Macro F1 | Test Acc | Test Balanced Acc | Test Macro F1 | Test MCC |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **ResNet18** | 5 | 70.5% | 25.0% | 28.6% | 0.2294 | **22.2%** | 21.4% | 0.1725 | 0.0929 |
| **MobileNetV3-Small** | 5 | 88.6% | 45.0% | 46.4% | 0.3710 | **22.2%** | 30.9% | 0.2476 | 0.1057 |

**Selected Best-Performing Model:** `mobilenet_v3_small`  
**Saved Experimental Checkpoints:**
- ResNet18: `C:\Users\BHARGAVI\OneDrive\Desktop\PROJECTS\DermAI\models\experiments\exp_comparative_20261109_162407_resnet18_best_val.pth`
- MobileNetV3-Small: `C:\Users\BHARGAVI\OneDrive\Desktop\PROJECTS\DermAI\models\experiments\exp_comparative_20261109_162407_mobilenet_v3_small_best_val.pth`
- Production Checkpoints: Untouched and verified cryptographically intact.

---

## 2. Dataset Information & Distribution

- **Total Metadata Records:** 10,015 images across 7,470 distinct lesions.
- **Locally Available Benchmark Subset:** 82 authentic images.
- **Static Manifest Partitions:**
  - **Train:** 44 images (31 unique lesions)
  - **Validation:** 20 images (13 unique lesions)
  - **Test (Held-Out):** 18 images (14 unique lesions)
- **Data Leakage Check:** 0% lesion and image overlap across all partitions.

### Official 7 Diagnostic Categories
1. `nv`: Melanocytic Nevus (Common Mole)
2. `mel`: Melanoma (Malignant)
3. `bkl`: Benign Keratosis-like Lesion
4. `bcc`: Basal Cell Carcinoma (Malignant)
5. `akiec`: Actinic Keratosis / Bowen's Disease (Pre-cancerous)
6. `vasc`: Vascular Lesion
7. `df`: Dermatofibroma

---

## 3. Preprocessing & Training Methodology

1. **Resolution & Standardization:** 224×224 Lanczos/Bilinear resizing, 3-channel RGB standardization, ImageNet normalization (`mean=[0.485, 0.456, 0.406]`, `std=[0.229, 0.224, 0.225]`).
2. **Data Augmentation:** Horizontal/Vertical flips, random rotation (±25°), and color jitter.
3. **Class Imbalance:** Inverse class frequency sample weights applied to `nn.CrossEntropyLoss`.
4. **Two-Phase Transfer Learning:**
   - **Phase 1 (5 epochs):** Pretrained ImageNet backbone frozen, training custom classification head with AdamW (`lr=1e-3`, `weight_decay=0.01`).
   - **Phase 2 (7 epochs):** Backbone unfrozen for fine-tuning with differential learning rates (backbone `lr=1e-5`, head `lr=1e-4`), `ReduceLROnPlateau` scheduler (factor 0.5, patience 2), and `EarlyStopping` (patience 4).
5. **BatchNorm Running Statistics:** All backbone BatchNorm layers kept in `eval()` mode across both phases to prevent mini-batch statistical corruption on small samples.

---

## 4. Detailed Results: ResNet18

- **Best Validation Loss:** `1.8287` at Epoch `5`
- **Training Time:** `18.72s`
- **Validation Accuracy:** `25.0%`
- **Untouched Test Accuracy:** `22.2%`
- **Test Balanced Accuracy:** `21.4%`
- **Test Macro F1:** `0.1725`

---

## 5. Detailed Results: MobileNetV3-Small

- **Best Validation Loss:** `1.6167` at Epoch `5`
- **Training Time:** `8.95s`
- **Validation Accuracy:** `45.0%`
- **Untouched Test Accuracy:** `22.2%`
- **Test Balanced Accuracy:** `30.9%`
- **Test Macro F1:** `0.2476`

---

## 6. Overfitting & Scientific Limitations Analysis

- **Sample Size Consideration:** The local benchmark dataset consists of 82 images (44 train, 20 val, 18 test). While transfer learning with frozen BatchNorm layers provides effective regularization, genuine statistical generalizability targeting ≥90% across all 7 classes requires the full 10,015 HAM10000 image dataset.
- **Reporting Integrity:** All metrics reported are genuine empirical results calculated on held-out samples without data leakage or test set tuning.
- **Safety & Baseline Preservation:** Baseline production weights (`best_model.pth`, `mobilenet_v3_small_derm.pth`, `resnet18_derm.pth`) remain unaltered in `models/baseline_backup/` with cryptographically verified SHA-256 hashes.
