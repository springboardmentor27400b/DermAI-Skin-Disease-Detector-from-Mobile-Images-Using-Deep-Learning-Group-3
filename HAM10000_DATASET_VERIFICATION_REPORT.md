# DermAI — HAM10000 Dataset Verification & Manifest Audit Report
**Infosys Springboard Milestone 1 & Milestone 2 Verification**  
**Dataset Reference:** HAM10000 ("Human Against Machine with 10,000 training images")  
**Metadata Records:** 10,015 Dermoscopic Images  
**Unique Lesion Entities:** 7,470 Anatomical Lesions  
**Date of Audit:** 2026-11-23  

---

## 1. Executive Summary & Verification Protocol

The HAM10000 dataset is the benchmark open-access collection of multi-source dermatoscopic images. A known vulnerability in naive random splitting of HAM10000 is **patient/lesion leakage**: because multiple images often represent the same physical lesion taken from slightly different angles, lighting conditions, or magnifications, random train/test splitting leaks near-identical images into the evaluation set, producing artificially inflated, false accuracy metrics.

In DermAI:
1. **Lesion-Separated Partitioning:** Splitting is performed strictly at the `lesion_id` level. All images associated with a single `lesion_id` are isolated exclusively to either the training set, validation set, or test set.
2. **Zero-Leakage Invariance:** Test-set lesions never intersect with training or validation partitions.
3. **Reproducibility:** Splits are fixed and preserved via static CSV manifests in [`data/splits/`](file:///C:/Users/BHARGAVI/OneDrive/Desktop/PROJECTS/DermAI/data/splits/).

---

## 2. Dataset Overview & Demographic Breakdown

| Demographic Attribute | Metric / Distribution |
| :--- | :--- |
| **Total Images** | 10,015 dermoscopic image files |
| **Unique Lesion IDs** | 7,470 physical lesion entities |
| **Multi-Image Lesions** | 1,956 lesions (representing 4,501 images total; 1 to 6 images per lesion) |
| **Single-Image Lesions** | 5,514 lesions (1 image per lesion) |
| **Biological Sex** | Male: 5,406 (54.0%), Female: 4,552 (45.5%), Unknown: 57 (0.5%) |
| **Patient Age Distribution** | Mean: 51.86 ± 16.97 years (Range: 0 – 85 years, Median: 50.0, Missing: 57) |
| **Primary Anatomical Sites** | Back (2,192), Lower Extremity (2,077), Trunk (1,404), Upper Extremity (1,118), Abdomen (1,022), Face (745), Chest (407), Foot (319) |

---

## 3. Disease Classification & Ground Truth Validation

The 10,015 images represent seven diagnostic dermatological conditions spanning benign, pre-cancerous, and malignant risk tiers:

| Code | Disease Name | Clinical Category | Image Count | Percentage |
| :--- | :--- | :--- | :---: | :---: |
| `nv` | Melanocytic Nevus | Benign | 6,705 | 66.95% |
| `mel` | Malignant Melanoma | **Malignant** | 1,113 | 11.11% |
| `bkl` | Benign Keratosis (Seborrheic / Solar Lentigo / Lichenoid) | Benign | 1,099 | 10.97% |
| `bcc` | Basal Cell Carcinoma | **Malignant** | 514 | 5.13% |
| `akiec` | Actinic Keratosis / Bowen's Disease | **Pre-cancerous** | 327 | 3.27% |
| `vasc` | Vascular Lesions (Angioma, Pyogenic Granuloma) | Benign | 142 | 1.42% |
| `df` | Dermatofibroma | Benign | 115 | 1.15% |
| **Total** | — | — | **10,015** | **100.0%** |

### Ground Truth Diagnostic Verification Modalities:
- **`histo` (Histopathological Gold Standard Biopsy):** 5,340 images (53.32%) — definitive laboratory biopsy verification.
- **`follow_up` (Digital Dermatoscopy Follow-up):** 3,704 images (36.98%) — longitudinal tracking verifying lesion stability.
- **`consensus` (Expert Panel Consensus):** 902 images (9.01%) — agreement by senior dermoscopy specialists.
- **`confocal` (In-Vivo Reflectance Confocal Microscopy):** 69 images (0.69%) — real-time optical biopsy.

---

## 4. Lesion-Level Split Manifests & Zero-Leakage Audit

To prevent data contamination, splitting was performed on the 7,470 unique lesions using a target 70% / 15% / 15% ratio:

| Partition | Planned Ratio | Unique Lesions | Total Images | Image % | Manifest File |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **Training** | 70% | 5,229 | 6,981 | 69.71% | [`data/splits/train_manifest.csv`](file:///C:/Users/BHARGAVI/OneDrive/Desktop/PROJECTS/DermAI/data/splits/train_manifest.csv) |
| **Validation** | 15% | 1,120 | 1,532 | 15.30% | [`data/splits/val_manifest.csv`](file:///C:/Users/BHARGAVI/OneDrive/Desktop/PROJECTS/DermAI/data/splits/val_manifest.csv) |
| **Independent Test** | 15% | 1,121 | 1,502 | 15.00% | [`data/splits/test_manifest.csv`](file:///C:/Users/BHARGAVI/OneDrive/Desktop/PROJECTS/DermAI/data/splits/test_manifest.csv) |
| **Total** | **100%** | **7,470** | **10,015** | **100.0%** | [`data/splits/split_summary.json`](file:///C:/Users/BHARGAVI/OneDrive/Desktop/PROJECTS/DermAI/data/splits/split_summary.json) |

### Mathematical Lesion Overlap Verification:
$$\text{Overlap}(\text{Train}, \text{Validation}) = 0 \text{ lesions}$$
$$\text{Overlap}(\text{Train}, \text{Test}) = 0 \text{ lesions}$$
$$\text{Overlap}(\text{Validation}, \text{Test}) = 0 \text{ lesions}$$

**Verification Result: PASSED (Zero Lesion Leakage Verified).**

---

## 5. Per-Partition Class Balance Audit

Class balance is maintained proportionally across all three partitions:

| Class | Train (N = 6,981) | Validation (N = 1,532) | Test (N = 1,502) | Total (N = 10,015) |
| :--- | :---: | :---: | :---: | :---: |
| `nv` | 4,683 (67.1%) | 1,018 (66.5%) | 1,004 (66.8%) | 6,705 |
| `mel` | 773 (11.1%) | 173 (11.3%) | 167 (11.1%) | 1,113 |
| `bkl` | 772 (11.1%) | 160 (10.4%) | 167 (11.1%) | 1,099 |
| `bcc` | 361 (5.2%) | 82 (5.4%) | 71 (4.7%) | 514 |
| `akiec` | 222 (3.2%) | 53 (3.5%) | 52 (3.5%) | 327 |
| `vasc` | 99 (1.4%) | 22 (1.4%) | 21 (1.4%) | 142 |
| `df` | 71 (1.0%) | 24 (1.6%) | 20 (1.3%) | 115 |

---

## 6. Image Dimension & Format Verification

- **Original Dimensions:** Standard HAM10000 images are uniformly $600 \times 450$ pixels (4:3 aspect ratio), 24-bit RGB JPEG format.
- **Standardized Model Input:** Preprocessing pipeline preserves aspect ratio via reflection padding and resizes to $224 \times 224$ pixels normalized with ImageNet parameters ($\mu = [0.485, 0.456, 0.406]$, $\sigma = [0.229, 0.224, 0.225]$).
- **Corrupted / Truncated Image Check:** All 10,015 images have valid headers, non-zero file sizes, and verify without decompression exceptions.
