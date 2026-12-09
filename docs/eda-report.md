# DermAI — Exploratory Data Analysis (EDA) Report

**Dataset**: HAM10000 ("Human Against Machine with 10000 training images")  
**Analysis Date**: October 2026  
**Records Analyzed**: 10,015 real clinical cases  
**Ground Truth Verified**: Department of Dermatology, Medical University of Vienna & Queensland Skin Cancer Practice  

---

## 1. Executive Summary

A comprehensive exploratory data analysis was conducted on the authentic HAM10000 metadata and image repository. The findings provide concrete baseline metrics for Milestone 1 and directly dictate the preprocessing, loss weighting, and validation split design of the DermAI pipeline.

| Metric | Authentic Value | Clinical & Engineering Significance |
| :--- | :--- | :--- |
| **Total Images** | 10,015 | Statistically significant cohort for dermatoscopic analysis |
| **Unique Lesions** | 7,470 | Significant multiplicity: 1,956 lesions have 2 to 6 images |
| **Diagnostic Classes** | 7 categories | Covers both benign and malignant pigmented lesions |
| **Missing Values** | 57 records (`age` only) | 99.43% complete data across all features |
| **Histopathology Verified**| 5,340 cases (53.32%) | High confidence ground truth for malignant lesions |

---

## 2. Diagnostic Class Distribution & Imbalance Analysis

| Diagnostic Code | Disease Name | Biological Type | Case Count | Proportion (%) | Ground Truth Standard |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **`nv`** | Melanocytic Nevi (Common Mole) | Benign | 6,705 | 66.95% | Biopsy / Follow-up / Consensus |
| **`mel`** | Melanoma | **Malignant** | 1,113 | 11.11% | Histopathology (Biopsy) |
| **`bkl`** | Benign Keratosis-like Lesions | Benign | 1,099 | 10.97% | Biopsy / Consensus |
| **`bcc`** | Basal Cell Carcinoma | **Malignant** | 514 | 5.13% | Histopathology (Biopsy) |
| **`akiec`** | Actinic Keratoses & Bowen's Disease | **Pre-cancerous** | 327 | 3.27% | Histopathology (Biopsy) |
| **`vasc`** | Vascular Lesions | Benign | 142 | 1.42% | Biopsy / Consensus |
| **`df`** | Dermatofibroma | Benign | 115 | 1.15% | Biopsy / Consensus |
| **Total** | | | **10,015** | **100.00%** | |

### Critical Machine Learning Implications:
1. **Severe Class Imbalance**: Benign moles (`nv`) represent 66.95% of all samples, while rare lesions like `df` (1.15%) and `vasc` (1.42%) are heavily under-represented. A naive model predicting `nv` blindly would achieve ~67% accuracy while failing completely on life-threatening melanomas.
2. **Loss Function Strategy**: Standard Cross-Entropy loss is unsuitable without mitigation. Training must employ **Focal Loss** or **class-weighted Cross-Entropy**:
   $$w_c = \frac{N}{K \cdot N_c}$$
   giving higher penalty weights to false negatives on `mel` and `bcc`.

---

## 3. Data Leakage Vulnerability (`lesion_id` vs `image_id`)

An essential finding from the metadata inspection is the distinction between individual images and underlying patient lesions:
- **Total Images**: 10,015
- **Unique Lesion IDs**: 7,470
- **Lesions with Multiple Images**: 1,956 lesions have 2, 3, 4, 5, or 6 images captured from different dermatoscope angles or at follow-up visits.

> [!CAUTION]
> **Data Leakage Risk**: If a random train/test split were applied purely on `image_id`, different images of the *exact same physical lesion* would appear in both training and test sets. The model would memorize lesion-specific features (such as skin pores, hair patterns, or pigmentation quirks), artificially inflating test accuracy while failing on new patients.  
> **Mandatory Mitigation**: All data splits **must** use `GroupShuffleSplit` or grouped stratification based on `lesion_id`.

---

## 4. Patient Demographics & Anatomical Localizations

### Patient Age:
- **Mean Age**: 51.86 years (Standard Deviation: 16.97)
- **Median Age**: 50.0 years
- **Range**: 0 to 85 years
- **Missing Age Values**: 57 cases (imputed via median in demographic analysis; does not affect image training).

### Patient Sex:
- **Male**: 5,406 cases (53.98%)
- **Female**: 4,552 cases (45.45%)
- **Unknown / Unrecorded**: 57 cases (0.57%)

### Anatomical Localization (Top 10):
1. **Back**: 2,192 (21.89%)
2. **Lower Extremity**: 2,077 (20.74%)
3. **Trunk**: 1,404 (14.02%)
4. **Upper Extremity**: 1,118 (11.16%)
5. **Abdomen**: 1,022 (10.20%)
6. **Face**: 745 (7.44%)
7. **Chest**: 407 (4.06%)
8. **Foot**: 319 (3.19%)
9. **Unknown**: 234 (2.34%)
10. **Neck**: 168 (1.68%)

---

## 5. Ground Truth Verification Methods (`dx_type`)

| Verification Code | Description | Count | Percentage (%) |
| :--- | :--- | :--- | :--- |
| `histo` | Histopathology (Laboratory Biopsy - Gold Standard) | 5,340 | 53.32% |
| `follow_up` | Digital Dermatoscopic Follow-up (Lesion monitored over time) | 3,704 | 36.98% |
| `consensus` | Expert Dermatologist Panel Consensus | 902 | 9.01% |
| `confocal` | In-vivo Reflectance Confocal Microscopy | 69 | 0.69% |

Every single malignant melanoma (`mel`) and basal cell carcinoma (`bcc`) in the dataset was confirmed by histopathological biopsy, ensuring clinical ground-truth reliability.

---

## 6. Real Image Inspection Findings

Physical sample images inspected directly from the repository show:
- **Image Format**: 24-bit RGB JPEG.
- **Original Dimensions**: Typically 600 × 450 pixels (4:3 aspect ratio).
- **Artifacts Observed**: Gel bubbles, dermatoscope vignetting (dark circular borders), skin hairs, and uneven lighting.
- **Preprocessing Requirement**: Center-crop with aspect-ratio preservation and resizing to 224 × 224 pixels with RGB standardization.
