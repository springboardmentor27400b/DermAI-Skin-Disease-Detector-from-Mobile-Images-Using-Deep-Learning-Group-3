# DermAI: Dataset Analysis & Empirical Metadata Verification

> **Academic Project Reference**: B.Tech CSE Internship Project  
> **Topic**: Skin Disease Detector from Mobile Images Using Deep Learning  
> **Document Status**: Verified Dataset Audit & Patient-Stratified Split Analysis (Images & Annotations Verified)

---

## 1. Introduction to Dataset: PAD-UFES-20

For an AI system designed to detect skin diseases from **mobile phone images**, the choice of training data is fundamental. Many renowned dermatology datasets (such as ISIC, HAM10000, or BCN20000) predominantly consist of **dermoscopic images**—photographs taken with specialized dermatoscopes featuring fluid immersion or cross-polarized lighting to expose subsurface pigment structures. 

Models trained solely on dermoscopic images frequently fail when evaluated on casual smartphone pictures due to the distinct differences in lighting, glare, sensor resolution, perspective distortion, and skin texture.

To address this challenge, the benchmark dataset for DermAI is **PAD-UFES-20** (*Pathological and Clinical Skin Lesions Dataset* collected by the Dermatological and Surgical Assistance Program at the Federal University of Espírito Santo, Brazil).

### Why PAD-UFES-20 is Used
1. **Smartphone-Acquired Imagery**: The photographs were captured using standard smartphone cameras rather than laboratory dermatoscopes, directly aligning with DermAI’s core mobile objective.
2. **Clinical & Histopathological Ground Truth**: A significant proportion of cases (1,342 of 2,298, or 58.4%) are backed by biopsy and histopathological examination, providing high-integrity labels.
3. **Multi-Class Spectrum**: Encompasses both malignant skin cancers and common benign lesions across six distinct diagnostic categories.
4. **Clinical Metadata**: In addition to raw images, the dataset provides clinical attributes (e.g., patient age, anatomical region, lesion symptoms, and diagnostic verification method).

---

## 2. Dataset Overview & Partitioning

The DermAI dataset comprises **2,298 images** across six clinical classes. To ensure rigorous evaluation without data leakage, the dataset was partitioned into **Train**, **Validation**, and **Test** splits strictly grouped by patient identifier (`patient_id`):

- **Total Dataset**: 2,298 images
- **Training Set**: 1,604 images (~70%)
- **Validation Set**: 327 images (~14%)
- **Test Set**: 367 images (~16%)

All CSV row counts match the corresponding physical image counts on disk:
- `dataset/raw/metadata.csv` contains 2,298 rows matching the 2,298 raw image files in `dataset/images/`.
- `dataset/processed/train.csv` contains 1,604 rows matching the 1,604 preprocessed images in `dataset/processed/images/train/`.
- `dataset/processed/val.csv` contains 327 rows matching the 327 preprocessed images in `dataset/processed/images/val/`.
- `dataset/processed/test.csv` contains 367 rows matching the 367 preprocessed images in `dataset/processed/images/test/`.

---

## 3. The Six Reported Lesion Classes & Distribution

PAD-UFES-20 is structured around six key dermatological conditions spanning malignant neoplasms, premalignant changes, and benign lesions.

### 3.1 Class Breakdown Across Dataset Splits

The table below details the exact sample counts across the training, validation, and test partitions:

| Class | Train | Validation | Test | Total | Percentage | Clinical Category |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **ACK** (Actinic Keratosis) | 519 | 104 | 107 | 730 | 31.77% | Pre-Malignant |
| **BCC** (Basal Cell Carcinoma) | 586 | 124 | 135 | 845 | 36.77% | Malignant Neoplasm |
| **MEL** (Melanoma) | 37 | 7 | 8 | 52 | 2.26% | Malignant Neoplasm |
| **NEV** (Melanocytic Nevus) | 164 | 33 | 47 | 244 | 10.62% | Benign Melanocytic |
| **SCC** (Squamous Cell Carcinoma) | 135 | 26 | 31 | 192 | 8.36% | Malignant Neoplasm |
| **SEK** (Seborrheic Keratosis) | 163 | 33 | 39 | 235 | 10.23% | Benign Keratinocytic |
| **Total** | **1,604** | **327** | **367** | **2,298** | **100.0%** | — |

```mermaid
pie title Overall Diagnosis Distribution in PAD-UFES-20 (2,298 Total Images)
    "Basal Cell Carcinoma (BCC: 845)" : 845
    "Actinic Keratosis (ACK: 730)" : 730
    "Melanocytic Nevus (NEV: 244)" : 244
    "Seborrheic Keratosis (SEK: 235)" : 235
    "Squamous Cell Carcinoma (SCC: 192)" : 192
    "Melanoma (MEL: 52)" : 52
```

### 3.2 Dataset Imbalance Analysis

The empirical distribution reveals substantial **class imbalance**:
- **Basal Cell Carcinoma (`BCC`)** is the most represented class, accounting for **845 images (36.77%)** of the entire dataset.
- Together with **Actinic Keratosis (`ACK`)** (730 images, 31.77%), the top two categories make up **68.54%** of all samples.
- **Melanoma (`MEL`)** is the least represented class, comprising only **52 images (2.26%)**—yielding an imbalance ratio greater than 16:1 when compared to BCC.
- In the splits, Melanoma has 37 training, 7 validation, and 8 test images.

Because standard overall accuracy can be heavily skewed by majority classes, model evaluation must emphasize class-weighted losses, balanced accuracy, macro-averaged F1-score, and per-class recall (especially for high-risk melanoma detection).

---

## 4. Clinical Profiles of the Six Classes

### 4.1 Malignant Neoplasms (High Risk)
1. **Basal Cell Carcinoma (BCC)** — *845 Cases (36.77%)*
   - *Clinical Nature*: The most common form of skin cancer worldwide. Typically arises on sun-exposed regions (face, neck, ears).
   - *Visual Characteristics*: Pearly or translucent nodules, telangiectasia (visible blood vessels), rolled borders, or non-healing sores.
   - *Prognosis*: Slow-growing and rarely metastasizes, but can cause severe local tissue destruction if untreated.
2. **Squamous Cell Carcinoma (SCC)** — *192 Cases (8.36%)*
   - *Clinical Nature*: The second most common skin cancer, originating in the squamous cells of the epidermis.
   - *Visual Characteristics*: Firm red nodules, crusty or scaly patches with elevated borders, sometimes presenting as open sores.
   - *Prognosis*: More aggressive than BCC with the potential to invade deeper tissues and metastasize to regional lymph nodes.
3. **Melanoma (MEL)** — *52 Cases (2.26%)*
   - *Clinical Nature*: The most lethal form of skin cancer, arising from pigment-producing melanocytes.
   - *Visual Characteristics*: Evaluated clinically using the **ABCDE** criteria (Asymmetry, Border irregularity, Color variegation, Diameter $>6$ mm, and Evolving shape/size).
   - *Prognosis*: High metastatic potential; early detection is critical for high long-term survival rates.

### 4.2 Pre-Malignant Conditions (Moderate Risk)
4. **Actinic Keratosis (ACK)** — *730 Cases (31.77%)*
   - *Clinical Nature*: A rough, scaly patch on sun-damaged skin considered pre-cancerous.
   - *Visual Characteristics*: Dry, sandpaper-like surface, pink to red or brownish crusts, often felt before being visibly noticed.
   - *Prognosis*: If left untreated, a small percentage may transform into invasive Squamous Cell Carcinoma (SCC).

### 4.3 Benign Lesions (Low Risk)
5. **Melanocytic Nevus (NEV)** — *244 Cases (10.62%)*
   - *Clinical Nature*: Common benign moles resulting from a localized proliferation of normal melanocytes.
   - *Visual Characteristics*: Symmetrical, uniform brown, tan, or black color, smooth borders, and consistent size.
   - *Prognosis*: Harmless; however, atypical or dysplastic nevi must be monitored for potential malignant transformation into melanoma.
6. **Seborrheic Keratosis (SEK)** — *235 Cases (10.23%)*
   - *Clinical Nature*: A very common non-cancerous benign skin growth frequently observed in older adults.
   - *Visual Characteristics*: Waxy, scaly, elevated "stuck-on" appearance ranging in color from light tan to dark black.
   - *Prognosis*: Completely benign with no risk of malignant progression; often confused visually with melanoma by laypersons.

---

## 5. Empirical Metadata Audit Findings (`metadata.csv`)

Inspection of the verified local metadata file at `dataset/raw/metadata.csv` provides concrete empirical findings regarding dataset dimensions, available identifiers, feature completeness, and class distributions.

### 5.1 Dataset Dimensions & Schema Overview

- **Total Rows**: `2,298` records (excluding header)
- **Total Columns**: `26` attributes
- **Target Variable**: `diagnostic` (categorical: `BCC`, `ACK`, `NEV`, `SEK`, `SCC`, `MEL`)
- **Verification Indicator**: `biopsed` (`True` in 1,342 cases [58.4%], `False` in 956 cases [41.6%])

### 5.2 Available Identifiers & Data Hierarchy

The dataset provides three distinct identifier columns establishing a clear hierarchical structure:

```mermaid
graph TD
    P["Patient Identifier: patient_id (1,373 unique patients)"] -->|1 to N| L["Lesion Identifier: lesion_id (1,641 unique lesions)"]
    L -->|1 to N| I["Image Identifier: img_id (2,298 unique image filenames)"]
```

1. **`patient_id`**: 1,373 unique patient identifiers (`PAT_0` to `PAT_2439`). A single patient may present with multiple lesions across various anatomical sites or return for follow-up clinical documentation.
2. **`lesion_id`**: 1,641 unique lesion identifiers. Identifies a specific physical skin lesion on a patient.
3. **`img_id`**: 2,298 unique image references (e.g., `PAT_46_881_939.png`). Each row in the metadata corresponds to exactly one unique image file.

### 5.3 Missing-Value Audit

Analysis of the 26 columns in `dataset/raw/metadata.csv` reveals a clear distinction between core clinical/diagnostic attributes (100% complete) and supplemental patient lifestyle/anamnesis questionnaire fields:

#### A. Zero Missing Values (0 / 2,298 missing — 100% Complete)
The following fundamental attributes have zero missing values:
- **Core Identifiers**: `patient_id`, `lesion_id`, `img_id`
- **Target Label & Verification**: `diagnostic`, `biopsed`
- **Patient Demographics & Anatomy**: `age` (range: 6 to 94 years), `region` (14 distinct anatomical regions, e.g., `ARM`, `FACE`, `CHEST`, `NECK`, `FOREARM`, `BACK`, etc.)
- **Clinical Symptom Indicators (6 fields)**:
  - `itch` (0 missing; boolean `True`/`False`)
  - `grew` (0 missing; boolean `True`/`False`)
  - `hurt` (0 missing; boolean `True`/`False`)
  - `changed` (0 missing; boolean `True`/`False`)
  - `bleed` (0 missing; boolean `True`/`False`)
  - `elevation` (0 missing; boolean `True`/`False`)

#### B. Attributes with 804–822 Missing Values (~35% Missing)
A set of secondary lifestyle, socioeconomic, and dimensional attributes were collected for a sub-cohort of 1,494 patients, leaving 804 to 822 missing entries:
- **804 Missing Values (1,494 populated / 34.99% missing)**:
  - Lifestyle / Habits: `smoke`, `drink`, `pesticide`
  - Demographics & History: `gender`, `skin_cancer_history`, `cancer_history`, `fitspatrick`
  - Infrastructure: `has_piped_water`, `has_sewage_system`
  - Lesion Dimensions: `diameter_1`, `diameter_2`
- **818 Missing Values**: `background_father`
- **822 Missing Values**: `background_mother`

> [!NOTE]
> Because `img_id`, `diagnostic`, `patient_id`, `age`, `region`, and all symptom columns are 100% populated, downstream multi-modal models or image-only classifiers have complete target and core demographic labels without requiring missing-value imputation.

---

## 6. Key Architectural Implications

### 6.1 Severe Class Imbalance Mitigation
- **The Challenge**: BCC (845) and ACK (730) constitute 68.5% of samples, whereas MEL has only 52 samples.
- **Architectural Safeguards**:
  1. **Loss Function**: Employ Class-Weighted Cross-Entropy or Focal Loss ($\gamma = 2.0$) to penalize misclassifications on minority classes (especially Melanoma).
  2. **Evaluation Metrics**: Standard classification accuracy is misleading. Evaluation must focus on Macro-Averaged F1-Score, Balanced Accuracy, and per-class Sensitivity/Recall (specifically targeting MEL sensitivity $\ge 85\%$).
  3. **Data Augmentation**: Aggressive targeted augmentation (rotations, color jitter, affine transforms, CutMix) for `MEL`, `SCC`, and `SEK`.

### 6.2 Patient-Level Splitting (Zero Patient Leakage Mandate)
- **The Risk**: With 2,298 images distributed across 1,373 distinct patients (average $\approx 1.67$ images per patient), multiple images share the exact same `patient_id`.
- **Catastrophic Data Leakage Prevention**: If images from the same patient are partitioned randomly between training and test sets, the model will learn patient-specific idiosyncrasies (skin tone, lighting, hair patterns) rather than generalizable dermatological features.
- **Mandate Enforced**: Partitioning is strictly grouped by `patient_id`. Zero patient overlap exists between `train.csv`, `val.csv`, and `test.csv`.

---

## 7. Verified Data Ingestion & Preprocessing Status

All dataset acquisition, image verification, and preprocessing workstreams are successfully completed:

| Workstream | Status | Details / Verification Evidence |
| :--- | :---: | :--- |
| **Metadata Audit** | `[x] Complete` | 2,298 rows, 26 columns, class counts, and missing-value audit verified. |
| **Image Ingestion** | `[x] Complete` | All 2,298 referenced image files physically verified on disk in `dataset/images/`. |
| **CSV & Image Correspondence** | `[x] Complete` | 100% 1-to-1 match between CSV rows and image files across raw, train, val, and test sets. |
| **Zero-Leakage Splitting** | `[x] Complete` | Patient-grouped splits generated: Train (1,604), Val (327), Test (367). |
| **Standardized Preprocessing** | `[x] Complete` | 2,298 images converted to RGB, EXIF-corrected, and resized to 224×224 JPEG in `dataset/processed/images/`. |
| **Model Training & Inference** | `[x] Complete` | Baseline ResNet-18 model trained (`backend/models/best_model.pth`, `predict.py`). |

---

## 8. Licensing, Ethics, and Data Privacy

- **Academic Usage**: PAD-UFES-20 is released under Creative Commons Attribution 4.0 International (CC BY 4.0) for non-commercial academic research. All DermAI usage adheres strictly to the authors' citation terms.
- **Patient Anonymization**: The original dataset creators completely removed identifiable personal information; only synthetic identifiers (`patient_id`, `lesion_id`) and general clinical metadata are retained.
- **Demographic & Skin Tone Awareness**: The dataset was gathered from clinical centers in Espírito Santo, Brazil. Because smartphone datasets can exhibit regional skin-type biases (e.g., Fitzpatrick types I–III vs IV–VI), performance across skin tones and demographic subgroups will be explicitly tracked and documented during evaluation.

---

## 9. Conclusion

The structure, physical image assets, and clinical annotations of the DermAI PAD-UFES-20 dataset have been thoroughly audited and verified:
1. **Complete Integrity**: All 2,298 image files physically exist on disk, with every CSV row in `metadata.csv`, `train.csv`, `val.csv`, and `test.csv` corresponding exactly to its respective image asset.
2. **Zero-Leakage Guarantees**: Grouping splits strictly by `patient_id` prevents patient data leakage across training (1,604), validation (327), and test (367) subsets.
3. **Documented Class Imbalance**: The diagnostic distribution (dominated by BCC with 845 cases and constrained by MEL with 52 cases) is empirically quantified to guide class-weighted loss selection and balanced evaluation metrics.

This provides an empirically validated, reproducible foundation for the DermAI deep learning classification pipeline.
