# DermAI — Dataset Documentation (PAD-UFES-20)

> **Medical Safety & Research Notice:** DermAI is a research, screening, and clinical decision-support prototype. The PAD-UFES-20 dataset is used exclusively for academic and experimental model development and evaluation.

---

## 1. Dataset Overview & Source

- **Dataset Name:** PAD-UFES-20 (Dermatological and Surgical Assistance Program, Federal University of Espírito Santo, Brazil)
- **Public Repository & DOI:** Mendeley Data (`zr7vgbcyr2-1`, DOI: `10.17632/zr7vgbcyr2.1`) — Pacheco, A. G. C., Krohling, R. A., et al. (2020), *PAD-UFES-20: A skin lesion dataset composed of patient data and clinical images collected from smartphones*, *Data in Brief*.
- **License:** **Creative Commons Attribution 4.0 International (CC BY 4.0)** — permits sharing and adaptation with appropriate attribution. However, raw dataset images and patient-level metadata (`metadata.csv`) remain **excluded from Git** (`.gitignore`) to keep repository size manageable and avoid redistributing third-party clinical data without mentor confirmation.
- **Local Verification Paths:**
  - Metadata CSV: `C:\Users\Mr.Arasu Kumar.S\Downloads\DermAI_Milestone1\DermAI_Milestone1\data\metadata.csv`
  - Extracted Images: `C:\Users\Mr.Arasu Kumar.S\OneDrive\Documents\Downloads\PAD-UFES-20\images\extracted`
  - Patient-Level Splits: `C:\Users\Mr.Arasu Kumar.S\Downloads\DermAI_Milestone1\DermAI_Milestone1\outputs\splits` (`train.csv`, `val.csv`, `test.csv`)

---

## 2. Target Skin Conditions (6 Classes)

All class codes and full names are standardized across the dataset, training pipeline, backend (`PADUFES_CLASSES`), and frontend UI:

| Code | Condition Name | Images | Share (%) |
|---|---|---:|---:|
| **BCC** | Basal Cell Carcinoma | 845 | 36.77% |
| **ACK** | Actinic Keratosis | 730 | 31.77% |
| **NEV** | Nevus | 244 | 10.62% |
| **SEK** | Seborrheic Keratosis | 235 | 10.23% |
| **SCC** | Squamous Cell Carcinoma | 192 | 8.36% |
| **MEL** | Melanoma | 52 | 2.26% |
| **Total** | **6 Classes** | **2,298** | **100.00%** |

- **Class Imbalance Ratio:** **16.25 : 1** (majority `BCC` = 845 vs. minority `MEL` = 52).
- **Invalid Labels:** `0` invalid or unmapped disease labels.

---

## 3. Dataset Structure & Annotations (`metadata.csv`)

- **Total Records:** `2,298` rows × `26` columns
- **Unique Image IDs (`img_id`):** `2,298` (`0` duplicates)
- **Unique Patient IDs (`patient_id`):** `1,373`
  - Average images per patient: `1.674` (median: `1.0`, max: `10`)
  - Patients with multiple images: `544`
  - Patients with a single image: `829`
- **Available Demographic & Clinical Columns (26 total):**
  - Identifiers & Target: `patient_id`, `lesion_id`, `img_id`, `diagnostic`, `biopsed`
  - Demographics & History: `age`, `gender`, `background_father`, `background_mother`, `fitspatrick`, `skin_cancer_history`, `cancer_history`, `smoke`, `drink`, `pesticide`, `has_piped_water`, `has_sewage_system`
  - Lesion Characteristics: `region`, `diameter_1`, `diameter_2`, `itch`, `grew`, `hurt`, `changed`, `bleed`, `elevation`
- **Missing-Value Analysis:**
  - `0` missing values in `patient_id`, `lesion_id`, `img_id`, `diagnostic`, `age`, `region`, `itch`, `grew`, `hurt`, `changed`, `bleed`, `elevation`, `biopsed`.
  - `804` missing values (`34.99%`) in 11 clinical/demographic fields (`smoke`, `drink`, `pesticide`, `gender`, `skin_cancer_history`, `cancer_history`, `has_piped_water`, `has_sewage_system`, `fitspatrick`, `diameter_1`, `diameter_2`).
  - `818` missing (`35.60%`) in `background_father`; `822` missing (`35.77%`) in `background_mother`.

---

## 4. Image Quality, Format & Resolution Audit

Verified across all `2,298` images via `analysis/eda.py`:

- **Readability:** `2,298 / 2,298` readable (`0` missing, `0` corrupted).
- **Formats:** `PNG` (`2,298`, `100%`).
- **Color Modes:** `RGBA` (`1,440`), `RGB` (`858`) — converted to 3-channel `RGB` during preprocessing.
- **Resolution Range:**
  - Width: `147 px` (min) to `3,474 px` (max), median `779.5 px`
  - Height: `147 px` (min) to `3,476 px` (max), median `779.5 px`
  - Most common resolution: `750×750` (`75` images), `640×640` (`40` images).

---

## 5. Patient-Level Dataset Splitting & Leakage Prevention

Verified via `training/check_patient_overlap.py` (existing splits preserved untouched):

| Split | Images | Unique Patients | ACK | BCC | MEL | NEV | SCC | SEK |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Training** | 1,640 | 978 | 521 | 603 | 37 | 174 | 137 | 168 |
| **Validation** | 329 | 198 | 105 | 121 | 8 | 35 | 27 | 33 |
| **Testing** | 329 | 197 | 104 | 121 | 7 | 35 | 28 | 34 |
| **Total** | **2,298** | **1,373** | **730** | **845** | **52** | **244** | **192** | **235** |

- **Train vs. Val Overlap:** `0` patients, `0` images
- **Train vs. Test Overlap:** `0` patients, `0` images
- **Val vs. Test Overlap:** `0` patients, `0` images
- **Splitting Safety:** `analysis/eda_and_preprocessing.py` enforces strict `patient_id` presence and rejects missing, null, or blank `patient_id` values with a `ValueError` (unsafe image-level random fallback removed).

---

## 6. Reproducible EDA Outputs (`analysis/output/`)

Run:
```bash
python analysis/eda.py --csv "<path>/metadata.csv" --images "<path>/images/extracted" --out analysis/output
python training/check_patient_overlap.py --image-dir "<path>/images/extracted" --out analysis/output/split_verification_report.json
```

Generated aggregate artifacts:
- `analysis/output/eda_summary.txt`
- `analysis/output/class_distribution.csv`
- `analysis/output/class_distribution_chart.png`
- `analysis/output/missing_values_analysis.csv`
- `analysis/output/image_resolution_distribution.csv`
- `analysis/output/image_format_distribution.csv`
- `analysis/output/image_quality_summary.json`
- `analysis/output/dataset_quality_summary.json`
- `analysis/output/split_verification_report.json`
