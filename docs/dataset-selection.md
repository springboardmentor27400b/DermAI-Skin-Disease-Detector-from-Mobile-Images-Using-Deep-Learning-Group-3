# DermAI — Dataset Selection & Evaluation Report

**Dataset**: HAM10000 ("Human Against Machine with 10000 training images")  
**Official Collection DOI**: `doi:10.7910/DVN/DBW86T` (Harvard Dataverse) / ISIC 2018 Challenge Task 3  
**Authors**: Philipp Tschandl, Cliff Rosendahl, Harald Kittler (Medical University of Vienna & University of Queensland)  
**Publication**: *Scientific Data* (2018), Nature Publishing Group.  
**License**: Creative Commons Attribution-NonCommercial 4.0 International (CC BY-NC 4.0)

---

## 1. Executive Summary & Selection Justification

For Milestone 1 of the **DermAI** project, the **HAM10000** dataset was evaluated and selected as the foundational benchmark. It is a dermatological dataset comprising **10,015 dermatoscopic images** across **7 diagnostic categories**, collected over a 20-year period from the Department of Dermatology at the Medical University of Vienna and the Skin Cancer Practice of Cliff Rosendahl in Queensland, Australia.

### Why HAM10000 was Selected:
1. **Academic Credibility & Peer-Reviewed Benchmark**: Published in *Nature Scientific Data* and used as the gold standard for the ISIC 2018/2019 Challenges.
2. **Standardized Class Taxonomy**: Covers all major pigmented skin lesions, representing >95% of all pigmented lesions encountered in clinical dermatology practice.
3. **Structured Clinical Metadata**: Each image is paired with patient demographic data (age, sex, anatomical localization), lesion identifiers (`lesion_id`), and ground truth verification method (`dx_type`).
4. **Reproducibility & Leakage Control**: The presence of `lesion_id` enables strict patient/lesion-level grouping, preventing data leakage where multiple images of the same lesion appear in both training and test sets.

---

## 2. Dataset Specifications & Class Taxonomy

| Class Code | Full Diagnostic Name | Clinical Category | Count | Proportion (%) | Ground Truth Verification |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `nv` | Melanocytic Nevi (Moles) | Benign | 6,705 | 66.95% | Histopathology / Follow-up / Expert Consensus |
| `mel` | Melanoma | Malignant | 1,113 | 11.11% | Histopathology |
| `bkl` | Benign Keratosis-like Lesions | Benign | 1,099 | 10.97% | Histopathology / Expert Consensus |
| `bcc` | Basal Cell Carcinoma | Malignant | 514 | 5.13% | Histopathology |
| `akiec` | Actinic Keratoses & Intraepithelial Carcinoma | Pre-cancerous / In-situ | 327 | 3.27% | Histopathology |
| `vasc` | Vascular Lesions (Angiomas, Pyogenic Granulomas) | Benign | 142 | 1.42% | Histopathology / Consensus |
| `df` | Dermatofibroma | Benign | 115 | 1.15% | Histopathology / Consensus |
| **Total** | | | **10,015** | **100.00%** | |

---

## 3. Storage, File Sizes, and Access Methods

| Component | Format | Size | Source | Local Path |
| :--- | :--- | :--- | :--- | :--- |
| **Metadata** | CSV / TSV | ~811 KB (830,428 bytes) | Harvard Dataverse / ISIC | `data/raw/HAM10000_metadata.csv` |
| **Full Image Part 1** | ZIP | ~1.36 GB (5,000 images) | Harvard Dataverse / S3 | `data/raw/HAM10000_images_part_1.zip` |
| **Full Image Part 2** | ZIP | ~1.40 GB (5,015 images) | Harvard Dataverse / S3 | `data/raw/HAM10000_images_part_2.zip` |
| **Sample Benchmark Subset** | JPG | ~2.5 MB (70 authentic samples, 10/class) | ISIC Archive Public S3 Bucket | `data/raw/images/` |

### Storage Check:
- Local drive `C:` has **97.06 GB free**, confirming sufficient capacity for raw archives (~2.8 GB), extracted images (~3 GB), and preprocessed 224×224 images (~500 MB).

---

## 4. Known Research Limitations & Clinical Caveats

> [!WARNING]
> **Crucial Distinction: Dermatoscopic vs. Ordinary Mobile Camera Images**  
> HAM10000 images were captured using specialized clinical dermatoscope optical attachments (epiluminescence microscopy) with polarized lighting and fluid immersion. They are **not** ordinary consumer smartphone photographs. In consumer mobile environments, lighting, blur, angle, and chromatic aberration differ substantially from dermatoscope conditions. Models trained on dermoscopy images must not be assumed to generalize directly to consumer mobile photos without dedicated domain adaptation.

---

## 5. Licensing and Compliance

- **License**: CC BY-NC 4.0 (Non-Commercial, Attribution Required).
- **Compliance**: Used solely for educational and research purposes in the Infosys Springboard internship. No commercial deployment or clinical diagnostic claims are made.
