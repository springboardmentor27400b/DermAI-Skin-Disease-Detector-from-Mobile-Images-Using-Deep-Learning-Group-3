# DermAI: PAD-UFES-20 Dataset Download & Setup Guide

> **Academic Project Reference**: B.Tech CSE Internship Project  
> **Topic**: Skin Disease Detector from Mobile Images Using Deep Learning  
> **Target Dataset**: PAD-UFES-20 (Smartphone Skin Lesions Dataset)

---

## 1. Official Dataset Source & Academic Provenance

The **PAD-UFES-20** dataset was curated by researchers at the Federal University of Espírito Santo (UFES), Brazil, in conjunction with the Dermatological and Surgical Assistance Program. It specifically provides smartphone-captured photographs of skin lesions along with clinical patient metadata.

| Attribute | Specification |
| :--- | :--- |
| **Dataset Title** | *PAD-UFES-20: A skin lesion dataset composed of patient data and images collected from smartphones* |
| **Curators** | André G. C. Pacheco, Gustavo R. Lima, Amanda S. Salomão, Breno Krohling, et al. |
| **Official Repository** | Mendeley Data |
| **Direct URL** | [https://data.mendeley.com/datasets/7w7f49g7vu/1](https://data.mendeley.com/datasets/7w7f49g7vu/1) |
| **Digital Object Identifier (DOI)** | `10.17632/7w7f49g7vu.1` |
| **Associated Paper** | *Data in Brief*, Volume 32, 2020, Article 106221 ([ScienceDirect Link](https://doi.org/10.1016/j.dib.2020.106221)) |
| **License** | Creative Commons Attribution 4.0 International (CC BY 4.0) — Academic Non-Commercial Use |

---

## 2. Expected Dataset Files

When accessing the official repository on Mendeley Data, you will see the following files:

1. **Metadata CSV File**:
   - Filename: `metadata.csv` (or `pad-ufes-20_metadata.csv`).
   - Contains: Clinical attributes per lesion (patient identifier, lesion type, biopsy verification, patient age, biological sex, lesion location, etc.).
2. **Image Archive(s)**:
   - Filenames: Often packaged as split ZIP archives (e.g., `images.zip` or `images_part_1.zip`, `images_part_2.zip`, `images_part_3.zip`).
   - Contains: High-resolution smartphone photographs of skin lesions corresponding to the image IDs in the metadata CSV.

---

## 3. Step-by-Step Download & Setup Instructions

Follow these steps manually. **Do not use automated scrapers**, as Mendeley Data requires standard web browser access.

### Step 1: Download from Mendeley Data
1. Open your browser and navigate to:  
   👉 **[https://data.mendeley.com/datasets/7w7f49g7vu/1](https://data.mendeley.com/datasets/7w7f49g7vu/1)**
2. Click **"Download All"** (approx. 2.5 GB to 3.5 GB) or individually download:
   - `metadata.csv`
   - All image ZIP files (`images.zip` or parts `1`, `2`, `3`).

---

### Step 2: Organize the Raw Files in DermAI
Move the downloaded files into the `DermAI/dataset/raw/` directory:

```text
DermAI/
└── dataset/
    └── raw/
        ├── metadata.csv           <-- Place metadata CSV here
        ├── images_part_1.zip      <-- Place archive(s) here
        ├── images_part_2.zip
        └── images_part_3.zip
```

---

### Step 3: Extract Images to `dataset/images/`

Extract all images from the ZIP archive(s) directly into the [`dataset/images/`](file:///c:/Users/boyid/OneDrive/Documents/DermAI/dataset/images) folder.

#### Option A: Using Windows File Explorer (Graphical)
1. Right-click each `.zip` file in `dataset/raw/`.
2. Select **Extract All...**.
3. Choose `DermAI\dataset\images` as the destination.
4. If images extract into a nested subfolder (e.g., `dataset/images/images/`), move the individual image files so they reside directly inside `dataset/images/` (e.g., `dataset/images/PAT_123_456.png`).

#### Option B: Using Windows PowerShell (Terminal)
Open the terminal in the `DermAI` root folder and run:

```powershell
# Extract all zip files from dataset/raw into dataset/images
Get-ChildItem -Path "dataset\raw\*.zip" | ForEach-Object {
    Expand-Archive -Path $_.FullName -DestinationPath "dataset\images" -Force
}
```

If the archive extracted into a subfolder named `images`, flatten it with:
```powershell
# Move files from nested folder if necessary
Get-ChildItem -Path "dataset\images\images\*.*" | Move-Item -Destination "dataset\images"
Remove-Item -Path "dataset\images\images" -Recurse -Force
```

---

### Step 4: Verify Folder Layout

Confirm your directory matches this exact structure:

```text
DermAI/
└── dataset/
    ├── raw/
    │   ├── metadata.csv
    │   └── (optional) downloaded zip archives
    ├── images/
    │   ├── PAT_100_157_997.png (sample image)
    │   ├── PAT_101_158_998.png
    │   └── ... (all mobile lesion photos)
    ├── processed/
    │   └── (will contain generated train/val/test splits)
    └── audit_dataset.py
```

---

## 4. Running the Verification & Audit Script

Once the files are extracted, execute the inspection script from the project root using Antigravity's terminal:

### Basic Audit (Verify files, check columns, inspect classes, detect leakage risk)
```powershell
python dataset/audit_dataset.py
```

### Verbose Mode (Shows detailed column listings and sample records)
```powershell
python dataset/audit_dataset.py --verbose
```

### Audit and Generate Patient-Aware Splits (Train / Val / Test)
```powershell
python dataset/audit_dataset.py --generate-splits
```

The script will:
1. Dynamically inspect all columns in `metadata.csv` without hardcoding assumptions.
2. Confirm which reported lesion classes are present (`BCC`, `SCC`, `MEL`, `ACK`, `NEV`, `SEK`).
3. Verify that every image listed in `metadata.csv` physically exists in `dataset/images/`.
4. Check for missing values (`null`/`NaN`) across patient attributes.
5. Evaluate patient-level image distribution to prevent data leakage.
6. Generate stratified splits grouped strictly by patient ID (if `--generate-splits` is passed).

---

## 5. Ethical Guidelines & Data Privacy

- **Strict Anonymization**: The original PAD-UFES-20 dataset is de-identified. Do not attempt to de-anonymize patient records.
- **Academic Attribution**: Any publication or presentation derived from this dataset must cite the original authors (Pacheco et al., *Data in Brief*, 2020).
- **Decision-Support Framing**: All analyses must be framed as experimental decision-support research, not a diagnostic medical system.
