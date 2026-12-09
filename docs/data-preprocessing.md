# DermAI — Image Preprocessing Specification & Pipeline Documentation

**Module**: `backend/app/ml/preprocessing.py`  
**Input Resolution**: Variable raw resolution (HAM10000 raw: 600 × 450 px)  
**Standardized Target Resolution**: 224 × 224 pixels, 3 channels (RGB)  
**Output Directory**: `data/processed/images/`  
**Manifest Audit File**: `data/processed/processed_manifest.json`

---

## 1. Architectural Overview & Rationale

In dermatological image analysis, preprocessing is critical:
1. **Clinical Lesion Preservation**: Dermatological diagnosis heavily relies on border irregularity, color variegation, and asymmetry (the ABCDE criteria). Naive direct resizing (e.g., squishing 600×450 directly into 224×224) distorts lesion aspect ratio and artificially alters lesion shape, skewing feature representation.
2. **Mobile Camera Orientation**: Consumer smartphones write orientation metadata (EXIF tag 274) rather than rotating raw pixel arrays. Failing to transpose EXIF orientation results in portrait images being loaded sideways in Python.
3. **Color Standardization**: Images may arrive as RGBA (with transparency), grayscale, or palette-indexed. Standard transfer learning CNNs expect consistent 3-channel RGB.

---

## 2. Step-by-Step Preprocessing Stages

```mermaid
graph TD
    A[Raw Image Input: File Path or Stream] --> B[Stage 1: Validation & Magic-Byte Verification]
    B -->|Corrupt / Truncated / Invalid Size| ERR[Raise PreprocessingError]
    B -->|Valid Payload| C[Stage 2: EXIF Orientation Transposition]
    C --> D[Stage 3: RGB Conversion & Alpha Compositing]
    D --> E[Stage 4: Aspect-Ratio Preserving Resize 224x224]
    E --> F[Stage 5: Channel-Wise Normalization ImageNet Standard]
    F --> G[Processed Tensor (3, 224, 224) & Saved JPEG]
```

### Stage 1: Validation and Integrity Checking
- **Magic Byte Verification**: Verifies the file signature against known image headers (`JPEG`, `PNG`, `WEBP`).
- **File Size Guardrails**: Rejects payloads smaller than 100 bytes (truncated) or larger than 20 MB (DoS protection).
- **Deep Verification**: Calls PIL's `img.verify()` to ensure compressed JPEG/PNG stream integrity.
- **Dimensional Bounds**: Enforces minimum dimensions of 16×16 px and maximum dimensions of 8000×8000 px.

### Stage 2: EXIF Orientation Correction
- Applies `PIL.ImageOps.exif_transpose()`.
- Rotates the underlying bitmap according to camera sensor orientation before stripping metadata, ensuring lesions retain clinical orientation.

### Stage 3: Color Standardization to 3-Channel RGB
- Handles alpha channels (`RGBA`, `LA`) by compositing transparent pixels onto a pure white background (`(255, 255, 255)`).
- Converts single-channel grayscale (`L`, `1`) to 3 identical RGB channels.
- Expands palette images (`P`) to RGBA and composites them onto white.

### Stage 4: Aspect-Ratio Preserving Resizing (224 × 224)
- **Primary Method**: `center_crop`.
  1. Computes scaling factor $\text{scale} = \max\left(\frac{224}{W}, \frac{224}{H}\right)$.
  2. Resizes image using high-quality **Lanczos resampling** (`Image.Resampling.LANCZOS`).
  3. Crops the central $224 \times 224$ window.
- **Alternative Method**: `letterbox` (pads shorter dimension with zeros).

### Stage 5: Channel-Wise Normalization
Converts RGB uint8 pixels $[0, 255]$ into float32 tensors standardized for deep learning architectures (MobileNetV3, EfficientNet, ResNet):
$$\hat{x}_{c, i, j} = \frac{\frac{x_{c, i, j}}{255.0} - \mu_c}{\sigma_c}$$
Where:
- $\mu = [0.485, 0.456, 0.406]$
- $\sigma = [0.229, 0.224, 0.225]$
- Output shape: $(3, 224, 224)$ channel-first format.

---

## 3. Data Integrity & Safety Features

- **Raw Data Preservation**: Never modifies or overwrites images in `data/raw/`.
- **Path Traversal Protection**: Uses `Path.resolve()` and isolates output writes strictly to `data/processed/images/`.
- **Auditable Manifest**: Emits `data/processed/processed_manifest.json` recording every processed, skipped, and failed file with timestamp and dimensions.
